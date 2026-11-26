"""Configuration for the ROSE AuCaM campaign, loaded from campaign_configs/*.yaml.

Two files, as in ddsim_aucam: global.yaml for how AuCaM itself runs, and a
campaign file for this campaign's budget, goals and ROSE settings —
campaign.yaml for a laptop, campaign_hpc.yaml for Delta.
"""

from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

HERE = Path(__file__).resolve().parent


# ── global ───────────────────────────────────────────────────────────────────


@dataclass
class SchedulingConfig:
    policy: str = "bandit"  # bandit | fifo


@dataclass
class TelemetryConfig:
    enabled: bool = False
    dir: str | None = None


@dataclass
class GlobalConfig:
    engine: str = "concurrent"  # concurrent | dragon | radical
    verbose: bool = False
    scheduling: SchedulingConfig = field(default_factory=SchedulingConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)


# ── campaign ─────────────────────────────────────────────────────────────────


@dataclass
class ControllerConfig:
    goal_n: int = 3  # stop after N learners finish (experiment 1)
    converged_n: int = 2  # how many must reach the bar (experiment 2)
    score_floor: float = 0.0  # cancel a learner whose fit score stays below this


@dataclass
class BudgetConfig:
    max_concurrent: int = 3
    max_concurrency_per_workflow: int = 2
    capacity: dict[str, float] = field(default_factory=lambda: {"cpus": 6})
    spending: dict[str, float | None] = field(default_factory=dict)


@dataclass
class RoseConfig:
    """ROSE learner settings and the task command line."""

    metric_name: str = "mean_squared_error_mse"
    mse_threshold: float = 0.05  # ROSE's own stop criterion, and the campaign goal
    max_iter: int = 6
    parallel_learners: int = 2
    n_labeled: int = 100
    n_features: int = 1
    batch: int = 10
    noise: float = 0.1
    # Strategies the AlgorithmSelector flavour races; each becomes one
    # active-learning task running active.py with that --strategy.
    algorithms: list[str] = field(default_factory=lambda: ["uncertainty", "random"])
    python: str = ""  # empty → the interpreter running the campaign
    run_dir: str = ""  # empty → ./runs, one subdirectory per workflow

    # ── derived ──────────────────────────────────────────────────────────────

    @property
    def interpreter(self) -> str:
        return os.path.expandvars(self.python) if self.python else sys.executable

    @property
    def tasks_dir(self) -> Path:
        return HERE / "tasks"

    def workdir(self, *parts: str) -> Path:
        """This workflow's (and optionally this learner's) state directory."""
        root = Path(os.path.expanduser(self.run_dir)) if self.run_dir else HERE / "runs"
        return root.joinpath(*parts)

    def task_cmd(self, script: str, default_workdir: Path | str, **kwargs: Any) -> str:
        """A shell command for one ROSE task.

        `kwargs` are ROSE's per-task keyword arguments; they arrive as either
        ``--flag`` or ``flag``, and anything not a task flag is ignored so a
        LearnerConfig can carry its own bookkeeping.
        """
        # A LearnerConfig may carry its own workdir, so that parallel learners
        # inside one workflow do not share state; it wins over the default.
        # The parameter is named default_workdir because ROSE passes the
        # LearnerConfig kwargs through verbatim: a parameter called workdir
        # would be given two values and raise before this body ran.
        override = kwargs.pop("workdir", None) or kwargs.pop("--workdir", None)
        argv = [
            self.interpreter,
            str(self.tasks_dir / f"{script}.py"),
            "--workdir",
            str(override or default_workdir),
        ]
        for key, value in kwargs.items():
            if value is None:
                continue
            flag = key if key.startswith("--") else f"--{key}"
            argv += [flag, str(value)]
        # A plain argv: an env-var prefix would only work if the command were
        # run through a shell, and the task scripts put their own directory on
        # sys.path instead of relying on PYTHONPATH.
        return shlex.join(argv)

    def learner_configs(self, workdir: Path) -> list[Any]:
        """One LearnerConfig per parallel learner, each with its own directory.

        The learners also get progressively more initial data, so the arms a
        campaign is choosing between are not identical.
        """
        from rose import LearnerConfig, TaskConfig  # noqa: PLC0415

        configs = []
        for i in range(self.parallel_learners):
            own = workdir / f"learner-{i}"
            configs.append(
                LearnerConfig(
                    simulation=TaskConfig(
                        kwargs={
                            "workdir": str(own),
                            "n_labeled": self.n_labeled * (i + 1),
                            "n_features": self.n_features,
                            "noise": self.noise,
                        }
                    ),
                    training=TaskConfig(kwargs={"workdir": str(own)}),
                    active_learn=TaskConfig(
                        kwargs={"workdir": str(own), "batch": self.batch, "noise": self.noise}
                    ),
                    # The criterion too, or it reads the workflow's base
                    # directory while the learner wrote into its own and the
                    # run dies on a missing acl_output.pkl.
                    criterion=TaskConfig(kwargs={"workdir": str(own)}),
                )
            )
        return configs

    def sim_kwargs(self) -> dict[str, Any]:
        return {"n_labeled": self.n_labeled, "n_features": self.n_features, "noise": self.noise}

    def active_kwargs(self, strategy: str | None = None) -> dict[str, Any]:
        kw: dict[str, Any] = {"batch": self.batch, "noise": self.noise}
        if strategy:
            kw["strategy"] = strategy
        return kw


@dataclass
class WorkflowsConfig:
    """Per-workflow-type resources and spending limits."""

    sequential_resources: dict[str, float] = field(default_factory=lambda: {"cpus": 1})
    parallel_resources: dict[str, float] = field(default_factory=lambda: {"cpus": 2})
    selector_resources: dict[str, float] = field(default_factory=lambda: {"cpus": 2})
    sequential_spending_limit: dict[str, float] = field(default_factory=lambda: {"cpu_hours": 0.05})
    parallel_spending_limit: dict[str, float] = field(default_factory=lambda: {"cpu_hours": 0.10})
    selector_spending_limit: dict[str, float] = field(default_factory=lambda: {"cpu_hours": 0.10})
    stale_timeout_s: float = 300.0


@dataclass
class CampaignConfig:
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    rose: RoseConfig = field(default_factory=RoseConfig)
    workflows: WorkflowsConfig = field(default_factory=WorkflowsConfig)
    policy_interval_s: float = 1.0
    shutdown_timeout_s: float = 30.0
    checkpoint_dir: str | None = None


# ── loading ──────────────────────────────────────────────────────────────────


def _build(cls, data: Any):
    """Construct a (possibly nested) dataclass from plain YAML data.

    Field types are read with get_type_hints, not field.type: this module uses
    postponed annotations, so field.type is the *string* "BudgetConfig" and a
    nested section would otherwise be dropped in favour of its defaults.
    """
    if not is_dataclass(cls) or not isinstance(data, dict):
        return data
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    kwargs = {}
    for key, value in data.items():
        if key not in known:
            continue  # an unknown key is ignored rather than fatal
        target = hints.get(key)
        kwargs[key] = _build(target, value) if is_dataclass(target) else value
    return cls(**kwargs)


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


def load_global(path: str | None = None) -> GlobalConfig:
    file = Path(path) if path else HERE / "campaign_configs" / "global.yaml"
    return _build(GlobalConfig, _load_yaml(file)) or GlobalConfig()


def load_campaign(path: str | None = None, *, hpc: bool = False) -> CampaignConfig:
    name = "campaign_hpc.yaml" if hpc else "campaign.yaml"
    file = Path(path) if path else HERE / "campaign_configs" / name
    return _build(CampaignConfig, _load_yaml(file)) or CampaignConfig()
