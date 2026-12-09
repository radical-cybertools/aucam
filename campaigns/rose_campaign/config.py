"""Configuration, loaded from campaign_configs/*.yaml.

global.yaml is how AuCaM itself runs; campaign.yaml (laptop) and
campaign_hpc.yaml (Delta) hold the targets, budget and ROSE settings.
"""

from __future__ import annotations

import logging
import os
import shlex
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent


def expand(value: str) -> str:
    """A configured path with ~ and $VARS resolved, so a config can be
    written against the environment: `"${ROSE_RUN_DIR}"`."""
    return os.path.expanduser(os.path.expandvars(value))


# ── global ───────────────────────────────────────────────────────────────────


@dataclass
class TelemetryConfig:
    enabled: bool = False
    dir: str | None = None


@dataclass
class GlobalConfig:
    engine: str = "concurrent"  # concurrent | dragon
    verbose: bool = False
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)


# ── campaign ─────────────────────────────────────────────────────────────────


@dataclass
class TargetConfig:
    """One surrogate the campaign must deliver.

    The response is ``tanh(sharpness * (x - 0.5))`` plus noise: the steeper
    the front, the more it matters *where* a learner labels, and the more the
    strategies differ.  Each target has its own bar.
    """

    name: str = "front"
    sharpness: float = 12.0
    mse_threshold: float = 0.0005


@dataclass
class ControllerConfig:
    """How the AuCaM campaign steers its learners (``--mode campaign``)."""

    # A learner is compared with the others on its target from this
    # iteration on; before it, every strategy gets a fair start.
    probe_iterations: int = 3
    # Cancel a learner whose best MSE is this many times worse than the best
    # another learner on the same target had reached by the same iteration.
    dominance_factor: float = 2.0
    # CostCancelRule: cancel a learner that has spent this much since its
    # score last improved by stall_min_delta (score = -log10 mse, so 0.02 is
    # a 5% cut in MSE).
    stall_cpu_hours: float = 0.008
    stall_min_delta: float = 0.02
    # Learners started again on a target after the first round, at most.
    max_relaunches: int = 6


@dataclass
class BudgetConfig:
    # The same for every arm: what the arms differ in is how they use it.
    max_concurrent: int = 6
    max_concurrency_per_workflow: int = 6
    capacity: dict[str, float] = field(default_factory=lambda: {"cpus": 6})
    # A safety limit for every arm, sized so no arm reaches it.
    spending: dict[str, float | None] = field(default_factory=dict)


@dataclass
class RoseConfig:
    """ROSE learner settings and the task command line."""

    metric_name: str = "mean_squared_error_mse"
    max_iter: int = 12
    # Labelled points each learner starts from.  The response is 1-D, so at
    # 100 it is already resolved and every learner is under its bar at once.
    n_labeled: int = 30
    n_features: int = 1
    pool: int = 500  # unlabelled candidates available to query
    batch: int = 10  # points labelled per active-learning iteration
    n_eval: int = 500  # held-out points ROSE's stop criterion scores on
    # Fresh points the validation stage scores on: independent of the
    # criterion's fixed set, and large enough that its MSE is the true one.
    n_validate: int = 20000
    # Response noise.  Sets the MSE floor (about noise^2 = 2.5e-5 here).
    noise: float = 0.005
    # The acquisition strategies: active.py --strategy.
    strategies: list[str] = field(default_factory=lambda: ["random", "coverage", "uncertainty"])
    # Seed for the task scripts' draws, combined with each learner's
    # directory so that learners still differ; None draws fresh every run.
    seed: int | None = None
    python: str = ""  # empty → the interpreter running the campaign
    run_dir: str = ""  # empty → ./runs, one subdirectory per workflow

    # ── derived ──────────────────────────────────────────────────────────────

    @property
    def interpreter(self) -> str:
        return expand(self.python) if self.python else sys.executable

    @property
    def tasks_dir(self) -> Path:
        return HERE / "tasks"

    def workdir(self, *parts: str) -> Path:
        """This workflow's (and optionally this learner's) state directory."""
        root = Path(expand(self.run_dir)) if self.run_dir else HERE / "runs"
        return root.joinpath(*parts)

    def task_cmd(self, script: str, default_workdir: Path | str, **kwargs: Any) -> str:
        """A shell command for one ROSE task.

        `kwargs` are ROSE's per-task keyword arguments; they arrive as either
        ``--flag`` or ``flag``.  None values are left out, so the script's
        own default applies.
        """
        # A LearnerConfig may carry its own workdir so parallel learners do
        # not share state; it wins.  The parameter is `default_workdir`
        # because ROSE passes LearnerConfig kwargs verbatim, and a parameter
        # named `workdir` would be given two values and raise.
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
        # Plain argv: an env-var prefix needs a shell, and the task scripts
        # put their own directory on sys.path rather than use PYTHONPATH.
        return shlex.join(argv)

    def own_dir_config(self, own: Path, strategy: str | None = None) -> Any:
        """A LearnerConfig pointing every task at `own` (and, for a learner
        inside a ParallelActiveLearner or AlgorithmSelector, at its strategy).

        Only the directory and the strategy: everything else comes from the
        task registration, so every learner starts from the same n_labeled
        and differs only in its strategy and its random draw.
        """
        from rose import LearnerConfig, TaskConfig  # noqa: PLC0415

        mine = {"workdir": str(own)}
        active = {**mine, "strategy": strategy} if strategy else mine
        return LearnerConfig(
            simulation=TaskConfig(kwargs=mine),
            training=TaskConfig(kwargs=mine),
            active_learn=TaskConfig(kwargs=active),
            # The criterion too, or it reads the workflow's base directory
            # while the learner wrote into its own.
            criterion=TaskConfig(kwargs=mine),
        )

    # Keyword arguments for each task script, for one target.

    def sim_kwargs(self, target: TargetConfig, warm_start: str | None = None) -> dict[str, Any]:
        return {
            "n_labeled": self.n_labeled,
            "n_features": self.n_features,
            "noise": self.noise,
            "pool": self.pool,
            "sharpness": target.sharpness,
            "seed": self.seed,
            "warm_start": warm_start,
        }

    def active_kwargs(self, target: TargetConfig, strategy: str | None = None) -> dict[str, Any]:
        return {
            "batch": self.batch,
            "noise": self.noise,
            "sharpness": target.sharpness,
            "seed": self.seed,
            "strategy": strategy,
        }

    def criterion_kwargs(self, target: TargetConfig) -> dict[str, Any]:
        """The criterion must score against the same response the simulation
        produced; left to its own defaults it would evaluate another one."""
        return {"noise": self.noise, "n_eval": self.n_eval, "sharpness": target.sharpness}

    def validate_kwargs(self, target: TargetConfig) -> dict[str, Any]:
        return {
            "noise": self.noise,
            "n_validate": self.n_validate,
            "sharpness": target.sharpness,
            "seed": self.seed,
        }


@dataclass
class WorkflowsConfig:
    """Per-workflow-type resources and spending limits."""

    # campaign mode: one learner per workflow, and the validation stage
    learner_resources: dict[str, float] = field(default_factory=lambda: {"cpus": 1})
    learner_spending_limit: dict[str, float] = field(default_factory=lambda: {"cpu_hours": 0.08})
    validator_resources: dict[str, float] = field(default_factory=lambda: {"cpus": 1})
    validator_spending_limit: dict[str, float] = field(default_factory=lambda: {"cpu_hours": 0.01})
    # baselines: one ROSE learner group per target, one cpu per strategy
    baseline_resources: dict[str, float] = field(default_factory=lambda: {"cpus": 3})
    baseline_spending_limit: dict[str, float] = field(default_factory=lambda: {"cpu_hours": 0.3})
    stale_timeout_s: float = 600.0


@dataclass
class CampaignConfig:
    targets: list[TargetConfig] = field(
        default_factory=lambda: [
            TargetConfig("smooth", 4.0, 0.0005),
            TargetConfig("front", 12.0, 0.0005),
            TargetConfig("steep", 40.0, 0.00025),
        ]
    )
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    rose: RoseConfig = field(default_factory=RoseConfig)
    workflows: WorkflowsConfig = field(default_factory=WorkflowsConfig)
    policy_interval_s: float = 1.0
    shutdown_timeout_s: float = 30.0
    checkpoint_dir: str | None = None
    # Where AuCaM writes the end-of-campaign summary: a directory (the working
    # directory by default) gets "<campaign>_summary.txt", any other path is
    # the file, ~ writes nothing.  The log line alone can be lost -- under
    # Dragon a workflow that reconfigures root logging takes AuCaM's records
    # with it -- so the summary is kept as a file too.
    summary_path: str | None = "."

    def target(self, name: str) -> TargetConfig:
        for t in self.targets:
            if t.name == name:
                return t
        raise KeyError(name)


# ── loading ──────────────────────────────────────────────────────────────────


def _build(cls, data: Any, path: str = ""):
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
            # Warned about, not fatal: a misspelt setting would otherwise
            # change nothing and say nothing, while an old config with a
            # setting that has since gone should still run.
            logger.warning(
                "[CONFIG] %s%s is not a setting this campaign reads — ignored", path, key
            )
            continue
        target = hints.get(key)
        if is_dataclass(target):
            kwargs[key] = _build(target, value, f"{path}{key}.")
        elif key == "targets" and isinstance(value, list):
            kwargs[key] = [_build(TargetConfig, v, f"{path}targets.") for v in value]
        else:
            kwargs[key] = value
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
    cfg = _build(CampaignConfig, _load_yaml(file)) or CampaignConfig()
    names = [t.name for t in cfg.targets]
    if len(set(names)) != len(names):
        raise ValueError(f"target names must be unique: {names}")
    return cfg
