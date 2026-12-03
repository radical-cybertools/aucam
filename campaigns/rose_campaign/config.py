"""Configuration, loaded from campaign_configs/*.yaml.

global.yaml is how AuCaM itself runs; campaign.yaml (laptop) and
campaign_hpc.yaml (Delta) hold the budget, goal and ROSE settings.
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
class SchedulingConfig:
    policy: str = "bandit"  # bandit | fifo
    # UCB1's exploration constant.  sqrt(2) is the textbook value and assumes
    # a long run of pulls; a campaign that ends after about ten learners needs
    # less, or the exploration term never stops outweighing what the bandit
    # has learned about the types.
    exploration: float = 0.3


@dataclass
class TelemetryConfig:
    enabled: bool = False
    dir: str | None = None


@dataclass
class GlobalConfig:
    engine: str = "concurrent"  # concurrent | dragon
    verbose: bool = False
    scheduling: SchedulingConfig = field(default_factory=SchedulingConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)


# ── campaign ─────────────────────────────────────────────────────────────────


@dataclass
class ControllerConfig:
    goal_n: int = 6  # stop after N learners finish, if the goal is never met
    # Cancel a learner spending without improving (--stall-cancel).  Sized
    # against a measured learner at ~0.0033 cpu-h per cpu-iteration: 0.02 is
    # three to six iterations with no new best, and must exceed the cost of
    # the *first* report.  min_delta is in score units (-log10 mse), so 0.02
    # is a 5% cut in MSE — less than that is run-to-run scatter.
    cancel_without_improvement: dict[str, float] = field(
        default_factory=lambda: {"cpu_hours": 0.02}
    )
    cancel_min_delta: float = 0.02  # a smaller score change is not an improvement

    # The peer-relative cancel rule (--cancel): stop a learner whose surrogate
    # is `peer_factor` times worse than the best any learner reached by the
    # same iteration, once `peer_min` have been there.  The strategies are
    # 1.1x apart at iteration 2 and 2.0x by 4, so 1.8 waits out the early
    # scatter and then stops a learner about a third of the way in.
    peer_factor: float = 1.8
    peer_min: int = 3


@dataclass
class BudgetConfig:
    max_concurrent: int = 3
    max_concurrency_per_workflow: int = 2
    capacity: dict[str, float] = field(default_factory=lambda: {"cpus": 4})
    # What a goal-seeking run may spend: enough for the single-batch campaign
    # to run its learners to the end.
    spending: dict[str, float | None] = field(default_factory=dict)
    # What a run with no goal gets (--mode budget), where the allocation is
    # the only thing that ends the campaign.  Enough to buy a dozen learners.
    spending_fixed: dict[str, float | None] = field(default_factory=dict)


@dataclass
class RoseConfig:
    """ROSE learner settings and the task command line."""

    metric_name: str = "mean_squared_error_mse"
    # The campaign's goal: good enough for the science.
    mse_threshold: float = 0.0005
    # ROSE's own stop criterion, near the noise floor so a learner keeps
    # working until AuCaM stops it.  Set equal to mse_threshold, learners
    # converge in an iteration or two and there is nothing to cut short.
    criterion_threshold: float = 0.00005
    max_iter: int = 12
    parallel_learners: int = 2
    # Labelled points each learner starts from, and the most important number
    # here.  The response is 1-D, so at 100 it is already resolved to the
    # noise floor and every learner is under the goal at its first iteration.
    # At 30 the error starts near 0.008 and falls over a dozen iterations.
    n_labeled: int = 30
    n_features: int = 1
    pool: int = 500  # unlabelled candidates available to query
    batch: int = 10  # points labelled per active-learning iteration
    n_eval: int = 500  # held-out points the criterion scores on
    # Noise on the simulated response.  Sets the achievable MSE floor (about
    # noise^2), so it and mse_threshold have to be chosen together.
    noise: float = 0.005
    # Strategies AlgorithmSelector races, one active.py --strategy each.
    algorithms: list[str] = field(default_factory=lambda: ["uncertainty", "random"])
    # One strategy per type, so the types differ in cost and in what they
    # achieve; without it there is nothing for a policy to choose between.
    strategies: dict[str, str] = field(
        default_factory=lambda: {"sequential_al": "coverage", "parallel_al": "uncertainty"}
    )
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
        ``--flag`` or ``flag``, and anything not a task flag is ignored so a
        LearnerConfig can carry its own bookkeeping.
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
        return {
            "n_labeled": self.n_labeled,
            "n_features": self.n_features,
            "noise": self.noise,
            "pool": self.pool,
        }

    def criterion_kwargs(self) -> dict[str, Any]:
        """The criterion must score against the same response the simulation
        produced; left to its own defaults it evaluated a different problem."""
        return {"noise": self.noise, "n_eval": self.n_eval}

    def active_kwargs(self, strategy: str | None = None) -> dict[str, Any]:
        kw: dict[str, Any] = {"batch": self.batch, "noise": self.noise}
        if strategy:
            kw["strategy"] = strategy
        return kw

    def strategy_for(self, workflow_type: str) -> str | None:
        return self.strategies.get(workflow_type)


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
    # Where AuCaM writes the end-of-campaign summary: a directory (the working
    # directory by default) gets "<campaign>_summary.txt", any other path is
    # the file, ~ writes nothing.  The log line alone can be lost -- under
    # Dragon a workflow that reconfigures root logging takes AuCaM's records
    # with it -- so the summary is kept as a file too.
    summary_path: str | None = "."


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
        kwargs[key] = _build(target, value, f"{path}{key}.") if is_dataclass(target) else value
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
