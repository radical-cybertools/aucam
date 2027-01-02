"""Configuration, loaded from campaign_configs/*.yaml.

global.yaml is how the engine runs; campaign.yaml (laptop) and
campaign_hpc.yaml (Delta) hold the targets, budget and ROSE settings.  The
ROSE baseline (run_rose_baseline.py) reads the same files — the targets,
capacity, ``rose`` and ``stricter_after_failed_validation`` — and nothing
here imports AuCaM.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml
from mock_learner import Curve, draw_stalls, make_curve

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
    # Threads the concurrent engine runs in-process tasks on.  Python's
    # default is cores + 4, at most 32; with fewer threads than learners simulating at
    # once, simulations queue behind each other, and an arm running more
    # learners at once is slowed more than one running fewer.
    task_threads: int = 64
    verbose: bool = False
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)


# ── campaign ─────────────────────────────────────────────────────────────────


@dataclass
class TargetConfig:
    """One surrogate the campaign must deliver, and how each strategy learns it.

    ``curves`` maps a strategy to its learning curve on this target (see
    mock_learner.py): ``iterations_to_bar`` — iterations at the reference batch until
    its error reaches ``mse_threshold``, or null if it never does — and
    ``floor``, the error it levels off at; and, for one that never gets there,
    optionally ``pace`` (how fast it falls, relative to one that gets there in
    20 iterations; under 1 is faster) and ``shape``.  Its stalls come from
    the run's seed (``RoseConfig.stalls``).
    """

    name: str = "front"
    mse_threshold: float = 0.0005
    curves: dict[str, dict[str, float | None]] = field(default_factory=dict)

    def curve(self, strategy: str, rose: RoseConfig) -> Curve:
        spec = self.curves[strategy]
        extra = {k: float(spec[k]) for k in ("pace", "shape") if spec.get(k) is not None}
        return make_curve(
            self.mse_threshold,
            float(spec["floor"]),
            spec.get("iterations_to_bar"),
            m0=rose.initial_mse,
            n0=rose.n_labeled,
            reference_batch=rose.batch_per_cpu,
            stalls=draw_stalls(
                rose.seed or 0,
                f"{self.name}/{strategy}",
                rose.n_labeled,
                int(rose.stalls),
                (float(rose.stall_length[0]), float(rose.stall_length[1])),
                float(rose.stall_within),
            ),
            **extra,
        )


@dataclass
class ControllerConfig:
    """How the AuCaM campaign steers its learners (run_campaign.py).

    Every learner — one per target and strategy — runs in slices: a short
    run of iterations, after which it ends and reports, and its next slice
    continues from its data.  See controller.py for the three policies.
    """

    # Iterations in a learner's 1st, 2nd, ... slice; the last repeats.
    slice_iterations: list[int] = field(default_factory=lambda: [2, 3, 3])
    #   controller — equal cpus per learner on a target; the controller kills
    #                learners whose curve levels off above the bar.
    #   bandit     — the bandit splits each target's cpus between its
    #                learners by rank (ranked_bandit.py); nobody is killed.
    #   both       — the bandit sizes, and the controller kills.
    policy: str = "both"
    # controller, both: kill a learner once it has kill_after points on its
    # curve, over a kill_span-fold growth of its data, if the floor its curve
    # levels off at (fitted) is above kill_margin × its target's bar.  Never
    # the last learner on a target.
    kill_after: int = 6
    kill_span: float = 3.0
    kill_margin: float = 1.1
    # A slice's spending limit, from its cpus and iterations: this many
    # seconds per iteration, generous.  Given with every launch, because the
    # limit AuCaM would otherwise learn for a workflow type comes from that
    # type's past slices, whatever their size.
    seconds_per_iteration: float = 30.0
    # After a surrogate fails validation, its learner continues with its
    # threshold this much stricter, so it keeps learning instead of being
    # sent back at once on the same pass (the ROSE baseline does the same).
    stricter_after_failed_validation: float = 0.8
    # The bandit: its exploration constant, and its reward — the share of the
    # way to the bar a slice covered (in decades of MSE) per 100 simulations,
    # as 1 - exp(-rate / reward_scale).
    exploration: float = 0.5
    reward_scale: float = 0.5
    # bandit, both: the part of a target's cpus each learner on it gets, by
    # its rank (best first), normalised over the learners still running; the
    # last weight repeats.
    rank_weights: list[float] = field(default_factory=lambda: [0.6, 0.25, 0.1, 0.05])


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
    """ROSE learner settings, and the mock learners' (mock_learner.py)."""

    metric_name: str = "mean_squared_error_mse"
    # Iterations a learner may run without a campaign before its user gives
    # up (the ROSE baseline); the campaign's slices are shorter.
    max_iter: int = 250
    n_labeled: int = 30  # points a learner starts with
    initial_mse: float = 0.008  # its error then
    # Points labelled per iteration for each cpu a learner holds: its
    # simulations run side by side, so more cpus mean a bigger batch in the
    # same time.  Also the batch the curves' iterations_to_bar refer to.
    batch_per_cpu: int = 10
    sim_seconds: float = 5.0  # how long one batch of simulations takes
    # Lognormal noise on ROSE's criterion reading: a learner can stop on a
    # lucky pass, which validation (the true curve) then catches.
    criterion_noise: float = 0.03
    # Stalls: up to this many per learner, each stall_length points long,
    # starting in its first stall_within points (mock_learner.py).
    stalls: int = 2
    stall_length: list[float] = field(default_factory=lambda: [30.0, 90.0])
    stall_within: float = 250.0
    strategies: list[str] = field(
        default_factory=lambda: ["random", "coverage", "uncertainty", "greedy", "qbc", "hybrid"]
    )
    seed: int | None = None  # the criterion's noise and the stalls; None draws fresh
    run_dir: str = ""  # empty → ./runs, one subdirectory per workflow

    def workdir(self, *parts: str) -> Path:
        """This workflow's (and optionally this learner's) state directory."""
        root = Path(expand(self.run_dir)) if self.run_dir else HERE / "runs"
        return root.joinpath(*parts)

    def batch_for(self, cpus: float) -> int:
        return max(1, round(self.batch_per_cpu * cpus))

    def own_dir_config(self, own: Path, strategy: str | None = None) -> Any:
        """A LearnerConfig pointing every task at `own` (and, for a learner
        inside a ParallelActiveLearner, at its strategy).  ROSE passes a
        LearnerConfig's kwargs to the tasks."""
        from rose import LearnerConfig, TaskConfig  # noqa: PLC0415

        mine = {"workdir": str(own), "strategy": strategy}
        return LearnerConfig(
            simulation=TaskConfig(kwargs=mine),
            training=TaskConfig(kwargs=mine),
            active_learn=TaskConfig(kwargs=mine),
            criterion=TaskConfig(kwargs=mine),
        )


@dataclass
class WorkflowsConfig:
    """Per-workflow-type resources and spending limits (the AuCaM campaign)."""

    # one learner slice per workflow, and the validation stage
    learner_resources: dict[str, float] = field(default_factory=lambda: {"cpus": 1})
    learner_spending_limit: dict[str, float] = field(default_factory=lambda: {"cpu_hours": 0.08})
    # A validation is a short check; it runs on the cpus its converged slice
    # has just freed, so none are held back for it.
    validator_resources: dict[str, float] = field(default_factory=lambda: {"cpus": 0.1})
    validator_spending_limit: dict[str, float] = field(default_factory=lambda: {"cpu_hours": 0.01})
    stale_timeout_s: float = 600.0


@dataclass
class CampaignConfig:
    targets: list[TargetConfig] = field(default_factory=list)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    rose: RoseConfig = field(default_factory=RoseConfig)
    workflows: WorkflowsConfig = field(default_factory=WorkflowsConfig)
    policy_interval_s: float = 1.0
    shutdown_timeout_s: float = 30.0
    max_consecutive_failures: int | None = 10
    checkpoint_dir: str | None = None
    # Where AuCaM writes the end-of-campaign summary: a directory (a trailing
    # / marks one) gets "<campaign>_summary.txt", any other path is the
    # file, ~ writes nothing.  A relative path is from this campaign's
    # directory.  The log line alone can be lost -- under Dragon a workflow
    # that reconfigures root logging takes AuCaM's records with it -- so the
    # summary is kept as a file too.
    summary_path: str | None = "summaries/"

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
