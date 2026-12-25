"""
Config dataclasses and YAML loaders for the dummy campaign.

Two config objects are used at runtime:

  GlobalConfig     — CM-level settings: engine, data backend, scheduling
                     policy and telemetry.
                     Loaded from  campaign_configs/global.yaml  (or global_hpc.yaml).

  CampaignConfig   — The campaign: controller settings, budget and
                     workflow timing.  run_campaign.py builds the
                     CampaignSpec from it.
                     Loaded from  campaign_configs/campaign.yaml  (or campaign_hpc.yaml).

Usage::

    gcfg = load_global("campaign_configs/global.yaml")
    ccfg = load_campaign("campaign_configs/campaign.yaml")
    # CLI flags can override individual fields before use.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

# ── Global config ─────────────────────────────────────────────────────────────


@dataclass
class SchedulingConfig:
    policy: str = "bandit"  # bandit | fifo | adr | llm


@dataclass
class TelemetryConfig:
    enabled: bool = False
    dir: str | None = None


@dataclass
class GlobalConfig:
    engine: str = "concurrent"  # concurrent | dragon
    data_backend: str = "auto"  # auto | dragon | redis | local
    redis_server_path: str | None = None  # path to redis-server binary (redis backend only)
    verbose: bool = False
    scheduling: SchedulingConfig = field(default_factory=SchedulingConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)


# ── Campaign config ───────────────────────────────────────────────────────────


@dataclass
class ControllerConfig:
    goal_analyses: int = 3  # terminate after this many analysis_worker completions
    score_floor: float = 0.4  # simulations below this score are cancelled


@dataclass
class BudgetConfig:
    max_concurrent: int = 4
    max_concurrency_per_workflow: int = 2
    # The allocation's total resources (e.g. {"cpus": 4}); required.
    capacity: dict = field(default_factory=lambda: {"cpus": 4})
    cpu_hours: float | None = None  # soft spending cap; None = unlimited
    gpu_hours: float | None = None


def _derived_cost_rate(resources: dict) -> dict:
    """The charge rate AuCaM used to derive from `resources` itself.

    AuCaM charges a workflow that reports nothing at cost_rate x run time.  It
    used to derive that rate from `resources` (cpus -> cpu_hours); stating it
    here keeps the charge identical and survives `resources` going away.
    """
    rate = {}
    for res, dim in (("cpus", "cpu_hours"), ("gpus", "gpu_hours")):
        if float(resources.get(res, 0) or 0) > 0:
            rate[dim] = float(resources[res])
    return rate


@dataclass
class SimWorkerConfig:
    n_iters: int = 10
    iter_sleep_s: float = 0.08
    stale_timeout_s: float = 120.0
    spending_limit: dict = field(default_factory=dict)  # most one run may spend
    respect_limit: bool = True  # False: the run ignores its limit (AuCaM cancels it)
    resources: dict = field(default_factory=dict)  # CPUs/GPUs one run may use at once
    respect_resources: bool = True  # False: the run uses twice its CPUs (tolerated)
    # Charged per hour of run time when the run reports nothing; derived from
    # resources when the config does not say.
    cost_rate: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cost_rate:
            self.cost_rate = _derived_cost_rate(self.resources)


@dataclass
class SimWorkerBConfig:
    # n_iters_b is auto-derived as max(3, n_iters // 3) — not stored here
    stale_timeout_s: float = 60.0
    spending_limit: dict = field(default_factory=dict)
    respect_limit: bool = True
    resources: dict = field(default_factory=dict)
    respect_resources: bool = True
    # Charged per hour of run time when the run reports nothing; derived from
    # resources when the config does not say.
    cost_rate: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cost_rate:
            self.cost_rate = _derived_cost_rate(self.resources)


@dataclass
class AnalysisWorkerConfig:
    steps: int = 2
    spending_limit: dict = field(default_factory=dict)
    respect_limit: bool = True
    resources: dict = field(default_factory=dict)
    respect_resources: bool = True
    # Charged per hour of run time when the run reports nothing; derived from
    # resources when the config does not say.
    cost_rate: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cost_rate:
            self.cost_rate = _derived_cost_rate(self.resources)


@dataclass
class WorkflowsConfig:
    sim_worker: SimWorkerConfig = field(default_factory=SimWorkerConfig)
    sim_worker_b: SimWorkerBConfig = field(default_factory=SimWorkerBConfig)
    analysis_worker: AnalysisWorkerConfig = field(default_factory=AnalysisWorkerConfig)


@dataclass
class CampaignConfig:
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    workflows: WorkflowsConfig = field(default_factory=WorkflowsConfig)
    policy_interval_s: float = 0.5
    shutdown_timeout_s: float = 10.0
    checkpoint_dir: str | None = None
    # Where AuCaM writes the end-of-campaign summary: a directory (the working
    # directory by default) gets "<campaign>_summary.txt", any other path is
    # the file, ~ writes nothing.  The log line alone can be lost -- under
    # Dragon a workflow that reconfigures root logging takes AuCaM's records
    # with it -- so the summary is kept as a file too.
    summary_path: str | None = "."


# ── Loaders ───────────────────────────────────────────────────────────────────

logger = logging.getLogger(__name__)

# A YAML key that is read into differently named fields, so the check below
# does not call it unknown: budget.spending holds cpu_hours / gpu_hours.
_ALIASES = {"budget": {"spending"}}


def _warn_unknown(data: Any, cfg: Any, where: str, path: str = "") -> None:
    """Warn about a key in the YAML that this campaign does not read.

    The loaders below take the keys they know by name, so a misspelt one --
    ``max_concurent`` for ``max_concurrent`` -- changes nothing and says
    nothing, and the campaign runs with the default while its config looks
    like it set something.  A warning, not an error: an old config with a
    setting that has since gone should still run.
    """
    if not is_dataclass(cfg) or not isinstance(data, dict):
        return
    known = {f.name for f in fields(cfg)} | _ALIASES.get(path.rstrip(".").split(".")[-1], set())
    for key, value in data.items():
        if key not in known:
            logger.warning(
                "[CONFIG] %s: %s%s is not a setting this campaign reads — ignored",
                where,
                path,
                key,
            )
            continue
        _warn_unknown(value, getattr(cfg, key, None), where, f"{path}{key}.")


def load_global(path: str | Path) -> GlobalConfig:
    """Load a :class:`GlobalConfig` from a YAML file."""
    d = _load_yaml(path)
    _warn_unknown(d, GlobalConfig(), str(path))
    sched = d.get("scheduling") or {}
    tel = d.get("telemetry") or {}
    return GlobalConfig(
        engine=d.get("engine", "concurrent"),
        data_backend=d.get("data_backend", "auto"),
        redis_server_path=d.get("redis_server_path") or None,
        verbose=bool(d.get("verbose", False)),
        scheduling=SchedulingConfig(
            policy=sched.get("policy", "bandit"),
        ),
        telemetry=TelemetryConfig(
            enabled=bool(tel.get("enabled", False)),
            dir=tel.get("dir"),
        ),
    )


def load_campaign(path: str | Path) -> CampaignConfig:
    """Load a :class:`CampaignConfig` from a YAML file."""
    d = _load_yaml(path)
    _warn_unknown(d, CampaignConfig(), str(path))
    ctrl = d.get("controller") or {}
    bud = d.get("budget") or {}
    sp = bud.get("spending") or {}
    wf = d.get("workflows") or {}
    sim = wf.get("sim_worker") or {}
    simb = wf.get("sim_worker_b") or {}
    ana = wf.get("analysis_worker") or {}
    return CampaignConfig(
        controller=ControllerConfig(
            goal_analyses=int(ctrl.get("goal_analyses", 3)),
            score_floor=float(ctrl.get("score_floor", 0.4)),
        ),
        budget=BudgetConfig(
            max_concurrent=int(bud.get("max_concurrent", 4)),
            max_concurrency_per_workflow=int(bud.get("max_concurrency_per_workflow", 2)),
            capacity={k: float(v) for k, v in (bud.get("capacity") or {"cpus": 4}).items()},
            cpu_hours=_optional_float(sp.get("cpu_hours")),
            gpu_hours=_optional_float(sp.get("gpu_hours")),
        ),
        workflows=WorkflowsConfig(
            sim_worker=SimWorkerConfig(
                n_iters=int(sim.get("n_iters", 10)),
                iter_sleep_s=float(sim.get("iter_sleep_s", 0.08)),
                stale_timeout_s=float(sim.get("stale_timeout_s", 120.0)),
                spending_limit={k: float(v) for k, v in (sim.get("spending_limit") or {}).items()},
                respect_limit=bool(sim.get("respect_limit", True)),
                resources={k: float(v) for k, v in (sim.get("resources") or {}).items()},
                cost_rate={k: float(v) for k, v in (sim.get("cost_rate") or {}).items()},
                respect_resources=bool(sim.get("respect_resources", True)),
            ),
            sim_worker_b=SimWorkerBConfig(
                stale_timeout_s=float(simb.get("stale_timeout_s", 60.0)),
                spending_limit={k: float(v) for k, v in (simb.get("spending_limit") or {}).items()},
                respect_limit=bool(simb.get("respect_limit", True)),
                resources={k: float(v) for k, v in (simb.get("resources") or {}).items()},
                cost_rate={k: float(v) for k, v in (simb.get("cost_rate") or {}).items()},
                respect_resources=bool(simb.get("respect_resources", True)),
            ),
            analysis_worker=AnalysisWorkerConfig(
                steps=int(ana.get("steps", 2)),
                spending_limit={k: float(v) for k, v in (ana.get("spending_limit") or {}).items()},
                respect_limit=bool(ana.get("respect_limit", True)),
                resources={k: float(v) for k, v in (ana.get("resources") or {}).items()},
                cost_rate={k: float(v) for k, v in (ana.get("cost_rate") or {}).items()},
                respect_resources=bool(ana.get("respect_resources", True)),
            ),
        ),
        policy_interval_s=float(d.get("policy_interval_s", 0.5)),
        shutdown_timeout_s=float(d.get("shutdown_timeout_s", 10.0)),
        checkpoint_dir=d.get("checkpoint_dir"),
        summary_path=d.get("summary_path", "."),
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


def _load_yaml(path: str | Path) -> dict:
    try:
        import yaml
    except ImportError as e:
        raise ImportError("pyyaml is required to load config files: pip install pyyaml") from e
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _optional_float(v: object) -> float | None:
    return float(v) if v is not None else None
