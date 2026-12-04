"""Configuration dataclasses for the IMPRESS AuCaM campaign."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ── Global (engine / telemetry / scheduling) ──────────────────────────────────


@dataclass
class TelemetryCfg:
    enabled: bool = False
    dir: str = ""


@dataclass
class SchedulingCfg:
    policy: str = "bandit"


@dataclass
class GlobalConfig:
    engine: str = "concurrent"
    verbose: bool = False
    telemetry: TelemetryCfg = field(default_factory=TelemetryCfg)
    scheduling: SchedulingCfg = field(default_factory=SchedulingCfg)
    redis_server_path: str | None = None


# ── Campaign ──────────────────────────────────────────────────────────────────


@dataclass
class ControllerCfg:
    goal_n: int = 4  # completions before campaign terminates
    budget_warn_fraction: float = 0.80  # log a warning when this fraction is used


@dataclass
class BudgetCfg:
    max_concurrent: int = 2
    max_concurrency_per_workflow: int = 1
    capacity: dict[str, Any] = field(default_factory=lambda: {"cpus": 8, "gpus": 2})
    spending: dict[str, float] = field(default_factory=dict)
    #: The allocation's wall time.  Set it and the campaign works its spending
    #: limit out as capacity x wall_hours, so the budget matches the job it
    #: runs in (see _spending_for in run_campaign.py).
    wall_hours: float | None = None
    #: What happens at the limit: "cancel" the running workflows, or "finish".
    on_limit: str = "cancel"
    #: Load-aware launching (needs telemetry): how many workflows may run
    #: follows how busy the nodes are, up to max_concurrent.
    target_utilization: float | None = 0.85
    max_waiting_tasks: int | None = None
    overcommit: float = 1.0


@dataclass
class WorkflowCfg:
    stale_timeout_s: float = 3600.0
    spending_limit: dict[str, float] = field(
        default_factory=lambda: {"cpu_hours": 2.0, "gpu_hours": 0.5}
    )
    resources: dict[str, Any] = field(default_factory=lambda: {"cpus": 4, "gpus": 1})
    respect_limit: bool = True
    score_floor: float = 0.0  # cancel mid-run if progress drops below this (0 = off)
    #: Below this a launch of the type is not made at all.
    budget_floor: dict[str, float] = field(default_factory=dict)
    #: Seconds a workflow gets to stop itself after CANCEL before AuCaM cancels
    #: the block (None: the campaign's default).
    cancel_grace_s: float | None = None
    #: AuCaM cancels a workflow still running after this long (None: no bound).
    max_wall_time_s: float | None = None
    #: Instances of this type that may run at once (None: the budget's cap).
    max_running: int | None = None


@dataclass
class ImpressWorkflowsCfg:
    impress: WorkflowCfg = field(default_factory=WorkflowCfg)
    # The three workflow types of the multi-arm experiments, steered by the
    # scheduling policy.  A small per-launch reservation each, so all three
    # fit in the campaign's budget at once.
    binding_tractable: WorkflowCfg = field(
        default_factory=lambda: WorkflowCfg(
            spending_limit={"cpu_hours": 0.5, "gpu_hours": 0.5},
            resources={"cpus": 4, "gpus": 1},
        )
    )
    binding_borderline: WorkflowCfg = field(
        default_factory=lambda: WorkflowCfg(
            spending_limit={"cpu_hours": 0.5, "gpu_hours": 0.5},
            resources={"cpus": 4, "gpus": 1},
        )
    )
    binding_refractory: WorkflowCfg = field(
        default_factory=lambda: WorkflowCfg(
            spending_limit={"cpu_hours": 0.5, "gpu_hours": 0.5},
            resources={"cpus": 4, "gpus": 1},
        )
    )


@dataclass
class CampaignConfig:
    controller: ControllerCfg = field(default_factory=ControllerCfg)
    budget: BudgetCfg = field(default_factory=BudgetCfg)
    workflows: ImpressWorkflowsCfg = field(default_factory=ImpressWorkflowsCfg)
    policy_interval_s: float = 5.0
    shutdown_timeout_s: float = 60.0
    checkpoint_dir: str | None = None
    # Where AuCaM writes the end-of-campaign summary: a directory (the working
    # directory by default) gets "<campaign>_summary.txt", any other path is
    # the file, ~ writes nothing.  The log line alone can be lost -- under
    # Dragon a workflow that reconfigures root logging takes AuCaM's records
    # with it -- so the summary is kept as a file too.
    summary_path: str | None = "."
    max_consecutive_failures: int | None = None


# ── Loaders ───────────────────────────────────────────────────────────────────


def _merge(base, overrides: dict, where: str = "", path: str = "") -> None:
    """Shallow-merge overrides into base dataclass.

    A key the dataclass does not have is warned about rather than dropped in
    silence: a misspelt setting would otherwise change nothing and say
    nothing, and the campaign would run with the default while its config
    looked like it set something.
    """
    for k, v in overrides.items():
        if not hasattr(base, k):
            logger.warning(
                "[CONFIG] %s: %s%s is not a setting this campaign reads — ignored",
                where or "config",
                path,
                k,
            )
            continue
        attr = getattr(base, k)
        if hasattr(attr, "__dataclass_fields__") and isinstance(v, dict):
            _merge(attr, v, where, f"{path}{k}.")
        else:
            setattr(base, k, v)


def load_global(path: str) -> GlobalConfig:
    cfg = GlobalConfig()
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    _merge(cfg, raw, str(path))
    if raw.get("telemetry") and isinstance(raw["telemetry"], dict):
        _merge(cfg.telemetry, raw["telemetry"], str(path), "telemetry.")
    return cfg


def load_campaign(path: str) -> CampaignConfig:
    cfg = CampaignConfig()
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    _merge(cfg, raw, str(path))
    return cfg
