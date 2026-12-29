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
    #: Needs telemetry: above this many tasks waiting to run, fewer workflows
    #: may run; below half of it, one more, up to max_concurrent.
    max_waiting_tasks: int | None = None


@dataclass
class WorkflowCfg:
    stale_timeout_s: float = 3600.0
    spending_limit: dict[str, float] = field(
        default_factory=lambda: {"cpu_hours": 2.0, "gpu_hours": 0.5}
    )
    resources: dict[str, Any] = field(default_factory=lambda: {"cpus": 4, "gpus": 1})
    score_floor: float = 0.0  # cancel mid-run if progress drops below this (0 = off)
    #: Below this a launch of the type is not made at all.
    budget_floor: dict[str, float] = field(default_factory=dict)


@dataclass
class ImpressCfg:
    """The one workflow type of a run with --spec.

    Its spending limit, resources and times come from the IMPRESS spec; what is
    set here replaces them.
    """

    spending_limit: dict[str, float] | None = None
    budget_floor: dict[str, float] | None = None
    resources: dict[str, Any] | None = None
    stale_timeout_s: float | None = None
    score_floor: float = 0.0  # cancel mid-run if progress drops below this (0 = off)

    def overrides(self) -> dict[str, Any]:
        """The WorkflowConfig fields that the configuration sets."""
        fields = ("spending_limit", "budget_floor", "resources", "stale_timeout_s")
        return {f: getattr(self, f) for f in fields if getattr(self, f) is not None}


@dataclass
class ImpressWorkflowsCfg:
    impress: ImpressCfg = field(default_factory=ImpressCfg)
    # The three workflow types of the multi-arm experiments, steered by the
    # scheduling policy.  A small per-launch reservation each, so all three
    # fit in the campaign's budget at once.
    high_yield: WorkflowCfg = field(
        default_factory=lambda: WorkflowCfg(
            spending_limit={"cpu_hours": 0.5, "gpu_hours": 0.5},
            resources={"cpus": 4, "gpus": 1},
        )
    )
    marginal: WorkflowCfg = field(
        default_factory=lambda: WorkflowCfg(
            spending_limit={"cpu_hours": 0.5, "gpu_hours": 0.5},
            resources={"cpus": 4, "gpus": 1},
        )
    )
    dead_end: WorkflowCfg = field(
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
