"""Configuration, loaded from campaign_configs/*.yaml.

global.yaml is how AuCaM itself runs; campaign.yaml (laptop) and
campaign_hpc.yaml (Delta) hold the capacity, the goal, the controller and
scheduler settings, the stage workflow types and the IMPECCABLE workload.

The funnel's numbers -- library, stage errors, costs, caps, the per-target
budget, the fixture thresholds -- are NOT repeated here.  They come from the
mini-app's own workload file (``impeccable.workload``, e.g. its
``configs/pilot.yaml``), read with the mini-app's loader, so there is one
source for them.  ``impeccable.overrides`` changes single values of it.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent


def expand(value: str) -> str:
    """A configured path with ~ and $VARS resolved."""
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
class ControllerConfig:
    # split: the mini-app's own shape -- a coordinator and cfg.budget units per
    # target, no cancelling, no lending.  steer: AuCaM's controller.
    mode: str = "split"
    # One pool of targets x cfg.budget units for the campaign, instead of the
    # mini-app's cfg.budget units per target.  Applies to both modes.
    pooled: bool = True
    # steer only.  threshold: promote every compound past the mini-app's
    # fx_fg_threshold to fg.  rank: promote by P(lead), neediest target first,
    # while the leads expected in flight for that target are under margin.
    promote: str = "rank"
    p_admit: float = 0.05
    # steer+rank: fg runs at a time per target.  A target searches its library
    # in sequence: a second compound is worth starting once the first failed.
    fg_slots: int = 1
    # steer only: compounds worth promoting to keep ready per target.  Upstream
    # stages are pulled only while a target has fewer than this.
    ready_keep: int = 2
    # steer only: promote one compound at a time per target (a search).  False
    # promotes every qualifying compound at once, as a pipeline would.
    rate_limit: bool = True
    # steer only: cancel an fg run whose P(lead), after its first S3-FG sets,
    # is below p_cancel (and every fg run on a target that has its lead).
    cancel: bool = True
    p_cancel: float = 0.02
    # steer only: dock workflows kept queued or running ahead of cg.
    lookahead: int = 2


@dataclass
class BudgetConfig:
    max_concurrent: int = 16
    max_concurrency_per_workflow: int = 16
    capacity: dict[str, float] = field(default_factory=lambda: {"cpus": 8})
    spending: dict[str, float | None] = field(default_factory=dict)


@dataclass
class ImpeccableConfig:
    """Where the mini-app is, and which of its workloads to run."""

    # The agentic-impeccable example folder (it holds the `impeccable` package).
    dir: str = "${IMPECCABLE_DIR}"
    # A workload file, relative to `dir` unless absolute.
    workload: str = "configs/pilot.yaml"
    # Values of the workload to change, e.g. {seed: 2, budget: 3000}.
    overrides: dict[str, Any] = field(default_factory=dict)
    # With kernel `none`, each task sleeps its stage's duration times this.
    time_scale: float = 0.0

    def root(self) -> Path:
        return Path(expand(self.dir)).resolve()

    def ensure_importable(self) -> Path:
        """Put the mini-app's folder (and this one) on sys.path, and on
        PYTHONPATH for any worker processes (Dragon)."""
        root = self.root()
        if not (root / "impeccable" / "__init__.py").exists():
            raise OSError(
                f"no impeccable package under {root}: set IMPECCABLE_DIR (or impeccable.dir) "
                "to workflow-mini-apps/examples/agentic-impeccable"
            )
        for p in (str(root), str(HERE)):
            if p not in sys.path:
                sys.path.insert(0, p)
        parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        for p in (str(HERE), str(root)):
            if p not in parts:
                parts.insert(0, p)
        os.environ["PYTHONPATH"] = os.pathsep.join(parts)
        return root

    def load_workload(self, extra: dict[str, Any] | None = None):
        """The mini-app's frozen ``Config``, with the overrides applied."""
        root = self.ensure_importable()
        from impeccable import config as icfg  # noqa: PLC0415

        path = Path(expand(self.workload))
        if not path.is_absolute():
            path = root / path
        cfg = icfg.load(path)
        changes = {**self.overrides, **(extra or {})}
        if changes:
            hints = get_type_hints(icfg.Config)
            unknown = sorted(set(changes) - set(hints))
            if unknown:
                raise ValueError(f"unknown workload keys: {', '.join(unknown)}")
            cfg = dataclasses.replace(
                cfg, **{k: icfg._coerce(k, v, hints[k]) for k, v in changes.items()}
            )
        if cfg.kernel != "none" and cfg.kernel_s_per_rep <= 0:
            raise ValueError("kernel_s_per_rep must be > 0 when a kernel is set")
        return cfg


@dataclass
class StageConfig:
    """One stage workflow type.  `resources` is what it gets under the FIFO
    scheduler (the baseline); ImpeccablePolicy sizes it itself."""

    resources: dict[str, float] = field(default_factory=lambda: {"cpus": 1})
    spending_limit: dict[str, float] = field(default_factory=lambda: {"cpu_hours": 1.0})
    stale_timeout_s: float = 600.0


def _stages() -> dict[str, StageConfig]:
    return {
        "ml1": StageConfig(resources={"cpus": 1}),
        "dock": StageConfig(resources={"cpus": 4}),
        "cg": StageConfig(resources={"cpus": 2}),
        "fg": StageConfig(resources={"cpus": 2}),
    }


@dataclass
class CampaignConfig:
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    # fifo: queue order, each stage's fixed resources.  impeccable:
    # scheduler.ImpeccablePolicy (closest-to-a-lead first; sized to what is free).
    scheduler: str = "impeccable"
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    impeccable: ImpeccableConfig = field(default_factory=ImpeccableConfig)
    stages: dict[str, StageConfig] = field(default_factory=_stages)
    policy_interval_s: float = 0.2
    shutdown_timeout_s: float = 30.0
    max_consecutive_failures: int | None = 10
    checkpoint_dir: str | None = None
    summary_path: str | None = "summaries"


# ── loading ──────────────────────────────────────────────────────────────────


def _build(cls, data: Any, path: str = ""):
    """A (possibly nested) dataclass from plain YAML data; unknown keys warn."""
    if not is_dataclass(cls) or not isinstance(data, dict):
        return data
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    kwargs = {}
    for key, value in data.items():
        if key not in known:
            logger.warning(
                "[CONFIG] %s%s is not a setting this campaign reads — ignored", path, key
            )
            continue
        target = hints.get(key)
        if key == "stages" and cls is CampaignConfig:
            defaults = _stages()
            kwargs[key] = {
                **defaults,
                **{n: _build(StageConfig, v or {}, f"stages.{n}.") for n, v in value.items()},
            }
        elif is_dataclass(target):
            kwargs[key] = _build(target, value, f"{path}{key}.")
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
    return _build(CampaignConfig, _load_yaml(file)) or CampaignConfig()
