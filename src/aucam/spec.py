"""Campaign and workflow specification classes."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, field_validator, model_validator

from .types import WorkflowResult


def _non_negative(value: object) -> bool:
    """A finite number >= 0 (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value >= 0


# A shell variable name: what the command-line wrapper may export.
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def env_name_part(key: object) -> str:
    """``key`` as the tail of a variable name: ``CM_CTX_<tail>``.

    Upper-cased; every character other than A-Z, 0-9 and _ becomes _, so a
    key from a LaunchRequest (written by a controller, maybe an AI policy)
    can never inject shell code.  ``"my-key"`` -> ``"MY_KEY"``.
    """
    return re.sub(r"[^A-Z0-9_]", "_", str(key).upper())


if TYPE_CHECKING:
    pass


def resources_from_task_description(td: dict[str, Any] | None) -> dict[str, float]:
    """The CPUs / GPUs a command-line task requests, from its task_description.

    RADICAL-Pilot: ``ranks`` × ``cores_per_rank`` CPUs and ``ranks`` ×
    ``gpus_per_rank`` GPUs.  Dragon: one process per ``process_template``, or
    the ranks of ``process_templates`` [(ranks, template), ...]; each counts
    as ``cores_per_rank`` CPUs (default 1) and ``gpus_per_rank`` GPUs.  Empty
    when the description states no resources.
    """
    td = td or {}
    if "process_templates" in td:
        ranks = sum(int(n) for n, _ in td["process_templates"])
    elif "process_template" in td:
        ranks = 1
    elif any(k in td for k in ("ranks", "cores_per_rank", "gpus_per_rank")):
        ranks = int(td.get("ranks", 1))
    else:
        return {}
    out = {"cpus": float(ranks * float(td.get("cores_per_rank", 1)))}
    gpus = ranks * float(td.get("gpus_per_rank", 0))
    if gpus:
        out["gpus"] = float(gpus)
    return out


@dataclass
class WorkflowDependency:
    """Declares that `target` may not launch until `source` completes and `condition` passes."""

    source: str
    target: str
    condition: Callable[[WorkflowResult], bool] = field(
        default_factory=lambda: lambda r: r.returncode == 0
    )


class WorkflowConfig(BaseModel):
    """Configuration for one workflow type within a campaign.

    Every workflow runs as one AsyncFlow block — CM's unit of launch,
    cancellation and accounting.  A command-line workflow (``launch_cmd``) is a
    block containing one executable task.  A Python workflow (``block``) is the
    block body: it should submit its compute steps as ``@flow`` tasks (declare a
    ``flow`` parameter to receive the engine) so they run on the allocation, are
    cancelled with the workflow, and are charged to it.  Example::

          async def my_wf(reporter: WorkflowReporter, flow=None) -> None:
              if flow is not None:
                  @flow.function_task
                  async def _step_a(): ...
                  @flow.function_task
                  async def _step_b(a_result): ...
                  a = _step_a()
                  await _step_b(a)
              else:
                  ...  # pure-asyncio fallback
    """

    name: str
    block: Callable | None = None
    launch_cmd: list[str] | None = None
    # Starting spending limit for workflows of this type, per dimension (e.g.
    # {"cpu_hours": 2.0}; required): used as given until AuCaM has learned the
    # type's cost (then learned cost + size_margin).  It is also the estimate
    # AuCaM holds against the campaign while a workflow runs.
    # A LaunchRequest can set an amount for one workflow.  While a workflow runs,
    # its limit is held against the campaign's spending limit; the workflow
    # receives it (context["spending_limit"] for a Python workflow,
    # CM_SPENDING_LIMIT_<DIM> for a command-line one); and AuCaM cancels it once
    # its spending so far exceeds the limit.
    spending_limit: dict[str, float] = {}
    # Minimum spending_limit per dimension that makes a launch viable.  When
    # AuCaM would pass a spending_limit smaller than this floor in any dimension,
    # it drops the request (unfit_dropped++) before the workflow starts rather
    # than letting it spin up only to be immediately rejected inside.  For
    # IMPRESS workflows this is populated automatically from the offer's per-cycle
    # cost floor; for other workflows set it to the smallest meaningful budget.
    budget_floor: dict[str, float] = {}
    # Starting resources each workflow of this type may use at once, e.g.
    # {"cpus": 8, "gpus": 1} (required): used until AuCaM has learned the
    # type's peak use.  A command-line workflow can leave it out: AuCaM takes it
    # from task_description (ranks × cores_per_rank CPUs, ranks × gpus_per_rank
    # GPUs).  When a workflow's spending is not measured otherwise, AuCaM
    # charges what it was given × its run time (CPU / GPU hours).
    # A LaunchRequest can set them for one workflow.  The workflow receives them
    # (context["resources"], or CM_RESOURCES_<KEY> for a command-line program)
    # and must size its tasks to them; AuCaM cancels a workflow that uses more
    # (measured from its running tasks, or reported as cpus_in_use / gpus_in_use).
    resources: dict[str, float] = {}
    # False: every workflow of this type gets the same amount — spending_limit /
    # resources as given — and AuCaM does not learn or raise it.  A LaunchRequest can still set an
    # amount for one workflow.
    learn: bool = True
    # Graceful cancel (P1): seconds this workflow gets to save its state and
    # exit after AuCaM sends it CANCEL (reporter.poll() returns
    # CampaignDecision.CANCEL; a command-line program reads it with
    # aucam-report signal); after that, or with 0, AuCaM cancels it at once.
    # None: CampaignSpec.cancel_grace_s.  Only give a grace period to
    # workflows that check for CANCEL — others keep running (and holding
    # budget) until it ends.
    cancel_grace_s: float | None = None
    # PAUSE timeout (P1): cancel the workflow if it has not picked up a PAUSE
    # signal (reporter.poll()) within this many seconds.  None: no check.
    pause_timeout_s: float | None = None
    # Set True only for workflows that handle PAUSE/RESUME: Python workflows via
    # reporter.poll() + wait_for_resume(); launch_cmd programs via
    # aucam_client.Reporter.poll_signal() (needs a remote DataBackend).
    supports_pause: bool = False
    launch_on_start: bool = True
    # Most workflows of this type running at once (W1); None:
    # CampaignBudget.max_concurrency_per_workflow.  max_concurrent_workflows
    # still caps the whole campaign.
    max_running: int | None = None
    max_wall_time_s: float | None = None
    # Auto-cancel if the workflow's reporter goes silent longer than this.
    # Only checked for workflows that have emitted at least one report.
    # Set to at least 3× the workflow's expected report interval.
    stale_timeout_s: float | None = None
    # launch_cmd only: extra environment variables exported by the inline
    # wrapper script.  Python workflows run inside CM's process and get their inputs as
    # arguments (reporter, flow=, context=), not through the environment.
    env: dict[str, str] = {}
    # launch_cmd only: resource request of the executable task, passed to AsyncFlow
    # as its task_description (backend-specific, e.g. {"ranks": 4,
    # "cores_per_rank": 8, "gpus_per_rank": 1}, or Dragon's process_template(s)).
    # Also the workflow's resources when it sets none.
    task_description: dict[str, Any] = {}
    on_completion: Callable[[WorkflowResult], None] | None = None
    # Auto-cancel a workflow that was launched but never started within this
    # many seconds (None: never).  A workflow whose task sits in the
    # backend's queue is charged from its launch (B7), so it does hit
    # max_wall_time_s and its spending limit in the end -- but only after
    # burning them; this ends it as soon as the wait is plainly too long,
    # and says so.  Only command-line workflows can be in that state; a
    # Python block runs inside AuCaM and starts at once.
    max_start_wait_s: float | None = None

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("env")
    @classmethod
    def _env_names(cls, env: dict[str, str]) -> dict[str, str]:
        bad = [k for k in env if not ENV_NAME.fullmatch(k)]
        if bad:
            raise ValueError(
                f"env names must be shell variable names (letters, digits, _; "
                f"not starting with a digit): {bad}"
            )
        return env

    @model_validator(mode="before")
    @classmethod
    def _no_declared_spending(cls, data: Any) -> Any:
        if isinstance(data, dict) and "declared_spending" in data:
            raise ValueError(
                "declared_spending was removed: set spending_limit (the starting "
                "limit per workflow) and resources; AuCaM charges unmeasured "
                "workflows resources × run time.  See the developer guide, "
                "'Changes from earlier versions'."
            )
        return data

    def model_post_init(self, __context: Any) -> None:
        name = f"WorkflowConfig '{self.name}'"
        if self.block is None and self.launch_cmd is None:
            raise ValueError(f"{name}: one of block or launch_cmd is required")
        if self.block is not None and self.launch_cmd is not None:
            raise ValueError(f"{name}: block and launch_cmd are mutually exclusive")
        if not self.spending_limit:
            raise ValueError(
                f"{name}: spending_limit is required, e.g. spending_limit="
                '{"cpu_hours": 2.0} (the starting limit per workflow)'
            )
        if "wall_hours" in self.spending_limit:
            raise ValueError(f"{name}: spending_limit has no wall_hours; use max_wall_time_s")
        derived = resources_from_task_description(self.task_description)
        if derived and self.resources:
            for key in ("cpus", "gpus"):
                if float(self.resources.get(key, 0)) != derived.get(key, 0.0):
                    raise ValueError(
                        f"{name}: resources {self.resources} disagree with task_description "
                        f"({derived}); set only task_description"
                    )
        if not self.resources:
            self.resources = derived
        if not any(float(self.resources.get(k, 0) or 0) > 0 for k in ("cpus", "gpus")):
            raise ValueError(
                f"{name}: resources is required, e.g. resources="
                '{"cpus": 4} (a command-line workflow can give a task_description instead)'
            )

    @field_validator("max_running")
    @classmethod
    def _check_max_running(cls, v):
        if v is not None and v < 1:
            raise ValueError("max_running must be >= 1 (or None)")
        return v

    @field_validator("max_start_wait_s")
    @classmethod
    def _check_max_start_wait(cls, v):
        if v is not None and not (_non_negative(v) and v > 0):
            raise ValueError("max_start_wait_s must be a finite number > 0 (or None)")
        return v

    # A limit of 0 or less would cancel every workflow of the type at the
    # first policy cycle, and a NaN would silently switch the check off
    # (every comparison with it is false), so neither is accepted (M7).
    @field_validator("max_wall_time_s")
    @classmethod
    def _check_max_wall_time(cls, v):
        if v is not None and not (_non_negative(v) and v > 0):
            raise ValueError("max_wall_time_s must be a finite number > 0 (or None)")
        return v

    @field_validator("stale_timeout_s")
    @classmethod
    def _check_stale_timeout(cls, v):
        if v is not None and not (_non_negative(v) and v > 0):
            raise ValueError("stale_timeout_s must be a finite number > 0 (or None)")
        return v

    @field_validator("cancel_grace_s")
    @classmethod
    def _check_cancel_grace(cls, v):
        # 0 is meaningful here: cancel at once, without asking first.
        if v is not None and not _non_negative(v):
            raise ValueError("cancel_grace_s must be a finite number >= 0 (or None)")
        return v


@dataclass
class CampaignBudget:
    """Resource limits for one campaign.

    max_concurrent_workflows     — workflows running at once in this campaign.
    max_concurrency_per_workflow — running instances per workflow type.
    capacity — the total resources of the allocation the campaign runs on,
               e.g. {"cpus": 512, "gpus": 16} (required).  A workflow starts only
               if the resources it is given fit what is free: capacity minus
               what the running workflows were given.  A resource the
               capacity does not name counts as 0.
    spending — lifetime spending limit per dimension
               (e.g. {"gpu_hours": 100.0} = stop launching after 100 GPU·h).
               Tracked in the BudgetAllocator ledger; checked by the scheduler.
    """

    max_concurrent_workflows: int
    max_concurrency_per_workflow: int
    capacity: dict[str, float]
    spending: dict[str, float] = field(default_factory=dict)
    # What happens when actual spending (charged + what running workflows have
    # used so far) goes past the spending limit (B6): "cancel" — cancel the
    # running workflows (gracefully, if their type has a cancel_grace_s),
    # charge what they used and end with spending_limit; "finish" — let them
    # finish (the campaign can end above its limit).
    on_limit: str = "cancel"
    # Load-aware launching (L1).  With RHAPSODY / AsyncFlow telemetry, how many
    # workflows may run follows how busy the allocation's nodes are and how
    # many tasks wait to run; max_concurrent_workflows stays the upper limit.
    # Without telemetry nothing changes.
    # target_utilization — while the nodes' CPU / GPU use (0–1, smoothed) is
    #   below this and few tasks wait, one more workflow may run each cycle;
    #   None turns load-aware launching off.
    # max_waiting_tasks — above this many tasks waiting (not yet handed to the
    #   backend, or queued in it), fewer workflows may run; None:
    #   2 × max_concurrent_workflows.
    # overcommit — while there is room (as above), give out up to this many
    #   times the capacity in CPUs / GPUs; 1.0: never more than the capacity.
    target_utilization: float | None = 0.85
    max_waiting_tasks: int | None = None
    overcommit: float = 1.0

    def __post_init__(self) -> None:
        if self.on_limit not in ("cancel", "finish"):
            raise ValueError("on_limit must be 'cancel' or 'finish'")
        if self.target_utilization is not None and not 0 < self.target_utilization <= 1:
            raise ValueError("target_utilization must be in (0, 1], or None")
        if self.max_waiting_tasks is not None and self.max_waiting_tasks < 0:
            raise ValueError("max_waiting_tasks must be >= 0, or None")
        if self.overcommit < 1:
            raise ValueError("overcommit must be >= 1.0")
        for name in ("max_concurrent_workflows", "max_concurrency_per_workflow"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        for key, value in (self.spending or {}).items():
            if not _non_negative(value):
                raise ValueError(f"spending[{key!r}] must be a number >= 0, got {value!r}")
        from .types import RESOURCE_KEYS  # noqa: PLC0415

        if not isinstance(self.capacity, dict) or not self.capacity:
            raise ValueError('capacity is required, e.g. capacity={"cpus": 64}')
        for key, value in self.capacity.items():
            if key not in RESOURCE_KEYS:
                raise ValueError(f"capacity: unknown resource {key!r}; use {RESOURCE_KEYS}")
            if value is None or float(value) < 0:
                raise ValueError(f"capacity[{key!r}] must be >= 0")


class CampaignSpec(BaseModel):
    """Full specification of a campaign, passed to ``CampaignManager.run()``."""

    name: str
    budget: CampaignBudget
    controller: Any
    workflows: list[WorkflowConfig]
    dependencies: list[WorkflowDependency] = []
    policy_interval_s: float = 60.0
    max_queue_depth: int = 50
    age_threshold_s: float = 300.0
    shutdown_timeout_s: float = 120.0
    # Finished successful workflows of a type needed before AuCaM uses their
    # mean spending (learned cost) and peak resource use instead of the type's
    # starting values (B3).
    min_cost_samples: int = 3
    # Default WorkflowConfig.cancel_grace_s for workflow types that set none
    # (P1).  0: cancel at once.
    cancel_grace_s: float = 0.0
    # Longest the controller's decide() may take.  None (default): decide() runs
    # in the event loop with no limit.  A number: decide() runs in a thread, and
    # a cycle where it does not finish in time uses the built-in rules instead
    # (CampaignController.decide()), as does a cycle where decide() raises.
    decide_timeout_s: float | None = None
    # Optional live-telemetry channel; defaults to LocalDictBackend when None.
    data_backend: Any | None = None  # DataBackend
    # Directory to write/read checkpoint files.  None = no checkpointing.
    checkpoint_dir: str | None = None
    # Scheduling policy for this campaign.  None = a new BanditSchedulingPolicy().
    # The instance keeps what it learned; reuse it in the next campaign's spec
    # to carry that knowledge over.
    scheduling_policy: Any | None = None
    # End the campaign after it has been idle this many seconds: queue empty,
    # no workflows running or paused, no requests held by dependencies, and at
    # least one policy cycle run.  "auto" (default) = max(5 s,
    # policy_interval_s), so decide() gets at least one cycle to add work;
    # None = never end an idle campaign (it ends by goals, terminate, the
    # spending limit or a signal).
    idle_exit_s: float | Literal["auto"] | None = "auto"
    # When the last run with this name and checkpoint_dir finished on its own
    # (goals, terminate, idle, spending limit), whether this run is related to
    # it (R3).  False (default): a new, independent run — e.g. one whose spec
    # the caller already built from the last run's outcome.  True: start with
    # what the last run learned (per-type costs and resource use, the
    # scheduling policy's state); queue, counters, spending and goals start
    # fresh either way.  An interrupted run (signal, crash) always resumes.
    learn_from_last_run: bool = False
    # End the campaign after this many workflows in a row have failed (raised
    # or exited non-zero), with exit_reason "consecutive_failures": a campaign
    # whose every run fails at once otherwise relaunches until its spending
    # limit is used up.  A completed workflow resets the count; a cancelled
    # one leaves it as is.  None (default): never.
    max_consecutive_failures: int | None = None
    # Where to write the end-of-campaign summary (None: nowhere).  A log line
    # can be lost -- under Dragon a workflow that reconfigures root logging
    # takes AuCaM's own records with it -- so the same facts also go to a file.
    # A directory (existing, or a path ending in a separator) gets
    # "<campaign>_summary.txt" inside it; any other path is used as the file.
    summary_path: str | None = None
    # OURS, and last on purpose (CONTRIBUTING.md: a new field goes last with a
    # default, or the snapshot reports `CHANGED field_order`). NOTE this counts
    # policy CYCLES; upstream's `max_consecutive_failures` above counts WORKFLOWS.
    # End the campaign (exit reason "controller_failed") after this many policy
    # cycles in a row failed: the controller's decide() or observe() raised, or
    # the cycle itself raised.  A decide() that only timed out does not count.
    # None: never end it for this.
    max_consecutive_errors: int | None = 5

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("max_consecutive_errors")
    @classmethod
    def _check_max_consecutive_errors(cls, v):
        if v is not None and v < 1:
            raise ValueError("max_consecutive_errors must be >= 1 (or None)")
        return v

    @field_validator("summary_path")
    @classmethod
    def _check_summary_path(cls, v):
        if v is not None and not str(v).strip():
            raise ValueError("summary_path must be a path (or None)")
        return v

    @field_validator("min_cost_samples")
    @classmethod
    def _check_min_cost_samples(cls, v):
        if v < 1:
            raise ValueError("min_cost_samples must be >= 1")
        return v

    @field_validator("max_consecutive_failures")
    @classmethod
    def _check_max_consecutive_failures(cls, v):
        if v is not None and v < 1:
            raise ValueError("max_consecutive_failures must be >= 1 or None")
        return v

    @field_validator("idle_exit_s")
    @classmethod
    def _check_idle_exit_s(cls, v):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0:
            raise ValueError("idle_exit_s must be >= 0, 'auto' or None")
        return v

    def _check_values(self) -> None:
        """Names that must match and numbers that must be in range."""
        names = [w.name for w in self.workflows]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"workflow names must be unique: {dupes}")
        known = set(names)
        for dep in self.dependencies:
            missing = [n for n in (dep.source, dep.target) if n not in known]
            if missing:
                raise ValueError(
                    f"dependency {dep.source!r} -> {dep.target!r}: unknown workflow {missing}"
                )
        if not (_non_negative(self.policy_interval_s) and self.policy_interval_s > 0):
            raise ValueError(f"policy_interval_s must be > 0, got {self.policy_interval_s!r}")
        for name in ("shutdown_timeout_s", "age_threshold_s", "cancel_grace_s"):
            if not _non_negative(getattr(self, name)):
                raise ValueError(f"{name} must be a number >= 0, got {getattr(self, name)!r}")
        if isinstance(self.max_queue_depth, bool) or self.max_queue_depth < 1:
            raise ValueError(f"max_queue_depth must be >= 1, got {self.max_queue_depth!r}")
        timeout = self.decide_timeout_s
        if timeout is not None and not (_non_negative(timeout) and timeout > 0):
            raise ValueError(f"decide_timeout_s must be > 0 or None, got {timeout!r}")

    def idle_exit_after(self) -> float | None:
        """Seconds of idleness after which the campaign ends (None = never)."""
        if self.idle_exit_s is None:
            return None
        if self.idle_exit_s == "auto":
            return max(5.0, self.policy_interval_s)
        return float(self.idle_exit_s)

    def model_post_init(self, __context: Any) -> None:
        self._check_values()
        if self.data_backend is None:
            from .data_backend import LocalDictBackend  # noqa: PLC0415

            object.__setattr__(self, "data_backend", LocalDictBackend())
