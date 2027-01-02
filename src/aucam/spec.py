"""Campaign and workflow specification classes."""

from __future__ import annotations

import inspect
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, field_validator, model_validator

from .types import CHARGEABLE_RESOURCES, WorkflowResult

# The campaign modules all log as "<package>.campaign".
logger = logging.getLogger(f"{__package__}.campaign")


def _non_negative(value: object) -> bool:
    """A finite number >= 0 (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value >= 0


def env_name_part(key: object) -> str:
    """``key`` as the tail of a variable name: ``CM_RESOURCES_<tail>``.

    Upper-cased; every character other than A-Z, 0-9 and _ becomes _.
    ``"my-key"`` -> ``"MY_KEY"``.
    """
    return re.sub(r"[^A-Z0-9_]", "_", str(key).upper())


def accepts_keyword(fn: Any, name: str) -> bool:
    """True if ``fn`` can be called with ``name=...``.

    A positional-only parameter of that name cannot be passed by keyword, and
    AuCaM passes reporter, flow and context by keyword; ``**kwargs`` alone does
    not count (the workflow did not ask for it).
    """
    try:
        param = inspect.signature(fn).parameters.get(name)
    except (ValueError, TypeError):
        return False
    return param is not None and param.kind not in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.VAR_POSITIONAL,
        inspect.Parameter.VAR_KEYWORD,
    )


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

    Every workflow is one AsyncFlow block — CM's unit of launch, cancellation
    and accounting.  ``workflow`` is its body: an async function with a ``flow``
    parameter, through which AuCaM passes the campaign's WorkflowEngine.  It
    submits its work as ``@flow`` tasks, so that the work runs on the
    allocation, is cancelled with the workflow and is charged to it::

          async def my_wf(flow, reporter: WorkflowReporter) -> None:
              @flow.function_task
              async def _step_a(): ...
              @flow.function_task
              async def _step_b(a_result): ...
              await reporter.emit(score=await _step_b(_step_a()))

    To run a program, wrap it in such a function::

          async def my_program(flow) -> None:
              @flow.executable_task
              async def _run():
                  return "./sim --fast"
              await _run(task_description={"process_templates": [(4, {})]})

    A function already decorated with ``@flow.block`` works too.
    """

    name: str
    workflow: Callable
    # Starting spending limit for workflows of this type, per dimension (e.g.
    # {"cpu_hours": 2.0}; required): used as given until AuCaM has learned the
    # type's cost (then learned cost + size_margin).  It is also the estimate
    # AuCaM holds against the campaign while a workflow runs.
    # A LaunchRequest can set an amount for one workflow.  While a workflow runs,
    # its limit is held against the campaign's spending limit; the workflow
    # receives it (context["spending_limit"]); and AuCaM cancels it once
    # its spending so far exceeds the limit.
    spending_limit: dict[str, float] = {}
    # Minimum spending_limit per dimension that makes a launch viable.  When
    # AuCaM would pass a spending_limit smaller than this floor in any dimension,
    # it drops the request (unfit_dropped++) before the workflow starts rather
    # than letting it spin up only to be immediately rejected inside.  For
    # IMPRESS workflows this is populated automatically from the offer's per-cycle
    # cost floor; for other workflows set it to the smallest meaningful budget.
    budget_floor: dict[str, float] = {}
    # The allocation a workflow of this type is given: the CPUs and GPUs it may
    # use at once, e.g. {"cpus": 8, "gpus": 1}.  The workflow receives it
    # (context["resources"]) and sizes its tasks to it; the engine's backend
    # places those tasks and decides what its nodes hold.  A LaunchRequest can
    # set it for one workflow, and AuCaM raises it as it learns the type's peak
    # use (learn=False keeps it exactly as declared).
    #
    # It is also the rate AuCaM charges by when a workflow reports nothing:
    # cpus → cpu_hours and gpus → gpu_hours, one unit per hour of run time.
    # Those two are the only amounts a rate comes from; any other key reaches the
    # workflow but adds nothing to the bill, and AuCaM says so when the type is
    # built.
    resources: dict[str, float] = {}
    # Optional override for that charge rate, in the campaign's own budget
    # dimensions, e.g. {"cpu_hours": 16.0} for a node charged as 16 CPU-hours an
    # hour however many CPUs the allocation holds, or {"llm_tokens": 2000.0} for
    # a dimension that is not hardware at all.  Declared, it is used as given
    # and resources still says what the workflow may use; left empty, the rate
    # comes from resources.
    #
    # It is a rate per hour of run time, not a rate per CPU: a type declaring
    # {"cpu_hours": 1.0} is charged 1.0 an hour whether it holds one CPU or
    # four, which is how a facility that bills whole nodes charges.  Leave it
    # empty for the opposite, where the bill follows the hardware: the rate is
    # then the CPUs and GPUs themselves, and it rises with them as AuCaM learns
    # the type's peak use.
    #
    # This field is never learned or corrected -- a wrong figure stays wrong for
    # the whole campaign -- so a campaign that needs accurate spending has its
    # workflows report their own (reporter.emit(metrics={"cpu_hours": ...})).
    # With no amount a rate comes from, a workflow that reports nothing
    # cannot be charged at all, and AuCaM sets the type aside rather than run
    # it against a budget it cannot track.
    cost_rate: dict[str, float] = {}
    # False: every workflow of this type gets exactly what is declared --
    # spending_limit and resources as written -- and AuCaM neither learns nor
    # raises them.  Set it where the declared figures are authoritative.  A
    # LaunchRequest can still set an amount for one workflow.  A type charged at
    # a rate derived from resources has that rate raised with them, so declare
    # cost_rate or set this False for a fallback rate that stays put.
    learn: bool = True
    # Graceful cancel: seconds this workflow gets to save its state and
    # exit after AuCaM sends it CANCEL (reporter.poll() returns
    # CampaignDecision.CANCEL; a program reads it with
    # aucam-report signal); after that, or with 0, AuCaM cancels it at once.
    # None: CampaignSpec.cancel_grace_s.  Only give a grace period to
    # workflows that check for CANCEL — others keep running (and holding
    # budget) until it ends.
    cancel_grace_s: float | None = None
    # PAUSE timeout: cancel the workflow if it has not picked up a PAUSE
    # signal (reporter.poll()) within this many seconds.  None: no check.
    pause_timeout_s: float | None = None
    # Set True only for workflows that handle PAUSE/RESUME: in Python via
    # reporter.poll() + wait_for_resume(); in a program via
    # aucam_client.Reporter.poll_signal() (needs a remote DataBackend).
    supports_pause: bool = False
    launch_on_start: bool = True
    # Most workflows of this type running at once; None:
    # CampaignBudget.max_concurrency_per_workflow.  max_concurrent_workflows
    # still caps the whole campaign.
    max_running: int | None = None
    max_wall_time_s: float | None = None
    # Auto-cancel if the workflow's reporter goes silent longer than this.
    # Only checked for workflows that have emitted at least one report.
    # Set to at least 3× the workflow's expected report interval.
    stale_timeout_s: float | None = None
    on_completion: Callable[[WorkflowResult], None] | None = None
    # Auto-cancel a workflow that was launched but never started within this
    # many seconds (None: never).  A workflow whose task sits in the
    # backend's queue is charged from its launch, so it does hit
    # max_wall_time_s and its spending limit in the end -- but only after
    # burning them; this ends it as soon as the wait is plainly too long,
    # and says so.  With it set, the block's own start does not count as the
    # workflow's start (its first task may still be queued): the run clock is
    # corrected by its first task event or report instead.
    max_start_wait_s: float | None = None
    # The ``name`` of each engine backend this workflow routes tasks to, as in
    # ``@flow.function_task(backend="compute")``.  AuCaM checks them against the
    # engine before anything starts (for a workflow added later: when it is
    # added), so an engine built without one is an error up front rather than
    # a failure in every workflow.  Empty: only the engine's default backend.
    backends: list[str] = []
    # Its program keeps running, and reporting through Redis or Dragon, when
    # AuCaM stops: after a restart AuCaM follows it by its reports instead of
    # running it again.  Only for a block that does nothing after its program
    # ends, and a program that finishes with `aucam-report done`.
    survives_restart: bool = False

    # extra="forbid": an unknown field is a mistake, not something to ignore.
    # Pydantic's default silently discards it, so a typo or a renamed setting
    # (policy= for scheduling_policy=, reserve_after= for reserve_after_s=)
    # vanishes and the campaign quietly runs on defaults.
    model_config = {"arbitrary_types_allowed": True, "extra": "forbid"}

    @model_validator(mode="before")
    @classmethod
    def _no_removed_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and "declared_spending" in data:
            raise ValueError(
                "declared_spending was removed: set spending_limit (the starting "
                "limit per workflow) and resources; a workflow that reports no "
                "spending is charged resources × run time.  See "
                "https://radical-cybertools.github.io/aucam/budget/."
            )
        if isinstance(data, dict) and "block" in data:
            raise ValueError("block was renamed: use workflow=")
        # Unknown fields are refused anyway; these get told what replaced them.
        gone = [
            k
            for k in ("launch_cmd", "env", "task_description")
            if isinstance(data, dict) and k in data
        ]
        if gone:
            raise ValueError(
                f"{', '.join(gone)} removed: every workflow is an AsyncFlow block.  Wrap the "
                "program in a function that takes flow and runs it as a "
                "@flow.executable_task, and pass that as workflow.  See "
                "https://radical-cybertools.github.io/aucam/workflows/#running-a-program."
            )
        return data

    def model_post_init(self, __context: Any) -> None:
        name = f"WorkflowConfig '{self.name}'"
        if not accepts_keyword(self.workflow, "flow"):
            raise ValueError(
                f"{name}: workflow must accept a parameter named flow, the AsyncFlow "
                "engine its tasks run on: async def my_workflow(flow, ...)"
            )
        if not self.spending_limit:
            raise ValueError(
                f"{name}: spending_limit is required, e.g. spending_limit="
                '{"cpu_hours": 2.0} (the starting limit per workflow)'
            )
        if "wall_hours" in self.spending_limit:
            raise ValueError(f"{name}: spending_limit has no wall_hours; use max_wall_time_s")
        for key, value in self.spending_limit.items():
            if not (_non_negative(value) and value > 0):
                raise ValueError(
                    f"{name}: spending_limit[{key!r}] must be above 0 and finite, got "
                    f"{value!r}; leave out "
                    "a dimension that workflows of this type do not spend"
                )
        if "wall_hours" in self.cost_rate:
            raise ValueError(f"{name}: cost_rate has no wall_hours; use max_wall_time_s")
        for key, value in self.cost_rate.items():
            if not _non_negative(value):
                raise ValueError(
                    f"{name}: cost_rate[{key!r}] is the cost per hour of run time and "
                    f"must be a finite number >= 0; got {value!r}"
                )
        for field_name in ("resources", "budget_floor"):
            for key, value in getattr(self, field_name).items():
                if not _non_negative(value):
                    raise ValueError(
                        f"{name}: {field_name}[{key!r}] must be a finite number >= 0, got {value!r}"
                    )

    @field_validator("resources")
    @classmethod
    def _warn_about_resources_that_cannot_be_charged(cls, v):
        """Say so when an amount here will never reach the bill.

        A charge rate is derived from cpus and gpus only.  Any other key is
        still handed to the workflow in ``context["resources"]``, which is a
        legitimate way to tell it something, so this does not reject it -- but a
        type that declares only such keys and reports no spending of its own
        cannot be charged at all, and AuCaM sets it aside.  Reaching that by way
        of a misspelling is worth a word.
        """
        unpriced = sorted(set(v) - set(CHARGEABLE_RESOURCES))
        if unpriced:
            it = "it" if len(unpriced) == 1 else "them"
            logging.getLogger(__name__).warning(
                "resources %s: no charge rate comes from %s, only from %s. The "
                "workflow still receives %s; declare cost_rate to say what an hour "
                "of this type costs.",
                ", ".join(unpriced),
                it,
                " and ".join(sorted(CHARGEABLE_RESOURCES)),
                it,
            )
        return v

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
    # (every comparison with it is false), so neither is accepted.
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

    @field_validator("pause_timeout_s")
    @classmethod
    def _check_pause_timeout(cls, v):
        if v is not None and not (_non_negative(v) and v > 0):
            raise ValueError("pause_timeout_s must be a finite number > 0 (or None)")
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
    spending — lifetime spending limit per dimension
               (e.g. {"gpu_hours": 100.0} = stop launching after 100 GPU·h).
               Tracked in the BudgetAllocator ledger; checked by the scheduler.
    """

    max_concurrent_workflows: int
    max_concurrency_per_workflow: int
    spending: dict[str, float] = field(default_factory=dict)
    # What happens when actual spending (charged + what running workflows have
    # used so far) goes past the spending limit: "cancel" — cancel the
    # running workflows (gracefully, if their type has a cancel_grace_s),
    # charge what they used and end with spending_limit; "finish" — let them
    # finish (the campaign can end above its limit).
    on_limit: str = "cancel"
    # How much work AuCaM keeps in flight.  Not how busy the nodes are: the
    # engine's backend places tasks and decides what its nodes can hold.  This
    # is about AuCaM not handing the backend more than it can absorb.
    # max_waiting_tasks — above this many tasks ready but not running yet (not
    #   yet handed to the backend, or queued in it), fewer workflows may run,
    #   and below half of it one more may; tasks still waiting for their
    #   dependencies do not count, since more resources would not start them.
    #   None: 2 × max_concurrent_workflows.  Needs engine telemetry for the
    #   task counts; without it nothing changes and
    #   max_concurrent_workflows alone applies.
    max_waiting_tasks: int | None = None

    def __post_init__(self) -> None:
        if self.on_limit not in ("cancel", "finish"):
            raise ValueError("on_limit must be 'cancel' or 'finish'")
        if self.max_waiting_tasks is not None and self.max_waiting_tasks < 0:
            raise ValueError("max_waiting_tasks must be >= 0, or None")
        for name in ("max_concurrent_workflows", "max_concurrency_per_workflow"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        for key, value in (self.spending or {}).items():
            if not _non_negative(value):
                raise ValueError(f"spending[{key!r}] must be a number >= 0, got {value!r}")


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
    # Once a request has waited this many seconds only because its allocation
    # did not fit what was left while other workflows ran, AuCaM starts no
    # request of a lower priority until it fits.  Without it, small workflows
    # that do fit can keep a large one waiting for as long as they are queued.
    # None: never hold a slot.
    reserve_after_s: float | None = None
    shutdown_timeout_s: float = 120.0
    # Finished successful workflows of a type needed before AuCaM uses their
    # mean spending (learned cost) and peak resource use instead of the type's
    # starting values.
    min_cost_samples: int = 3
    # Default WorkflowConfig.cancel_grace_s for workflow types that set none.
    # 0: cancel at once.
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
    # no workflows running or paused, and at least one policy cycle run.
    # Requests held by a dependency do not keep it open.  "auto" (default) = max(5 s,
    # policy_interval_s), so decide() gets at least one cycle to add work;
    # None = never end an idle campaign (it ends by goals, terminate, the
    # spending limit or a signal).
    idle_exit_s: float | Literal["auto"] | None = "auto"
    # When the last run with this name and checkpoint_dir finished on its own
    # (goals, terminate, idle, spending limit), whether this run is related to
    # it.  False (default): a new, independent run — e.g. one whose spec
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
    # A workflow type that keeps failing waits before it is launched again: not
    # after its first failure in a row, then 1, 2, 4 ... seconds from the launch
    # of the run that failed, up to this many.  A success ends it, and other
    # types are not held up.  Without it, runs that fail at once are launched
    # again as fast as the engine allows.  0: never wait.
    max_relaunch_wait_s: float = 60.0

    # extra="forbid": an unknown field is a mistake, not something to ignore.
    # Pydantic's default silently discards it, so a typo or a renamed setting
    # (policy= for scheduling_policy=, reserve_after= for reserve_after_s=)
    # vanishes and the campaign quietly runs on defaults.
    model_config = {"arbitrary_types_allowed": True, "extra": "forbid"}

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
        if isinstance(v, (int, float)) and not _non_negative(v):
            raise ValueError("idle_exit_s must be a finite number >= 0, 'auto' or None")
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
        self._check_every_type_can_start(names)
        if not (_non_negative(self.policy_interval_s) and self.policy_interval_s > 0):
            raise ValueError(f"policy_interval_s must be > 0, got {self.policy_interval_s!r}")
        for name in (
            "shutdown_timeout_s",
            "age_threshold_s",
            "cancel_grace_s",
            "max_relaunch_wait_s",
        ):
            if not _non_negative(getattr(self, name)):
                raise ValueError(f"{name} must be a number >= 0, got {getattr(self, name)!r}")
        if self.reserve_after_s is not None and not _non_negative(self.reserve_after_s):
            raise ValueError(
                f"reserve_after_s must be a number >= 0 or None, got {self.reserve_after_s!r}"
            )
        if isinstance(self.max_queue_depth, bool) or self.max_queue_depth < 1:
            raise ValueError(f"max_queue_depth must be >= 1, got {self.max_queue_depth!r}")
        timeout = self.decide_timeout_s
        if timeout is not None and not (_non_negative(timeout) and timeout > 0):
            raise ValueError(f"decide_timeout_s must be > 0 or None, got {timeout!r}")

    def _check_every_type_can_start(self, names: list[str]) -> None:
        """A dependency is met once any one source succeeded, so a type can start
        if it has none, or if one of its sources can.  The rest wait for each other."""
        targets = {d.target for d in self.dependencies}
        can_start = {n for n in names if n not in targets}
        while more := {d.target for d in self.dependencies if d.source in can_start} - can_start:
            can_start |= more
        stuck = [n for n in names if n not in can_start]
        if stuck:
            raise ValueError(
                f"workflow types {stuck} can never start: they depend only on each other. Let "
                "one of them start without a dependency, or on a type that can"
            )

    def idle_exit_after(self) -> float | None:
        """Seconds of idleness after which the campaign ends (None = never)."""
        if self.idle_exit_s is None:
            return None
        if self.idle_exit_s == "auto":
            return max(5.0, self.policy_interval_s)
        return float(self.idle_exit_s)

    def _warn_if_unchargeable(self, workflows: list[WorkflowConfig]) -> None:
        """Say up front what AuCaM will only be able to charge if it is reported.

        A dimension no charge rate can be derived for has no fallback: a run
        that completes without reporting it cannot be charged for it, and AuCaM
        sets the type aside when that happens.  That is much better said before
        the campaign starts than discovered an hour in.

        Asked of _charge_rate rather than of the two fields, because a non-empty
        resources is not the same as a chargeable one: {"llm_tokens": 2000} and
        {"cpus": 0} both read as a declaration and yield no rate at all.
        """
        if not self.budget.spending:
            return
        from ._campaign_support import _charge_rate  # noqa: PLC0415

        example = sorted(self.budget.spending)[0]
        for wfc in workflows:
            rate = _charge_rate(wfc.resources, wfc.cost_rate)
            if not rate:
                logger.warning(
                    "[CM] %s: workflow type %r declares no amount a charge rate comes from, so "
                    "AuCaM can charge it only what its workflows report themselves.  A run "
                    "that completes without reporting %s cannot be charged, and the type is "
                    "then set aside.  Either have its workflows report their spending, or "
                    "give it a fallback, e.g. cost_rate={%r: <cost per hour>}.",
                    self.name,
                    wfc.name,
                    " / ".join(sorted(self.budget.spending)),
                    example,
                )
                continue
            # Its own limit names what it is expected to spend.
            missing = sorted((set(wfc.spending_limit) & set(self.budget.spending)) - set(rate))
            if missing:
                logger.warning(
                    "[CM] %s: the campaign limits %s and workflow type %r has a "
                    "spending_limit for it, but no charge rate covers it%s.  Its workflows "
                    "must report it under exactly that name, 0 included: a run that "
                    "completes without it cannot be charged, and the type is then set aside.",
                    self.name,
                    " / ".join(missing),
                    wfc.name,
                    " (cost_rate replaces the rate from resources)" if wfc.cost_rate else "",
                )

    def model_post_init(self, __context: Any) -> None:
        self._check_values()
        self._warn_if_unchargeable(self.workflows)
        if self.data_backend is None:
            from .data_backend import LocalDictBackend  # noqa: PLC0415

            object.__setattr__(self, "data_backend", LocalDictBackend())
