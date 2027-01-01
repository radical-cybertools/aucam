"""The scheduler: which queued stage workflow starts next, and with how many CPUs.

``ImpeccablePolicy`` is an AuCaM ``SchedulingPolicy``:

**select()** -- closest to a lead first.  Queued requests are ranked by stage
depth (``fg`` > ``cg`` > ``dock`` > ``ml1``), then by the score the controller
picked them by (lower first: a dG estimate, or minus P(lead) when the
controller ranks).  A compound one fg run away from being a lead never waits
behind a screen of 2,000 new ones, and the most promising compound in a stage
goes first.

**size()** -- the CPUs a workflow gets, from what is free now and what is
still queued:

* ``fg``: 1 CPU.  Its S3-FG sets then run one after another, and the
  controller can cancel the compound on the first set rather than pay for a
  second: under a unit budget those 5 units are the whole point, and two sets
  at once would gamble them before anything is known.
* ``cg``, ``dock``: one CPU per compound, up to what is free after setting
  aside one CPU for each queued fg.
* ``ml1``: 1.

The spending limit is AuCaM's default rule (``SchedulingPolicy.size``).

The baseline it is compared against is ``FIFOSchedulingPolicy`` with each type's
fixed ``resources`` from the campaign config.
"""

from __future__ import annotations

import logging

from funnel import DEPTH

from aucam import (
    Allocation,
    FIFOSchedulingPolicy,
    LaunchRequest,
    SchedulingContext,
    SchedulingPolicy,
    SizingContext,
)

logger = logging.getLogger(__name__)


def _rank(req: LaunchRequest) -> tuple:
    score = (req.context or {}).get("score")
    return (
        -DEPTH.get(req.workflow_type, -1),
        score if isinstance(score, (int, float)) else float("inf"),
        req.enqueued_at,
    )


class ImpeccablePolicy(SchedulingPolicy):
    def __init__(self, capacity_cpus: float) -> None:
        self.capacity = float(capacity_cpus)
        self._queued_fg = 0
        # For the analysis: the last sizing of each request.  size() runs again
        # each time a request that did not fit is retried, so this is keyed --
        # on what identifies the request, not id(), which CPython reuses once a
        # dropped request is collected and which would merge two rows into one.
        self._sized: dict[tuple, dict] = {}

    @property
    def decisions(self) -> list[dict]:
        return list(self._sized.values())

    def select(self, candidates: list[LaunchRequest], ctx: SchedulingContext) -> list:
        self._queued_fg = sum(1 for r in candidates if r.workflow_type == "fg")
        return super().select(sorted(candidates, key=_rank), ctx)

    def size(self, request: LaunchRequest, ctx: SizingContext) -> Allocation | None:
        base = super().size(request, ctx)
        if base is None:
            return None
        # The most CPUs a stage gets (--stage-cpus).  AuCaM tracks the budget and
        # does not report what is free: the engine's backend places the tasks
        # and decides what its nodes hold.
        free = self.capacity
        stage = request.workflow_type
        n = len((request.context or {}).get("compounds") or [])
        others_fg = max(0, self._queued_fg - (1 if stage == "fg" else 0))
        if stage == "fg":
            cpus = 1.0  # one set at a time: the controller may cancel after it
            self._queued_fg = others_fg
        elif stage in ("cg", "dock"):
            cpus = float(max(1, min(n, int(free - others_fg))))
        else:
            cpus = 1.0
        cpus = max(1.0, min(cpus, free)) if free >= 1 else 1.0
        key = (
            request.workflow_type,
            request.enqueued_at,
            tuple((request.context or {}).get("compounds") or ()),
        )
        self._sized[key] = {
            "stage": stage,
            "cpus": cpus,
            "free": free,
            "queued_fg": self._queued_fg,
            "score": (request.context or {}).get("score"),
        }
        return Allocation(spending_limit=base.spending_limit, resources={"cpus": cpus})


def make_policy(name: str, capacity_cpus: float) -> SchedulingPolicy:
    if name == "impeccable":
        return ImpeccablePolicy(capacity_cpus)
    if name == "fifo":
        return FIFOSchedulingPolicy()
    raise ValueError(f"unknown scheduler {name!r}")
