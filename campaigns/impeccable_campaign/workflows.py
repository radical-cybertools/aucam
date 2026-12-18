"""The four IMPECCABLE stage workflow types, as AuCaM blocks.

``make_stage_block(stage, funnel, ...)`` returns the block AuCaM launches for
workflow type ``stage`` (``ml1``, ``dock``, ``cg`` or ``fg``).  What it works on
comes from the launch context the controller wrote:

    ml1                 {"target": t, "batch": b}
    dock, cg, fg        {"target": t, "compounds": [...], "score": <what it was picked by>}

and how much it may use from what AuCaM adds: ``context["resources"]["cpus"]``
-- set by the scheduler's ``size()`` -- is how many of its tasks run at once.

**Reporting.**  The block emits after every task that comes back: the stage's
per-compound report, ``cpus_in_use`` (its running tasks; AuCaM checks it
against what it was given), and for an ``fg`` workflow the running S3-FG
mean, SE and set count, which the controller's cancel rule reads.  ``score`` is
higher-is-better: the negated best estimate.  Between tasks it polls for PAUSE
and CANCEL; on CANCEL it stops submitting, its running tasks are cancelled, and
what came back is still folded into the funnel.

**Tasks.**  A stage is a workflow; each tool call inside it is one
``flow.function_task`` on AuCaM's engine, running the mini-app's
``impeccable.workers.run_tool`` unchanged, in a thread so a kernel burn or a
sleep never blocks the event loop.
"""

from __future__ import annotations

import asyncio
import logging

from funnel import Funnel, run_job, run_screen

from aucam import CampaignDecision, WorkflowReporter

logger = logging.getLogger(__name__)

_DURATION = {"ml1": "ml1", "dock": "s1", "esmacs_cg": "cg", "ddmd_round": "s2", "esmacs_fg": "fg"}


class _CancelledError(Exception):
    pass


def _with_sleep(inp: dict, cfg, time_scale: float) -> dict:
    """With no kernel: sleep the stage's duration x ``time_scale`` instead.
    ``work`` is outside the input hash: the evidence does not change."""
    if time_scale <= 0 or cfg.kernel != "none":
        return inp
    from impeccable import chem  # noqa: PLC0415

    seconds = chem.duration(_DURATION[inp["tool"]], cfg, **inp["args"])
    return {**inp, "work": {**inp["work"], "delay_s": seconds * time_scale}}


def make_stage_block(stage: str, funnel: Funnel, *, time_scale: float = 0.0):
    cfg = funnel.cfg

    async def block(reporter: WorkflowReporter, context: dict, flow=None) -> None:
        from impeccable.workers import run_tool  # noqa: PLC0415

        context = context or {}
        cpus = int(float((context.get("resources") or {}).get("cpus", 1)))

        if flow is not None:

            @flow.function_task
            async def stage_task(inp):
                return await asyncio.to_thread(run_tool, inp)

        else:

            async def stage_task(inp):
                return await asyncio.to_thread(run_tool, inp)

        async def run_task(inp: dict) -> dict:
            return await stage_task(_with_sleep(inp, cfg, time_scale))

        async def progress(snap: dict) -> None:
            ests = [e["estimate"] for e in (snap.get("report") or {}).values()]
            if "fg_mean" in snap:
                ests = [snap["fg_mean"]]
            await reporter.emit(
                score=-min(ests) if ests else None,
                metrics={
                    **snap,
                    "units_used": funnel.units_used,
                    "targets_with_lead": funnel.targets_with_lead,
                },
            )
            signal = await reporter.poll()
            if signal is CampaignDecision.PAUSE:
                signal = await reporter.wait_for_resume()
            if signal in (CampaignDecision.CANCEL, CampaignDecision.FINISH):
                raise _CancelledError

        try:
            target = int(context.get("target", 0))
            if stage == "ml1":
                result = await run_screen(funnel, target, int(context["batch"]), run_task, progress)
            else:
                result = await run_job(
                    funnel, target, stage, list(context["compounds"]), cpus, run_task, progress
                )
        except _CancelledError:
            logger.info("[%s:%s] cancelled", stage, reporter.wf_id)
            return
        await reporter.emit(
            score=None,
            metrics={
                **result,
                "cpus_in_use": 0,
                "done": True,
                "units_used": funnel.units_used,
                "targets_with_lead": funnel.targets_with_lead,
            },
        )

    block.__name__ = f"impeccable_{stage}"
    return block
