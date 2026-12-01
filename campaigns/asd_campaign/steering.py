"""SteeringController — the outer loop's seam, which awaits and decides nothing new.

`AsdController` is a four-phase machine driven by `decide(obs)`, a synchronous call.
Everything the outer loop still owes the project needs to *await* something first: a
promotion gate that asks a model (EIII.2), an FK resampling step that scores lineages
against the promoted surrogate (EIII.3), an acquisition dispatcher that replaces the
scripted one (EIII.4).  AuCaM already has the hook for that — `decide_async`
(`src/aucam/controller.py:274`, dispatched at `src/aucam/campaign.py:2545`) — so this is a
subclass over a working machine rather than a new controller.

**This episode's whole content is that the seam decides nothing.**  `decide_async` awaits
`advise()`, records what it said, and then returns `self.decide(obs)` — the inherited phase
machine, unchanged.  `advise()` returns None.  A test asserts the equality rather than an
absence: for the same observation and the same state, this controller's decisions equal
`AsdController`'s.

**Why the await is bounded here and not by `decide_timeout_s`.**  AuCaM's backstop works,
but read what it falls back TO: `_decide` calls `CampaignController.decide(ctrl, obs)` —
the *base* rules — and `AsdController` ships no `LaunchRule` on purpose, because every
launch here is a decision with a reason.  So the fallback launches nothing, and on a
timeout the task is parked in `self._slow_decide` and **every later cycle falls back too,
until it returns** (`campaign.py:2536-2541`).  A reasoner that hangs would therefore stall
the phase machine for the rest of the allocation while the designs already in flight go on
spending.  A bound inside `decide_async` instead returns a degraded answer within the
cycle: the reasoner is abandoned, the phase machine still runs.  `decide_timeout_s` stays
the backstop it is.

**What `observe()` adds, and where each quantity really comes from.**  Four, named once
here because a key in `obs` is a declarable `Goal.metric` — but only if it is a top-level
scalar, since `_check_goals` does `obs.get(goal.metric)` and compares with `<=`/`>=`
(`campaign.py:2983`).  So each is flat, with its detail dict beside it:

    front_size, front_satisfying   the digest's VIEW of the Pareto front, summed over live
                                   design workflows.  Not the front: `CampaignObservation
                                   .digest()` drops `pareto_front` deliberately, so the
                                   nodes never cross the process boundary.
    model_version, rounds_completed, unconsumed_records, labelled_designs
                                   the trainer's state, from this controller's own
                                   bookkeeping and the train block's reported metrics.
                                   NOT from `rome.Manager`: `_rome_round` builds one inside
                                   the train task and stops it in a `finally`, so no
                                   resident manager exists to ask.
    lineage_ess                    `asteer.fk` over the label scores, one lineage per
                                   labelled design.
    label_budget_remaining         what a NEW label could reserve: `limit - projected`,
                                   which nets out the queue as well as what is in flight.

`asteer.fk` is imported function-locally, as `acquisition.py` imports `asteer.grouping`:
nothing here may pull a GPU-wanting package at module scope.  A checkout without `asteer`
makes `observe()` raise `ImportError`, and AuCaM's `_observe` then uses the base `observe()`
for that cycle, warns, and counts it against `max_consecutive_errors` — the four keys
vanish and the campaign survives, which is the right way round.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

from src.aucam import PolicyResult

from controller import DESIGN, TRAIN, AsdController

log = logging.getLogger(__name__)


class SteeringController(AsdController):
    """`AsdController` with an awaiting seam and an outer-loop observation."""

    def __init__(self, policy: Any = None) -> None:
        super().__init__(policy)
        #: What the last `advise()` said, or why it said nothing.  Diagnostic: recorded,
        #: surfaced in `get_summary()`, and read by no decision in this episode.
        self.reasoning: dict[str, Any] = {"status": "never_called"}
        #: Cycles in which the campaign dispatched `decide_async`.  The seam being
        #: *reached* is a claim about AuCaM's dispatch, so it is counted rather than
        #: assumed.
        self.async_cycles = 0

    # ── The seam ──────────────────────────────────────────────────────────────

    async def advise(self, obs: dict) -> dict | None:
        """Ask something that has to be awaited.  Returns None, by design, here.

        EIII.2 (the promotion gate), EIII.3 (FK over lineages) and EIII.4 (acquisition
        dispatch) are the bodies that go here, one episode each.  CON-2's in-allocation
        vLLM backend is the eventual caller and AuCaM's `[llm]` extra is still imported
        nowhere: a seam that arrives with a reasoner attached cannot be reviewed as
        either half.
        """
        return None

    async def decide_async(self, obs: dict) -> PolicyResult:
        """Await the reasoner under our own bound, then decide exactly as before.

        The result of `advise()` is recorded and **not read**.  That is the episode: the
        delegation below is `AsdController.decide`, called with the same observation it
        would have been called with, so every decision this campaign takes is still the
        phase machine's.
        """
        self.async_cycles += 1
        timeout = getattr(self.p, "reason_timeout_s", None)
        try:
            if timeout is None:
                advice = await self.advise(obs)
            else:
                advice = await asyncio.wait_for(self.advise(obs), timeout=float(timeout))
            self.reasoning = {"status": "ok", "advice": advice}
        except TimeoutError:
            # Abandoned inside this cycle, which is the point: outside it, AuCaM would
            # park the call and fall back to rules that launch nothing until it returns.
            self.reasoning = {"status": "timeout", "timeout_s": timeout}
            log.warning(
                "[ASD] advise() exceeded %.3gs — abandoned; the phase machine decides this "
                "cycle",
                float(timeout),
            )
        except Exception as exc:
            self.reasoning = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            log.warning(
                "[ASD] advise() raised %s: %s — the phase machine decides this cycle",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
        return self.decide(obs)

    # ── The observation ───────────────────────────────────────────────────────

    def observe(self, **kwargs: Any) -> dict:
        """The base observation plus the four outer-loop quantities.

        Each flat key is a number or None.  None rather than a default: `_check_goals`
        treats a missing or None value as unsatisfied, so a goal declared on a quantity
        this campaign cannot measure never fires — and a zero would have claimed a
        measurement instead.
        """
        obs = super().observe(**kwargs)
        front, front_size, front_satisfying = self._front_view(obs)
        lineage = self._lineage_ess()
        obs.update(
            # The front, as the digest lets us see it (not `pareto_front`).
            front=front,
            front_size=front_size,
            front_satisfying=front_satisfying,
            # The trainer.
            surrogate=self._surrogate_view(),
            model_version=(self.current_model or {}).get("version"),
            rounds_completed=self.completed.get(TRAIN, 0),
            unconsumed_records=self.unconsumed,
            labelled_designs=len(self.scores),
            # The lineages.
            lineage=lineage,
            lineage_ess=lineage["ess"],
            # The budget a new label could reserve.
            label_budget_remaining=self._uncommitted(obs.get("budget") or {}),
        )
        return obs

    def _front_view(self, obs: dict) -> tuple[dict[str, dict], int, int]:
        """Each live DESIGN workflow's view of its own front, and the two sums.

        Design workflows only.  A label run is an IMPRESS campaign too and reports its own
        front, which is a front over LABEL chains — summing the two would add populations
        that are not the same population.
        """
        wf_types: dict[str, str] = obs.get("wf_types") or {}
        per_wf: dict[str, dict] = {}
        for wf_id, report in (obs.get("live_reports") or {}).items():
            if wf_types.get(wf_id) != DESIGN:
                continue
            metrics = dict(getattr(report, "metrics", None) or {})
            if "front_size" not in metrics:
                continue  # a design that has not absorbed a cycle yet
            per_wf[wf_id] = {
                "front_size": int(metrics.get("front_size") or 0),
                "front_satisfying": int(metrics.get("front_satisfying") or 0),
                "target_front": metrics.get("target_front"),
                "best": dict(metrics.get("best") or {}),
                "front_node_ids": list(metrics.get("front_node_ids") or []),
            }
        return (
            per_wf,
            sum(v["front_size"] for v in per_wf.values()),
            sum(v["front_satisfying"] for v in per_wf.values()),
        )

    def _surrogate_view(self) -> dict[str, Any]:
        """The one model this campaign trains, as the controller knows it."""
        return {
            "phase": self.phase,
            "promoted": self.current_model,
            "candidate": self.candidate,
            "baseline_score": self.baseline,
            "rounds_launched": self.train_launches,
            "rounds_completed": self.completed.get(TRAIN, 0),
            "rejected_candidates": self.rejected,
            "unconsumed_records": self.unconsumed,
            "trial_scores": list(self.trial_scores),
        }

    def _lineage_ess(self) -> dict[str, Any]:
        """ESS over the labelled lineages, with the score's direction applied.

        One lineage per labelled design, weighted by the FK potential the resampler would
        use: `G = exp(lambda * r)`.  **`r` is not the score.**  `weights()` up-weights
        large `r`, the campaign's score is `induced_fit_risk` and `score_direction` is
        `minimize`, so the reward is `-score`; feeding the score itself would weight the
        WORST lineages heaviest and then report a healthy ESS for a population
        concentrated on exactly the designs the campaign exists to avoid.  Backlog 112 was
        this same sign, one comparison away.

        `collapsed` is None, not False, while the population is smaller than the declared
        threshold: `ess.report` refuses a threshold above `n_particles`, and clamping it
        would silently rewrite a declared number.  A verdict nobody can take yet is not a
        negative verdict.
        """
        from asteer.fk import effective_sample_size, report, weights  # noqa: PLC0415

        out: dict[str, Any] = {
            "n_particles": len(self.scores),
            "threshold": float(getattr(self.p, "ess_threshold", 2.0)),
            "lam": float(getattr(self.p, "fk_lambda", 0.1)),
            "ess": None,
            "fraction": None,
            "collapsed": None,
        }
        if not self.scores:
            return out
        lower_is_better = getattr(self.p, "score_direction", "maximize") == "minimize"
        rewards = [-s for s in self.scores] if lower_is_better else list(self.scores)
        w = weights(rewards, out["lam"])
        out["weights"] = w
        if out["threshold"] <= len(w):
            rep = report(w, out["threshold"])
            out.update(ess=rep.ess, fraction=rep.fraction, collapsed=rep.collapsed)
        else:
            out["ess"] = effective_sample_size(w)
            out["fraction"] = out["ess"] / len(w)
        return out

    def _uncommitted(self, budget: dict) -> float:
        """What a NEW label could reserve in the dimension labels spend.

        `burn[dim]["remaining"]` is `limit - spent - in_flight`, which does not net out the
        launch requests already in the queue; each of those reserves against the same limit
        as soon as a slot frees.  `projected` is `spent + in_flight + queued`, so
        `limit - projected` is the number a decision about launching another label should
        read.  `math.inf` when the campaign limits no such dimension — true, and compared
        correctly by `Goal.satisfied` either way.
        """
        dim = getattr(self.p, "budget_dimension", "gpu_hours")
        entry = (budget.get("burn") or {}).get(dim)
        if not entry:
            return math.inf
        limit = float((budget.get("limits") or {}).get(dim, 0.0))
        projected = entry.get("projected")
        if projected is None:  # no `_budget_view` enrichment (a hand-built observation)
            return float(entry.get("remaining", 0.0))
        return max(0.0, limit - float(projected))

    # ── Reporting ─────────────────────────────────────────────────────────────

    def get_summary(self) -> dict:
        summary = super().get_summary()
        summary.update(
            async_cycles=self.async_cycles,
            reasoning=dict(self.reasoning),
        )
        return summary


__all__ = ["SteeringController"]
