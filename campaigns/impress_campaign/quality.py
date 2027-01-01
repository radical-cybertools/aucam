"""Experiment 2: N good designs, for the fewest gpu_hours.

A design is *good* once its quality reaches a bar. IMPRESS keeps improving a run
for as long as it is allowed to, so the controller decides, every policy cycle,
whether each run is worth its next cycle. The scheduler learns which type
delivers good designs cheapest (AuCaM's cost-aware bandit).

    satisfying_designs() — the campaign's product: designs that cleared every bar
    front_margin()       — a composite progress signal, NOT a test that a design exists
    QualityController    — keeps a run while it pays, stops it when it does not
    good_design_reward   — the bandit's reward: the fraction of the asked-for front met
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import yaml
from controller import MultiArmController

from aucam import CampaignController, CampaignDecision, PolicyResult, WorkflowResult

logger = logging.getLogger(__name__)

DIM = "gpu_hours"

#: A `goal_n` at or above this is the "no campaign goal" sentinel
#: (`run_campaign.NO_GOAL`), not a target. Rules that divide by "designs still
#: needed" are meaningless against it and switch themselves off -- see
#: `_budget_share`.
NO_GOAL_FLOOR = 10**8


def objective_bars(spec_path: str | Path) -> dict[str, float]:
    """Each bounded objective's `min`, read from an IMPRESS spec."""
    spec = yaml.safe_load(Path(spec_path).read_text())
    return {o["name"]: float(o["min"]) for o in spec.get("objectives", []) if "min" in o}


def satisfying_designs(metrics: dict | None) -> int:
    """Designs on this run's Pareto front that satisfy EVERY bounded objective.

    The campaign's product, and the number the figures count. IMPRESS computes it
    itself (`CampaignDigest.front_satisfying`, what its own `target_front` counts
    toward) and it rides along in `metrics`, so nothing here re-derives it.

    This replaces counting one design per run that cleared a bar. A run is allowed
    to deliver several -- `target_front` is 3 -- and an arm that ends its runs
    early delivers fewer per run, which is precisely the trade-off the experiment
    exists to measure. Counting runs hid it.
    """
    return int((metrics or {}).get("front_satisfying") or 0)


def front_margin(best: dict | None, bars: dict[str, float]) -> float | None:
    """How far the front's per-objective bests sit above their bars: 0 at them, 1 perfect.

    NOT a design's quality, and never a test that a good design exists.

    `best` is IMPRESS's per-objective extremum taken INDEPENDENTLY across the whole
    front (`Campaign._digest`), so one front member can supply the best
    complex_plddt and a different one the best ligand_iptm. The margin below
    therefore describes a composite that need not correspond to any single design:
    it can sit above every bar while `front_satisfying` is 0.

    It is kept because it is a smooth, per-cycle signal of whether a run is still
    improving, which a 0-3 count is too coarse to give. Use it for patience; use
    `satisfying_designs` for success.
    """
    if not best or any(k not in best for k in bars):
        return None
    return min((best[k] - bar) / (1.0 - bar) for k, bar in bars.items())


def good_design_reward():
    """The bandit's reward for a finished run: the fraction of the asked-for front it met.

    IMPRESS's own `progress` (`front_satisfying / target_front`), recomputed here
    from the metrics rather than read off `final_score` so that the reward cannot
    drift from what the figures count. In [0, 1], which is what UCB1 expects, and
    it separates a run that delivered three designs from one that delivered one --
    a distinction "did it clear a bar" threw away.
    """

    def reward(result: WorkflowResult) -> float:
        metrics = result.final_metrics or {}
        n = satisfying_designs(metrics)
        target = int(metrics.get("target_front") or 0)
        return min(1.0, n / target) if target > 0 else (1.0 if n else 0.0)

    return reward


class QualityController(MultiArmController):
    """Decides, each policy cycle, whether every running design run is worth continuing.

    With `finish_on_deliver` (off by default), a run that has produced a
    satisfying design is ended with FINISH: it has delivered, and the rule
    judges that more cycles buy less than a fresh run would. What that forgoes
    is why it is off: IMPRESS would keep going to `target_front` (3), so
    finishing at the first design trades designs-per-run for runs-per-budget,
    and measured over 15 repeats it loses about 2 designs per campaign. Which way that trade falls is
    the experiment's question, and it is only visible now that the figures count
    designs rather than runs. A run is ended with CANCEL, its designs kept, when:

      * it has no design after `no_design` gpu_hours — nothing to refine;
      * it has not improved for `patience` gpu_hours — it has plateaued;
      * what it still needs to reach the bar (judged by its type's good designs
        so far) is more than its share of the budget left (budget left ÷ good
        designs still needed).

    With `stops=False` it never stops a run: each one runs until IMPRESS ends it,
    which is the baseline the figures compare against.
    """

    def __init__(
        self,
        workflow_types: list[str],
        *,
        bars: dict[str, float],
        quality_bar: float,
        goal_n: int,
        no_design: float,
        patience: float,
        stops: bool = True,
        finish_on_deliver: bool = False,
        adapt: float = 0.0,
        telemetry_path: str | None = None,
        in_flight_per_type: int = 2,
        budget_warn_fraction: float = 0.80,
    ) -> None:
        super().__init__(
            workflow_types=workflow_types,
            goal_n=goal_n,
            budget_warn_fraction=budget_warn_fraction,
            telemetry_path=telemetry_path,
            in_flight_per_type=in_flight_per_type,
        )
        self._bars = bars
        self._bar = quality_bar
        self._no_design = no_design
        self._patience = patience
        self._stops = stops
        #: Whether a run that has delivered is ended early (FINISH). Off by
        #: default: it costs about 2 designs per campaign. See the README.
        #:
        #: Separates the controller's two halves. The advertised capability is
        #: adaptive CANCELLATION -- stop what will not pay. Ending a run that IS
        #: paying is a different policy, and a costly one: `target_front` is 3,
        #: so finishing at the first design forgoes the rest. With this False the
        #: controller only cancels, which is what the README argues for.
        self._finish_on_deliver = finish_on_deliver
        #: Cancel a run once it has spent this multiple of what a design costs
        #: the campaign's cheapest-performing type. 0 disables it.
        self._adapt = float(adapt)
        self._runs: dict[str, dict] = {}  # wf_id -> best margin, spend at it, last spend, designs
        self._stopped: set[str] = set()  # runs already ended, so not decided twice
        #: One entry per DESIGN delivered, holding what that design cost (a run's
        #: spend split across the designs it returned). `len()` is therefore the
        #: count of designs and `mean()` the cost of one, which is what
        #: `_reference_cost` needs; counting runs made a run that returned three
        #: designs look exactly as productive as one that returned a single design.
        self._good: dict[str, list[float]] = {t: [] for t in workflow_types}
        self._quality: dict[str, list[float]] = {t: [] for t in workflow_types}
        #: FINISH/CANCEL verdicts actually issued. Zero, with `stops` on, means
        #: the controller never saw a workflow in flight -- the policy_interval
        #: misconfiguration -- and the arm measured nothing. Reported, not guessed.
        self._decisions = 0

    # ── Goal ──────────────────────────────────────────────────────────────────

    def results(self) -> int:
        """Designs delivered so far, across every type (not runs that delivered)."""
        return sum(len(v) for v in self._good.values())

    def progress(self, result: WorkflowResult) -> float:
        """The designs this run added to results()."""
        return float(satisfying_designs(result.final_metrics or {}))

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def state(self) -> dict:
        """Also the designs delivered, with what each cost, and their quality.

        Not `_runs`: a restart runs an interrupted workflow again, under a new id.
        """
        return {
            **super().state(),
            "good": {t: list(v) for t, v in self._good.items()},
            "quality": {t: list(v) for t, v in self._quality.items()},
            "decisions": self._decisions,
        }

    def restore(self, state) -> None:
        super().restore(state)
        if isinstance(state, dict):
            self._good = self._per_type_lists(state.get("good"))
            self._quality = self._per_type_lists(state.get("quality"))
            self._decisions = int(state.get("decisions") or 0)

    # ── The decision ──────────────────────────────────────────────────────────

    def decide(self, obs: dict) -> PolicyResult:
        res = PolicyResult()
        reports = obs.get("live_reports") or {}
        spend = obs.get("wf_spend") or {}
        share = self._budget_share(obs.get("budget") or {})

        for wf_id, wf_type in (obs.get("wf_types") or {}).items():
            if wf_type not in self._types or wf_id in self._stopped:
                continue
            report = reports.get(wf_id)
            metrics = (report.metrics or {}) if report else {}
            q = front_margin(metrics.get("best"), self._bars)
            n_designs = satisfying_designs(metrics)
            spent = float((spend.get(wf_id) or {}).get(DIM, 0.0))
            run = self._track(wf_id, wf_type, q, spent, n_designs)
            why = self._stop_reason(wf_type, run, spent, share) if self._stops else None
            if why:
                self._stopped.add(wf_id)
                self._decisions += 1
                # FINISH means "delivered", CANCEL means "stopped without
                # delivering", and that must be the same test the figures
                # count by: a real design, not the composite margin.
                done = run["n"] >= 1
                res.decisions[wf_id] = CampaignDecision.FINISH if done else CampaignDecision.CANCEL
                res.reasons[wf_id] = why

        self._top_up(res, obs)
        res.terminate = self.is_goal_reached()
        return res

    def _track(
        self, wf_id: str, wf_type: str, q: float | None, spent: float, n_designs: int = 0
    ) -> dict:
        """Update one run's best margin and design count, and record a trajectory point."""
        run = self._runs.setdefault(wf_id, {"best": None, "at": 0.0, "last": None, "n": 0})
        run["n"] = max(run["n"], n_designs)  # the front only grows within a run
        if q is not None and (run["best"] is None or q > run["best"]):
            run["best"], run["at"] = q, spent
        if spent != run["last"]:
            run["last"] = spent
            self.record(
                {
                    "event": "progress",
                    "wf_id": wf_id,
                    "wf_type": wf_type,
                    DIM: spent,
                    "margin": q,
                    "designs": run["n"],
                }
            )
        return run

    def _relative(self, fraction: float, fallback: float) -> float:
        """A threshold as a fraction of what a design actually costs.

        The absolute figures these replace were set when a run cost 0.06
        gpu-hours; the rebuild made runs 2.5x cheaper and nobody re-derived
        them, so `no_design` at 0.018 was cancelling a doomed run with a
        QUARTER of its cost left -- too late to free anything worth having.
        A fraction of the measured reference cannot go stale that way, and it
        is the same argument this controller makes against IMPRESS's fixed
        `stagnation_limit`: a number set before the campaign ran cannot know
        what a run costs.
        """
        reference = self._reference_cost()
        return fraction * reference if reference else fallback

    def _stop_reason(self, wf_type: str, run: dict, spent: float, share: float) -> str | None:
        best = run["best"]
        if run["n"] >= 1 and self._finish_on_deliver:
            # A REAL design, counted by IMPRESS itself. The old test here was
            # `front_margin >= bar`, a composite of per-objective bests taken
            # across different front members: it could fire while no single
            # design satisfied every objective, finishing runs that had
            # delivered nothing and booking each as a good design.
            return f"delivered {run['n']} design(s)"
        if best is None:
            limit = self._relative(0.5, self._no_design)
            if spent >= limit:
                return f"no design after {spent:.3f} {DIM} (limit {limit:.3f})"
            return None
        patience = self._relative(0.5, self._patience)
        if spent - run["at"] >= patience:
            return f"no improvement for {spent - run['at']:.3f} {DIM} (quality {best:.2f})"
        typical = self._good[wf_type]
        if typical:
            still_needed = sum(typical) / len(typical) - spent
            if still_needed > share:
                return (
                    f"needs ~{still_needed:.3f} more {DIM} to reach the bar, "
                    f"over the {share:.3f} left per design"
                )
        # The campaign's own deadline, set from what it has watched rather than
        # before it ran.  IMPRESS's `stagnation_limit` is a constant in a spec
        # file: the same number whether a type lands in four cycles or never,
        # and it only catches a run making NO progress.  A run creeping toward
        # the bar far slower than a good one does is invisible to it, because
        # no single run sees another type.  The campaign does.
        if self._adapt:
            reference = self._reference_cost()
            if reference and spent > self._adapt * reference:
                return (
                    f"{spent / reference:.1f}x the {reference:.3f} {DIM} a design "
                    f"costs the campaign's best type"
                )
        return None

    def _reference_cost(self) -> float | None:
        """What a design costs the type that delivers them most cheaply.

        Mean cost-to-bar of the cheapest type that has actually produced one, so
        the yardstick is an achieved result rather than an assumption. None
        until some type has delivered, which is what stops the rule firing
        before the campaign knows anything.
        """
        means = [sum(c) / len(c) for c in self._good.values() if c]
        return min(means) if means else None

    def _budget_share(self, budget: dict) -> float:
        """Budget left ÷ designs still needed (infinite without a limit or a goal).

        Without a real goal there is no "still needed": every ladder arm runs at
        the `NO_GOAL` sentinel, where `goal_n - results()` is ~1e9 and the share
        collapses to ~2e-9. The rule that compares against it then reads "needs
        more than nothing", which fires on any run yet to pay for itself. It is
        switched off instead, so the arms are not silently running a different
        cancellation policy from the one they document.
        """
        limit = (budget.get("limits") or {}).get(DIM)
        if not limit or self._goal_n >= NO_GOAL_FLOOR:
            return math.inf
        left = limit - (budget.get("spent") or {}).get(DIM, 0.0)
        return max(0.0, left) / max(1, self._goal_n - self.results())

    # ── Per-completion hook ───────────────────────────────────────────────────

    def on_complete(self, result: WorkflowResult) -> None:
        CampaignController.on_complete(self, result)
        wf_type, wf_id = result.workflow_type, result.workflow_id
        if wf_type not in self._types:
            return
        after_goal = self.is_goal_reached()
        metrics = result.final_metrics or {}
        q = front_margin(metrics.get("best"), self._bars)
        n_designs = satisfying_designs(metrics)
        spent = float((result.spent or {}).get(DIM, 0.0))
        good = n_designs > 0 and not after_goal
        if good:
            # One entry per design, each charged its share of the run's spend.
            self._good[wf_type].extend([spent / n_designs] * n_designs)
        if q is not None:
            self._quality[wf_type].append(q)

        self._stopped.discard(wf_id)
        if result.finished:
            how = "finished: " + (result.reason or "")
        elif result.returncode == 0:
            how = "ran to the end"
        elif result.reason:
            how = "cancelled: " + result.reason
        elif after_goal:
            how = "cancelled: campaign done"
        else:
            how = f"failed (rc={result.returncode})"
        self._runs.pop(wf_id, None)

        logger.info(
            "[CTRL] %s %s  margin=%s  designs=%d  spent=%.3f  designs so far=%d/%d",
            wf_id,
            how,
            "—" if q is None else f"{q:.2f}",
            n_designs,
            spent,
            self.results(),
            self._goal_n,
        )
        self._write_event(
            {
                "event": "complete",
                "t": self._elapsed(),
                "wf_id": wf_id,
                "wf_type": wf_type,
                "margin": q,
                "designs": n_designs,
                "good": good,
                # The bandit's reward, for figure 2: IMPRESS's own progress.
                "progress": min(1.0, n_designs / t)
                if (t := int(metrics.get("target_front") or 0))
                else (1.0 if n_designs else 0.0),
                "rc": result.returncode,
                "how": how,
                "spent": result.spent or {},
                "after_goal": after_goal,
            }
        )

    def get_summary(self) -> dict:
        summary = {
            t: {
                "n": len(self._good[t]),  # DESIGNS delivered by this type, not runs
                "best_progress": max(self._quality[t]) if self._quality[t] else None,
                "avg_progress": (
                    sum(self._quality[t]) / len(self._quality[t]) if self._quality[t] else None
                ),
            }
            for t in self._types
        }
        if self._stops and self._decisions == 0:
            logger.warning(
                "[CTRL] this arm issued ZERO FINISH/CANCEL decisions: the controller "
                "never observed a workflow in flight, so its capability was switched "
                "off in all but name. Check that policy_interval_s is well below a "
                "workflow's duration before reporting this run."
            )
        summary["decisions"] = self._decisions
        if self._tel_fh:
            self._tel_fh.close()
            self._tel_fh = None
            logger.info("[CTRL] telemetry written to %s", self._tel_path)
        return summary
