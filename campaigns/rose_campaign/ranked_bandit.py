"""A scheduling policy for this campaign: AuCaM's UCB bandit, which also sizes.

AuCaM's ``BanditSchedulingPolicy`` decides *which* queued request launches
next.  With many learners per target that is not enough: every learner on a
target should keep running — the bandit's estimate of a learner can be
wrong, and a learner that is starved can never show it was — but not on
equal cpus.  ``RankedBanditPolicy`` keeps the bandit's choice of order and
adds the size, in ``size()``, when a slice is about to launch:

* the controller launches a target's learners together, in rounds, and
  says which learners share the target's cpus and how many it has
  (``context["rank_among"]``, ``context["share"]``);
* the policy ranks those learners by their UCB — the mean reward of their
  slices plus an exploration bonus, counted among that target's slices — and
  gives each ``weights[rank]`` of the share (normalised over the learners in
  the round), so the best gets most and the others keep a little.  The
  ranks do not change within a round (rewards arrive between rounds), so
  the parts add up to the share;
* until every learner in the round has a reward, all get equal parts;
* the slice's spending limit is scaled with its cpus.

The reward (``controller.slice_reward``) is the progress a slice made
towards its target's bar per simulation, so a learner's cpus do not bias its
own score.  A request without ``rank_among`` is sized as AuCaM's default
does.
"""

from __future__ import annotations

import math
from typing import Any

from aucam import BanditSchedulingPolicy

__all__ = ["RankedBanditPolicy"]


class RankedBanditPolicy(BanditSchedulingPolicy):
    """UCB bandit over the learners: launches by UCB, sizes by rank."""

    def __init__(
        self,
        *,
        weights: tuple[float, ...] | list[float] = (0.6, 0.25, 0.1, 0.05),
        min_cpus: float = 0.1,
        **bandit: Any,
    ) -> None:
        super().__init__(**bandit)
        if not weights or any(w <= 0 for w in weights):
            raise ValueError(f"rank weights must be positive: {weights}")
        self.weights = [float(w) for w in weights]
        self.min_cpus = min_cpus

    def rank_ucb(self, arm: str, group: list[str]) -> float:
        """UCB of `arm` among the learners in `group` (its target's): the
        exploration bonus counts that target's slices, not the campaign's."""
        stats = self._arms.get(arm)
        pulls = sum(int(self._arms.get(g, {}).get("n", 0)) for g in group)
        if not stats or not stats["n"] or not pulls:
            return math.inf
        return float(stats["mean"]) + self._exploration * math.sqrt(
            math.log(max(pulls, 1)) / int(stats["n"])
        )

    def _weights(self, ranked: list[str]) -> dict[str, float]:
        w = self.weights[: len(ranked)]
        w += [self.weights[-1]] * (len(ranked) - len(w))
        return dict(zip(ranked, w, strict=True))

    def fraction(self, arm: str, group: list[str]) -> float:
        """The part of its target's share `arm` gets: its rank's weight."""
        ranked = sorted(group, key=lambda g: (-self.rank_ucb(g, group), group.index(g)))
        w = self._weights(ranked)
        return w[arm] / sum(w.values())

    def parts(self, group: list[str], share: float) -> dict[str, float]:
        """Cpus for each learner in `group`, adding up to at most `share`:
        its rank's part, at least ``min_cpus``, rounded down to 0.01 cpu;
        what the minimum adds comes off the best-ranked learner's part."""
        ranked = sorted(group, key=lambda g: (-self.rank_ucb(g, group), group.index(g)))
        w = self._weights(ranked)
        total = sum(w.values())
        cpus = {g: max(self.min_cpus, share * w[g] / total) for g in ranked}
        cpus[ranked[0]] -= sum(cpus.values()) - share
        return {g: math.floor(max(self.min_cpus, c) * 100) / 100 for g, c in cpus.items()}

    def size(self, request, ctx):
        alloc = super().size(request, ctx)
        c = request.context or {}
        group, share = c.get("rank_among"), c.get("share")
        arm = request.workflow_type
        if alloc is None or not group or not share or arm not in group:
            return alloc
        group = list(group)
        if any(not self._arms.get(g, {}).get("n") for g in group):
            return alloc  # not every learner has a reward yet: equal parts
        cpus = self.parts(group, float(share))[arm]
        before = float(alloc.resources.get("cpus") or 0.0)
        alloc.resources["cpus"] = cpus
        if before > 0:
            alloc.spending_limit = {k: v * cpus / before for k, v in alloc.spending_limit.items()}
        for key, value in alloc.spending_limit.items():
            if key in ctx.remaining and value > ctx.remaining[key] + 1e-12:
                return None
        return alloc

    def state(self) -> dict:
        return {**super().state(), "weights": self.weights}
