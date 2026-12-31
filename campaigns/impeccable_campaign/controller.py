"""The campaign controller: what to launch, what to cancel, and when the
campaign has a lead for every target.

The experiment's two sides.

``split`` -- **IMPECCABLE without a campaign manager.**  The mini-app's own
shape: every target gets its own coordinator, and the coordinators run side by
side (the mini-app's ``admit``).  With the mini-app's units, each has
``cfg.budget`` of its own and cannot lend; with one pool (the ``pool`` arm)
the same coordinators share the units, which is pooling on its own, without
any of AuCaM's decisions.
A coordinator does one stage workflow at a time, and when it ends takes the
first action that applies: fg on the best CG compounds past
``fx_fg_threshold`` (up to ``send_fg``), cg on the best docked (up to
``send_cg``), dock the best screened (up to ``send_dock``), screen the next
batch.  It stops at its target's lead, or when the units it may spend run out.  No
cancelling, and no promotion by anything but the fixed threshold.  AuCaM only
runs what it is told.

``steer`` -- **AuCaM's controller**, with one pool of units for the whole
campaign.  Each policy cycle, from what the stage workflows have reported:

* *launch on completion*: a target's stages run side by side rather than one
  workflow at a time, and nothing more is launched for a target that has its
  lead.  Upstream work is *pulled*: ml1, dock and cg run only while the target
  is short of compounds worth promoting (``ready_keep``), because a screen or a
  dock is worth nothing except as a candidate for the stage that costs.
* *promotion* (``rank``): fg costs about nine tenths of a target's units, so
  which compound goes there is the decision that matters.  Instead of the
  mini-app's fixed ``fx_fg_threshold``, every compound with a CG estimate is
  ranked by ``P(lead)`` -- the chance it is confirmed, from the library prior
  and its ML1, docking and S3-CG measurements -- and a target without a lead is
  given its best candidate.  A target searches its library in sequence, not in
  parallel: at most ``fg_slots`` fg runs at a time, because a second compound
  is worth starting only once the first has failed.  (``--no-rate-limit``
  drops that and promotes everything that qualifies, as a pipeline would.)  Targets with nothing in
  flight are served first, and a run is funded only while the pool still holds
  one shot for every other target that has none.  That is what the pool buys:
  a hard target gets the attempts an easy target did not need.
* *cancel*: an fg run whose ``P(lead)``, with its S3-FG sets so far, is under
  ``p_cancel`` is stopped before its remaining sets; so is every fg run on a
  target that has just been given its lead.
* *stop*: at a lead for every target the campaign ends.

Both sides use the same stage rules, the same per-compound evidence and the
same units per target: the difference is only what AuCaM decides.  Requests
carry no priority; ordering and sizing are the scheduler's
(``scheduler.ImpeccablePolicy``), so the controller and the scheduler can be
switched on separately.
"""

from __future__ import annotations

import logging

from funnel import Funnel

from aucam import (
    CampaignController,
    CampaignDecision,
    Goal,
    LaunchRequest,
    PolicyResult,
    WorkflowResult,
)

logger = logging.getLogger(__name__)

MODES = ("split", "steer")
PROMOTIONS = ("threshold", "rank")


class ImpeccableController(CampaignController):
    def __init__(
        self,
        funnel: Funnel,
        *,
        mode: str = "steer",
        promote: str = "rank",
        cancel: bool = True,
        p_admit: float = 0.05,
        p_cancel: float = 0.02,
        fg_slots: int = 1,
        ready_keep: int = 2,
        lookahead: int = 2,
        rate_limit: bool = True,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if promote not in PROMOTIONS:
            raise ValueError(f"promote must be one of {PROMOTIONS}, got {promote!r}")
        super().__init__(rules=[])
        self.funnel = funnel
        self.cfg = funnel.cfg
        self.mode = mode
        self.promote = promote if mode == "steer" else "threshold"
        self.cancel = cancel and mode == "steer"
        self.p_admit = p_admit
        self.p_cancel = p_cancel
        self.fg_slots = max(1, int(fg_slots))
        self.ready_keep = max(1, int(ready_keep))
        self.rate_limit = bool(rate_limit)
        self.lookahead = lookahead
        self.in_fg: dict[tuple[int, str], float] = {}  # (target, cid) -> its P(lead) now
        self.cut: dict[str, str] = {}  # wf_id -> why
        # Queued-but-not-started workflows per (target, stage): AuCaM's queue
        # snapshot counts by type only, so the controller counts its own.
        self.launched: dict[tuple[int, str], int] = {}
        self.started: dict[tuple[int, str], int] = {}
        self.seen: set[str] = set()
        # Reporting workflows, and those stopped since the last policy cycle
        # though this controller did not stop them: (target, stage, compound).
        # AuCaM runs them again after a restart (see state()).
        self.live: dict[str, tuple[int, str, str | None]] = {}
        self.stopped: list[tuple[int, str, str | None]] = []
        self.records: list[dict] = []
        self.timeline: list[dict] = []

    # ── goal: a lead for every target ────────────────────────────────────────

    def goals(self) -> list[Goal]:
        return [
            Goal(
                name="leads",
                metric="targets_with_lead",
                threshold=self.funnel.n_targets,
                direction="maximize",
            )
        ]

    def is_goal_reached(self) -> bool:
        return self.funnel.goal_met()

    # ── observation ──────────────────────────────────────────────────────────

    def observe(self, **kwargs) -> dict:
        obs = super().observe(**kwargs)
        f = self.funnel
        obs["targets_with_lead"] = f.targets_with_lead
        obs["units_used"] = f.units_used
        self.stopped.clear()  # the campaign went on without them
        for wf_id, report in (obs.get("live_reports") or {}).items():
            m = getattr(report, "metrics", None) or {}
            if wf_id in self.seen or m.get("target") is None or not m.get("stage"):
                continue
            self.seen.add(wf_id)
            key = (int(m["target"]), str(m["stage"]))
            self.started[key] = self.started.get(key, 0) + 1
            self.live[wf_id] = (*key, (m.get("compounds") or [None])[0])
        snap = obs.get("queue_snapshot")
        self.timeline.append(
            {
                "t": round(f.elapsed(), 3),
                "targets_with_lead": f.targets_with_lead,
                "leads": len(f.leads),
                "units": f.units_used,
                "running": dict(obs.get("running") or {}),
                "queued": dict(getattr(snap, "by_type", {}) or {}),
            }
        )
        return obs

    # ── decisions ────────────────────────────────────────────────────────────

    def decide(self, obs: dict) -> PolicyResult:
        res = PolicyResult()
        if self.funnel.goal_met():
            res.terminate = True
            return res
        if self.cancel:
            self._cancel(res, obs)
        if self.mode == "split":
            self._split(res, obs)
        else:
            self._steer(res, obs)
        if res.launch_requests:
            self.funnel.start_clock()
        return res

    def _busy(self, obs: dict) -> dict[tuple[int, str], int]:
        """Workflows queued or running, by (target, stage): the ones still
        reporting, plus the ones launched that have not reported yet."""
        out: dict[tuple[int, str], int] = {}
        for report in (obs.get("live_reports") or {}).values():
            m = getattr(report, "metrics", None) or {}
            if m.get("target") is None or not m.get("stage") or m.get("done"):
                continue
            key = (int(m["target"]), str(m["stage"]))
            out[key] = out.get(key, 0) + 1
        waiting = getattr(obs.get("queue_snapshot"), "by_type", None) or {}
        running = obs.get("running") or {}
        if not waiting.get("fg") and not running.get("fg"):
            self.in_fg.clear()  # likewise: nothing of it is in flight
        for key, n in self.launched.items():
            if not waiting.get(key[1]) and not running.get(key[1]):
                # None of the stage is queued or running: one that never
                # reported (it failed at once, or was dropped) is not coming.
                self.started[key] = n
            queued = n - self.started.get(key, 0)
            if queued > 0:
                out[key] = out.get(key, 0) + queued
        return out

    def _launch(
        self,
        res: PolicyResult,
        t: int,
        stage: str,
        compounds: list[str] | None = None,
        batch: int | None = None,
        score: float | None = None,
    ) -> None:
        if stage == "ml1":
            ctx = {"target": t, "batch": batch, "score": None}
        else:
            self.funnel.claim(t, stage, compounds)
            ctx = {"target": t, "compounds": list(compounds), "score": score}
        self.launched[(t, stage)] = self.launched.get((t, stage), 0) + 1
        res.launch_requests.append(LaunchRequest.make(stage, context=ctx, requester=self.mode))

    # ── the mini-app's coordinators, one per target ──────────────────────────

    def _split(self, res: PolicyResult, obs: dict) -> None:
        f = self.funnel
        busy = self._busy(obs)
        for t in range(f.n_targets):
            if f.has_lead(t) or sum(v for (tt, _), v in busy.items() if tt == t):
                continue  # one workflow at a time, and nothing after its lead
            self._one_action(res, t)

    def _one_action(self, res: PolicyResult, t: int) -> None:
        f, c = self.funnel, self.cfg
        fg = f.fg_candidates(t)[: c.send_fg]
        if fg and f.fits(t, f.fg_unit_cost(t, fg[0])):
            return self._launch(res, t, "fg", fg, score=f.cg_mean(t, fg[0]))
        cg = f.cg_candidates(t)[: c.send_cg]
        if cg and f.fits(t, c.cost_cg):
            return self._launch(res, t, "cg", cg, score=f.targets[t].docked[cg[0]])
        dock = f.dock_candidates(t)[: c.send_dock]
        if dock and f.fits(t, c.cost_s1_exh1):
            return self._launch(res, t, "dock", dock, score=f.targets[t].screened[dock[0]])
        if f.fits(t, c.cost_ml1):
            b = f.next_batch(t)
            if b is not None:
                self._launch(res, t, "ml1", batch=b)

    # ── AuCaM's controller ───────────────────────────────────────────────────

    def _ready(self, t: int) -> int:
        """Compounds of target ``t`` worth promoting to fg now: ones with a
        CG estimate, no fg run and no claim, that the promotion rule would
        take."""
        return len(self._candidates(t))

    def _steer(self, res: PolicyResult, obs: dict) -> None:
        """Promote to fg, then pull upstream work for the targets that are
        short of candidates.  A stage is topped up only while the stage after
        it is short, so the units go to fg and not to screening a library."""
        f, c = self.funnel, self.cfg
        busy = self._busy(obs)
        self._admit_fg(res)
        for t in range(f.n_targets):
            if f.has_lead(t) or self._ready(t) >= self.ready_keep:
                continue
            s = f.targets[t]
            cg = f.cg_candidates(t)
            while (
                cg
                and busy.get((t, "cg"), 0) < self.lookahead
                and f.fits(t, c.cost_cg * c.max_cg_sets)
            ):
                group, cg = cg[: c.send_cg], cg[c.send_cg :]
                self._launch(res, t, "cg", group, score=s.docked[group[0]])
                busy[(t, "cg")] = busy.get((t, "cg"), 0) + 1
            dock = f.dock_candidates(t)
            while (
                dock
                and len(cg) < c.send_cg
                and busy.get((t, "dock"), 0) < self.lookahead
                and f.fits(t, c.cost_s1_exh1 * c.send_dock)
            ):
                group, dock = dock[: c.send_dock], dock[c.send_dock :]
                self._launch(res, t, "dock", group, score=s.screened[group[0]])
                busy[(t, "dock")] = busy.get((t, "dock"), 0) + 1
            if len(dock) < c.send_dock and busy.get((t, "ml1"), 0) < 1 and f.fits(t, c.cost_ml1):
                b = f.next_batch(t)
                if b is not None:
                    self._launch(res, t, "ml1", batch=b)

    def _admit_fg(self, res: PolicyResult) -> None:
        """Which compound goes to fg, the stage that costs nine tenths of a
        target's units.

        ``threshold``: every compound past ``fx_fg_threshold``, as the mini-app
        promotes, up to ``send_fg`` at a time per target.  ``rank``: the
        candidate with the best ``P(lead)``, for the target that is furthest
        from a lead, while the pool still holds a cheapest shot for every other
        target that needs one.
        """
        f, c = self.funnel, self.cfg
        need = [t for t in range(f.n_targets) if not f.has_lead(t)]
        for key in [k for k in self.in_fg if f.has_lead(k[0])]:
            self.in_fg.pop(key, None)
        if not need:
            return
        if not self.rate_limit:
            # Every candidate the rule admits, as soon as it qualifies: what a
            # pipeline does when nothing holds it back.
            for t in need:
                for cid in self._candidates(t):
                    if not f.fits(t, f.fg_unit_cost(t, cid)):
                        break
                    self.in_fg[(t, cid)] = f.p_lead(t, cid)
                    self._launch(res, t, "fg", [cid], score=self._score(t, cid))
            return
        # A sequential search per target: the targets with nothing in flight
        # first, and never the last shot another target still needs.
        typical = c.max_s2_rounds * c.cost_s2 + 2 * c.cost_fg
        flight = {t: 0 for t in need}
        for t, _cid in self.in_fg:
            if t in flight:
                flight[t] += 1
        while True:
            pick = None
            for t in sorted(need, key=lambda x: flight[x]):
                if flight[t] >= self.fg_slots:
                    continue
                cands = self._candidates(t)
                if cands:
                    pick = (t, cands[0])
                    break
            if pick is None:
                return
            t, cid = pick
            reserve = typical * sum(1 for x in need if x != t and flight[x] == 0)
            if f.left(t) < f.fg_unit_cost(t, cid) + reserve:
                return
            self.in_fg[(t, cid)] = f.p_lead(t, cid)
            flight[t] += 1
            self._launch(res, t, "fg", [cid], score=self._score(t, cid))

    def _candidates(self, t: int) -> list[str]:
        """Target ``t``'s compounds worth promoting to fg, best first.
        ``threshold``: past the mini-app's fixed ``fx_fg_threshold``, best CG
        estimate first.  ``rank``: P(lead) >= ``p_admit``, best chance first."""
        f = self.funnel
        if self.promote == "threshold":
            return f.fg_candidates(t)  # already sorted by CG estimate
        scored = [(f.p_lead(t, cid), cid) for cid in f.fg_candidates(t, threshold=False)]
        return [cid for p, cid in sorted(scored, reverse=True) if p >= self.p_admit]

    def _score(self, t: int, cid: str) -> float:
        """What the scheduler ranks the request by: lower first."""
        f = self.funnel
        return f.cg_mean(t, cid) if self.promote == "threshold" else -f.p_lead(t, cid)

    def _cancel(self, res: PolicyResult, obs: dict) -> None:
        """Stop an fg run that cannot pay off: its ``P(lead)`` with the S3-FG
        sets so far is under ``p_cancel``, or its target already has a lead."""
        f = self.funnel
        for wf_id, report in (obs.get("live_reports") or {}).items():
            m = getattr(report, "metrics", None) or {}
            if m.get("stage") != "fg" or wf_id in self.cut or m.get("done"):
                continue
            comps, t = m.get("compounds"), m.get("target")
            if not comps or t is None:
                continue
            t, cid = int(t), comps[0]
            why = None
            if f.has_lead(t):
                why = f"target {t} has its lead"
            else:
                n, mean = m.get("fg_n"), m.get("fg_mean")
                if isinstance(n, int) and n >= 1 and mean is not None:
                    p = f.p_lead(t, cid, fg=(mean, n))
                    if (t, cid) in self.in_fg:
                        self.in_fg[(t, cid)] = p
                    if p < self.p_cancel:
                        why = f"{cid}: S3-FG {mean:.2f} after {n} set(s), P(lead) {p:.3f}"
            if why:
                self.cut[wf_id] = why
                self.in_fg.pop((t, cid), None)
                res.decisions[wf_id] = CampaignDecision.CANCEL
                res.reasons[wf_id] = why
                logger.info("[IMPECCABLE] cancel %s: %s", wf_id, why)

    # ── bookkeeping ──────────────────────────────────────────────────────────

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)
        f = self.funnel
        m = result.final_metrics or {}
        t = m.get("target")
        rec = {
            "workflow_id": result.workflow_id,
            "stage": result.workflow_type,
            "target": t,
            "returncode": result.returncode,
            "cut": result.workflow_id in self.cut,
            "wall_time_s": result.wall_time_s,
            "spent": dict(result.spent or {}),
            "resources": dict(result.resources or {}),
            "compounds": m.get("compounds"),
            "batch": m.get("batch"),
            "t_end": round(f.elapsed(), 3),
            "targets_with_lead": f.targets_with_lead,
        }
        if result.workflow_id not in self.seen and t is not None:
            self.seen.add(result.workflow_id)
            key = (int(t), str(result.workflow_type))
            self.started[key] = self.started.get(key, 0) + 1
        self.records.append(rec)
        self.live.pop(result.workflow_id, None)
        if result.returncode == -1 and not rec["cut"] and t is not None:
            first = (rec["compounds"] or [None])[0]
            self.stopped.append((int(t), str(rec["stage"]), first))
        if rec["stage"] == "fg" and t is not None:
            for cid in rec["compounds"] or []:
                self.in_fg.pop((int(t), cid), None)
        logger.info(
            "[IMPECCABLE] T%s %s %s rc=%s cpus=%s — leads %d/%d, units %.1f, t=%.1fs",
            t,
            rec["stage"],
            rec["compounds"] or rec["batch"],
            result.returncode,
            rec["resources"].get("cpus"),
            f.targets_with_lead,
            f.n_targets,
            f.units_used,
            f.elapsed(),
        )

    # ── checkpoint and restart ───────────────────────────────────────────────

    def state(self) -> dict:
        """The funnel, and what is queued or running, by (target, stage).

        After a restart nothing runs: AuCaM queues again what was running, and
        what stopping the campaign cancelled.  So all of it is saved as launched
        and not started.
        """
        again = [*self.live.values(), *self.stopped]
        waiting = {k: max(0, n - self.started.get(k, 0)) for k, n in self.launched.items()}
        for t, stage, _ in again:
            waiting[(t, stage)] = waiting.get((t, stage), 0) + 1
        in_fg = set(self.in_fg) | {(t, cid) for t, stage, cid in again if stage == "fg" and cid}
        return {
            **super().state(),
            "funnel": self.funnel.state(),
            "waiting": [[t, stage, n] for (t, stage), n in waiting.items() if n],
            "in_fg": sorted([t, cid] for t, cid in in_fg),
            "cut": self.cut,
            "records": self.records,
        }

    def restore(self, state) -> None:
        if not isinstance(state, dict) or "funnel" not in state:
            raise ValueError("the checkpoint does not hold the funnel; its results are lost")
        self.funnel.restore(state["funnel"])
        super().restore(state)
        self.launched = {(int(t), stage): int(n) for t, stage, n in state["waiting"]}
        self.started = {}
        self.in_fg = {(int(t), cid): self.funnel.p_lead(int(t), cid) for t, cid in state["in_fg"]}
        self.cut = dict(state["cut"])
        self.records = list(state["records"])

    def get_summary(self) -> dict:
        f = self.funnel
        leads = sorted(f.leads.values(), key=lambda x: x["t"])
        first: dict[int, dict] = {}
        for x in leads:
            first.setdefault(x["target"], x)
        done = f.targets_with_lead >= f.n_targets
        by_stage: dict[str, dict[str, int]] = {}
        for r in self.records:
            d = by_stage.setdefault(r["stage"], {"completed": 0, "cancelled": 0, "cut": 0})
            d["completed" if r["returncode"] == 0 else "cancelled"] += 1
            d["cut"] += int(r["cut"])
        fg_runs = sum(len(s.fg) for s in f.targets.values())
        return {
            "mode": self.mode,
            "promote": self.promote,
            "cancel": self.cancel,
            "pooled": f.pooled,
            "targets": f.n_targets,
            "targets_with_lead": f.targets_with_lead,
            "goal_met": done,
            "time_to_goal_s": max(x["t"] for x in first.values()) if done else None,
            "units_to_goal": max(x["units"] for x in first.values()) if done else None,
            "units_total": f.units_used,
            "units_available": f.total_units,
            "units_by_target": f.units_by_target(),
            "first_lead": {
                str(t): {
                    "t": x["t"],
                    "units": x["units"],
                    "cid": x["cid"],
                    "dg": x["dg"],
                    "true_dg": x["true_dg"],
                }
                for t, x in sorted(first.items())
            },
            "false_leads": sum(1 for x in first.values() if x["true_dg"] > self.cfg.theta_lead),
            "fg_compounds": fg_runs,
            "tasks_by_tool": dict(f.tasks_by_tool),
            "workflows": by_stage,
        }
