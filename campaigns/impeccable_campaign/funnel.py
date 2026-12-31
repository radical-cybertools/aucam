"""The IMPECCABLE funnel as stages a campaign manager can run.

The mini-app's own workload (``workflow-mini-apps/examples/agentic-impeccable``,
``configs/pilot.yaml``): ``targets`` protein targets, each with its own
100,000-compound library, and four stage workflow types -- the same stages,
rules, costs and durations as the mini-app, with the agents taken out:

    ml1   screen one batch of 2,000 with the surrogate; keep its top 50
    dock  dock up to 20 compounds (exhaustiveness 1; a borderline one again at 4)
    cg    coarse ESMACS on up to 5 compounds, sets until SE <= 0.35
    fg    DeepDriveMD rounds until the pose shift is <= 0.1, then fine ESMACS
          sets until SE <= 0.25

A compound is a **lead** once its S3-FG mean is <= -10.0 kcal/mol with SE <=
0.25 -- the mini-app's confirmed lead.  The campaign's goal is a lead for every
target, as in the mini-app.

**Units are the whole experiment.**  ``cost_fg`` 5.0 a set and ``cost_s2`` 4.0 a
round make one compound through fg about 26 units, against 0.05 for a dock and
1.0 for a screen: fg is about nine tenths of what a target spends.  The
mini-app gives each target ``budget`` units of its own (120).  Three quarters of
the targets reach a lead on their first fg compound and leave 40 or more units
unspent; the rest need two to thirteen, and run out.  So how the units are
split across targets, not how fast a stage runs, decides how many leads a
campaign gets.

``Funnel`` is the campaign's one shared view of every target: what has been
screened, docked and refined, which compounds a queued or running workflow has
claimed, what the units left are, and when each lead was confirmed.  The
controller reads it to decide what to launch; a stage workflow writes its
results into it when it ends.

What is imported, unchanged, from the mini-app (``IMPECCABLE_DIR``):
``impeccable.chem`` (the synthetic evidence), ``impeccable.state`` (the caps and
the bookkeeping of what each stage has produced) and ``impeccable.workers`` (the
task body and its kernel).  Every value is keyed by (target seed, compound,
stage, set index), so a compound gets the same evidence in every arm of the
experiment, whatever order its stages run in.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from typing import Any

from impeccable import chem
from impeccable.rng import mix
from impeccable.state import JobState, TargetState

STAGES = ("ml1", "dock", "cg", "fg")
DEPTH = {"ml1": 0, "dock": 1, "cg": 2, "fg": 3}  # how close a stage is to a lead
_EPS = 1e-9

RunTask = Callable[[dict], Awaitable[dict]]
Progress = Callable[[dict], Awaitable[None]]


def target_seed(run_seed: int, t: int) -> int:
    """The workload seed of target ``t`` -- the mini-app's ``config.target_seed``."""
    return mix(run_seed, t)


class Funnel:
    """Every target's funnel, shared by the controller and the stage workflows.

    ``pooled``: the campaign spends one pool of ``targets x cfg.budget`` units
    wherever it likes (what AuCaM can do).  Otherwise each target has
    ``cfg.budget`` of its own and cannot borrow (the mini-app).
    """

    def __init__(self, cfg: Any, *, pooled: bool = True, n_targets: int | None = None) -> None:
        self.cfg = cfg
        self.n_targets = int(n_targets if n_targets is not None else cfg.targets)
        self.pooled = pooled
        self.seeds = {t: target_seed(cfg.seed, t) for t in range(self.n_targets)}
        self.targets = {t: TargetState(t, self.seeds[t], cfg) for t in range(self.n_targets)}
        self.total_units = float(cfg.budget) * self.n_targets
        self.pool_left = self.total_units
        self.claimed: dict[tuple[int, str], set[str]] = {}
        self.batches_claimed = dict.fromkeys(range(self.n_targets), 0)
        self.leads: dict[str, dict] = {}  # "t:cid" -> {t, cid, time, units, dg, se, true_dg}
        self.t0: float | None = None  # the first launch
        self.jobs = 0
        self.tasks_by_tool: dict[str, int] = {}

    # ── the clock ────────────────────────────────────────────────────────────

    def start_clock(self) -> None:
        if self.t0 is None:
            self.t0 = time.monotonic()

    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else time.monotonic() - self.t0

    # ── checkpoint ───────────────────────────────────────────────────────────

    # What a TargetState has learned (the mini-app's own attributes).
    _TARGET_FIELDS = (
        "budget_left",
        "next_batch",
        "screened",
        "docked",
        "docks",
        "dock_exh",
        "cg",
        "rounds",
        "fg",
    )

    def _identity(self) -> dict[str, Any]:
        """What a saved funnel must share with this one to be continued."""
        return {"seed": self.cfg.seed, "n_targets": self.n_targets, "pooled": self.pooled}

    def state(self) -> dict[str, Any]:
        """Everything a restarted campaign needs to go on, as JSON."""
        return {
            **self._identity(),
            "pool_left": self.pool_left,
            "elapsed": None if self.t0 is None else self.elapsed(),
            "targets": {
                str(t): {f: getattr(s, f) for f in self._TARGET_FIELDS}
                for t, s in self.targets.items()
            },
            "claimed": [[t, stage, sorted(c)] for (t, stage), c in self.claimed.items()],
            "batches_claimed": {str(t): n for t, n in self.batches_claimed.items()},
            "leads": self.leads,
            "jobs": self.jobs,
            "tasks_by_tool": self.tasks_by_tool,
        }

    def restore(self, saved: dict[str, Any]) -> None:
        """Load what ``state()`` returned, in place: the stage blocks hold this funnel."""
        mine = self._identity()
        if any(saved.get(k) != v for k, v in mine.items()):
            theirs = {k: saved.get(k) for k in mine}
            raise ValueError(f"the checkpoint is of another workload: {theirs}, not {mine}")
        self.pool_left = float(saved["pool_left"])
        if saved["elapsed"] is not None:
            self.t0 = time.monotonic() - float(saved["elapsed"])
        for t, values in saved["targets"].items():
            for name in self._TARGET_FIELDS:
                setattr(self.targets[int(t)], name, values[name])
        self.claimed = {(int(t), stage): set(c) for t, stage, c in saved["claimed"]}
        self.batches_claimed = {int(t): int(n) for t, n in saved["batches_claimed"].items()}
        self.leads = dict(saved["leads"])
        self.jobs = int(saved["jobs"])
        self.tasks_by_tool = dict(saved["tasks_by_tool"])

    # ── units ────────────────────────────────────────────────────────────────

    def left(self, t: int) -> float:
        """The units target ``t`` may still spend."""
        return self.pool_left if self.pooled else self.targets[t].budget_left

    def fits(self, t: int, cost: float) -> bool:
        return cost <= self.left(t) + _EPS

    def charge(self, t: int, cost: float) -> None:
        if self.pooled:
            self.pool_left = max(0.0, round(self.pool_left - cost, 9))
            for s in self.targets.values():  # keep TargetState's own view in step
                s.budget_left = self.pool_left
        else:
            s = self.targets[t]
            s.budget_left = max(0.0, round(s.budget_left - cost, 9))

    @property
    def units_used(self) -> float:
        if self.pooled:
            return round(self.total_units - self.pool_left, 9)
        return round(sum(self.cfg.budget - s.budget_left for s in self.targets.values()), 9)

    def units_by_target(self) -> dict[int, float]:
        return (
            {t: round(self.cfg.budget - s.budget_left, 9) for t, s in self.targets.items()}
            if not self.pooled
            else {}
        )

    # ── what the funnel knows ────────────────────────────────────────────────

    def cg_mean(self, t: int, cid: str) -> float | None:
        return self.targets[t]._estimate("CG", cid)

    def fg_stats(
        self, t: int, cid: str, extra: list[float] | None = None
    ) -> tuple[float, float, int]:
        vals = self.targets[t].fg.get(cid, []) + list(extra or [])
        mean, se = chem.mean_se(vals, self.cfg.sigma_fg)
        return mean, se, len(vals)

    def has_lead(self, t: int) -> bool:
        return any(v["target"] == t for v in self.leads.values())

    @property
    def targets_with_lead(self) -> int:
        return len({v["target"] for v in self.leads.values()})

    def goal_met(self) -> bool:
        return self.targets_with_lead >= self.n_targets

    def _record_leads(self, t: int) -> None:
        s = self.targets[t]
        for cid in s.fg:
            key = f"{t}:{cid}"
            if key not in self.leads and s.lead_confirmed(cid):
                mean, se, _ = self.fg_stats(t, cid)
                self.leads[key] = {
                    "target": t,
                    "cid": cid,
                    "t": round(self.elapsed(), 3),
                    "units": self.units_used,
                    "dg": mean,
                    "se": se,
                    "true_dg": chem.true_dg(self.seeds[t], cid, self.cfg),
                }

    # ── how likely a compound is to become a lead ────────────────────────────

    @property
    def fg_bias(self) -> float:
        """The pose bias an S3-FG set still carries once S2 has stopped: S2
        stops at the first round that leaves <= ``pose_refine``.

        The loop below needs a decay that shrinks the bias towards a positive
        floor, so both values are checked rather than left to hang: a
        ``pose_decay`` of 1 or more, or a ``pose_refine`` of 0 or less, would
        never reach the floor and the campaign would stop with no error at
        all.  Both come from the mini-app's workload file, which this campaign
        does not own, so an override is all it takes.
        """
        c, b = self.cfg, self.cfg.pose_bias
        if not 0.0 < c.pose_decay < 1.0 or c.pose_refine <= 0.0:
            raise ValueError(
                "the pose refinement would never finish: pose_decay must be above 0 and "
                f"below 1 and pose_refine above 0, got pose_decay={c.pose_decay!r} and "
                f"pose_refine={c.pose_refine!r}"
            )
        while b * c.pose_decay > c.pose_refine:
            b *= c.pose_decay
        return b * c.pose_decay

    def posterior(
        self, t: int, cid: str, fg: tuple[float, int] | None = None
    ) -> tuple[float, float]:
        """Mean and SD of the compound's true dG given every measurement so
        far: the library prior, ML1, docking, its S3-CG sets and -- given as
        (mean, n sets) -- its S3-FG sets.  Gaussian, each stage's own noise."""
        c, s = self.cfg, self.targets[t]
        meas = []
        if cid in s.screened:
            meas.append((s.screened[cid], c.ml1_sigma))
        if cid in s.docked:
            sd = c.sigma_s1_exh4 if s.dock_exh.get(cid) == 4 else c.sigma_s1_exh1
            meas.append((s.docked[cid], sd))
        meas += [(v, c.sigma_cg) for v in s.cg.get(cid, [])]
        if fg is not None and fg[1] > 0:
            meas.append((fg[0] - self.fg_bias, c.sigma_fg / math.sqrt(fg[1])))
        prec = 1.0 / c.dg_spread**2
        num = c.dg_mean * prec
        for v, sd in meas:
            prec += 1.0 / sd**2
            num += v / sd**2
        return num / prec, math.sqrt(1.0 / prec)

    def p_lead(self, t: int, cid: str, fg: tuple[float, int] | None = None) -> float:
        """The chance the compound is confirmed a lead: P(true dG + the pose
        bias an S3-FG set carries <= theta_lead)."""
        mu, sd = self.posterior(t, cid, fg)
        z = (self.cfg.theta_lead - self.fg_bias - mu) / sd
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    def fg_unit_cost(self, t: int, cid: str) -> float:
        """What taking ``cid`` through fg still costs: its S2 rounds left, then
        two S3-FG sets (one set can never confirm a lead)."""
        c, s = self.cfg, self.targets[t]
        rounds = len(s.rounds.get(cid, []))
        shifts = s.rounds.get(cid, [])
        left = 0 if (shifts and shifts[-1] <= c.pose_refine) else max(0, c.max_s2_rounds - rounds)
        sets = max(0, 2 - len(s.fg.get(cid, [])))
        return left * c.cost_s2 + sets * c.cost_fg

    # ── what may be launched ─────────────────────────────
    #
    # A claim stops two workflows taking one compound, and is never given
    # back: a compound sent to a stage is spent, whether the run completed or
    # the controller cancelled it.  That matters for a cancelled `fg` run,
    # which often leaves no `fg` reading behind -- without the claim the
    # compound would look untried and be promoted again, straight back into
    # the rule that just stopped it.  Releasing a claim would need a reason to
    # believe the compound is worth retrying; there is none, so there is no
    # release.

    def _claims(self, t: int, stage: str) -> set[str]:
        return self.claimed.setdefault((t, stage), set())

    def next_batch(self, t: int) -> int | None:
        c = self.cfg
        if self.batches_claimed[t] >= -(-c.library_size // c.ml1_batch):
            return None
        b = self.batches_claimed[t]
        self.batches_claimed[t] = b + 1
        self.targets[t].next_batch = b + 1
        return b

    def dock_candidates(self, t: int) -> list[str]:
        s = self.targets[t]
        held = self._claims(t, "dock")
        return [c for c in s.best("ML1", len(s.screened)) if c not in s.docked and c not in held]

    def cg_candidates(self, t: int) -> list[str]:
        s, c = self.targets[t], self.cfg
        held = self._claims(t, "cg")
        return [
            x
            for x in s.best("S1", len(s.docked))
            if x not in s.cg and x not in held and s.docked[x] <= c.fx_cg_threshold
        ]

    def fg_candidates(self, t: int, *, threshold: bool = True) -> list[str]:
        """Compounds with a CG estimate and no fg run.  ``threshold``: only
        those past the mini-app's ``fx_fg_threshold`` (what the fixture planner
        promotes); otherwise every one of them, for a controller that ranks."""
        s, c = self.targets[t], self.cfg
        held = self._claims(t, "fg")
        out = [x for x in s.best("CG", len(s.cg)) if x not in s.fg and x not in held]
        if threshold:
            out = [x for x in out if self.cg_mean(t, x) <= c.fx_fg_threshold]
        return out

    def claim(self, t: int, stage: str, compounds: list[str]) -> None:
        self._claims(t, stage).update(compounds)


# ── one stage job ────────────────────────────────────────────────────────────


def _next_calls(
    funnel: Funnel, job: JobState, cid: str, fg_parallel: int
) -> list[tuple[str, dict]]:
    """The calls ``cid`` needs next, by the mini-app's executor rule.  At most
    one at a time per compound, except a compound's first S3-FG sets: one set
    can never confirm a lead (its SE is the nominal 0.3 > 0.25), so with
    ``fg_parallel`` >= 2 the first two run at once."""
    cfg = funnel.cfg
    if any(job.in_flight(t, cid) for t in ("dock", "esmacs_cg", "ddmd_round", "esmacs_fg")):
        return []
    allowed = dict(job.allowed_calls(cid))
    entry = job.report().get(cid)
    if job.stage == "dock":
        borderline = entry is not None and (
            abs(entry["estimate"] - cfg.fx_redock_center) < cfg.fx_redock_halfwidth
        )
        if "dock" in allowed and (entry is None or borderline):
            return [("dock", allowed["dock"])]
        return []
    if job.stage == "cg":
        if "esmacs_cg" in allowed and (entry is None or entry["se"] > cfg.cg_refine_se):
            return [("esmacs_cg", {})]
        return []
    shifts = job.target.rounds.get(cid, []) + job.raw(cid)["rounds"]
    if "ddmd_round" in allowed and (not shifts or shifts[-1] > cfg.pose_refine):
        return [("ddmd_round", {})]
    if "esmacs_fg" in allowed and (entry is None or entry["se"] > cfg.fg_refine_se):
        n = 2 if entry is None and fg_parallel >= 2 else 1
        left = cfg.max_fg_sets - len(job.target.fg.get(cid, []))
        return [("esmacs_fg", {})] * max(1, min(n, left))
    return []


def _task_input(funnel: Funnel, t: int, job: JobState, tool: str, cid: str, args: dict) -> dict:
    """As the mini-app's ``inputs.task_input``: set and round indices count the
    compound's results and its calls in flight."""
    from impeccable.workers import make_input  # noqa: PLC0415

    s = funnel.targets[t]
    raw = job.raw(cid)
    fly = job.in_flight(tool, cid)
    sets, rounds = len(raw["values"]), len(raw["rounds"])
    common = {"seed": s.seed, "tool": tool, "cfg": funnel.cfg, "cid": cid}
    if tool == "dock":
        return make_input(**common, exhaustiveness=args["exhaustiveness"], attempt=sets + fly)
    if tool == "esmacs_cg":
        return make_input(**common, k=len(s.cg.get(cid, [])) + sets + fly)
    if tool == "ddmd_round":
        return make_input(**common, k=len(s.rounds.get(cid, [])) + rounds + fly + 1)
    done = len(s.rounds.get(cid, [])) + rounds
    return make_input(**common, k=len(s.fg.get(cid, [])) + sets + fly, rounds_done=done)


async def run_screen(
    funnel: Funnel, t: int, batch: int, run_task: RunTask, progress: Progress
) -> dict:
    """An ``ml1`` workflow: one batch of target ``t`` through the surrogate."""
    from impeccable.workers import make_input  # noqa: PLC0415

    s, cfg = funnel.targets[t], funnel.cfg
    cost = chem.cost("ml1", cfg)
    if not funnel.fits(t, cost):
        return {"stage": "ml1", "target": t, "batch": batch, "skipped": "budget"}
    funnel.charge(t, cost)
    inp = make_input(seed=s.seed, tool="ml1", cfg=cfg, batch=batch)
    await progress({"stage": "ml1", "target": t, "batch": batch, "cpus_in_use": 1, "running": 1})
    out = await run_task(inp)
    s.apply_screen([(c, e) for c, e in out["value"]["top"]])
    funnel.tasks_by_tool["ml1"] = funnel.tasks_by_tool.get("ml1", 0) + 1
    return {"stage": "ml1", "target": t, "batch": batch, "top": len(out["value"]["top"])}


async def run_job(
    funnel: Funnel,
    t: int,
    stage: str,
    compounds: list[str],
    cpus: int,
    run_task: RunTask,
    progress: Progress,
) -> dict:
    """A ``dock``, ``cg`` or ``fg`` workflow on target ``t``: its compounds
    through the stage's rule, at most ``cpus`` tasks at once.  A compound's next
    call starts as soon as its last one is back.  The results are folded into
    the funnel when the job ends -- also when it is cancelled, since their units
    were spent."""
    s = funnel.targets[t]
    funnel.jobs += 1
    job = JobState(f"J{funnel.jobs}", s, stage, compounds)
    cpus = max(1, int(cpus))
    running: dict[asyncio.Task, tuple[str, str]] = {}

    def fill() -> None:
        for cid in compounds:
            if len(running) >= cpus:
                return
            free = cpus - len(running)
            for tool, args in _next_calls(funnel, job, cid, fg_parallel=min(2, free)):
                if len(running) >= cpus:
                    return
                cost = job._cost(tool, **args)
                if not funnel.fits(t, cost):
                    continue
                inp = _task_input(funnel, t, job, tool, cid, args)
                job.check_tool(tool, cid, **args)
                job.commit(tool, cid, args)
                funnel.charge(t, cost)
                running[asyncio.ensure_future(run_task(inp))] = (tool, cid)

    def snapshot() -> dict:
        rep = job.report()
        out: dict[str, Any] = {
            "stage": stage,
            "target": t,
            "compounds": list(compounds),
            "cpus": cpus,
            "cpus_in_use": len(running),
            "running": len(running),
            "report": {
                c: {k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()}
                for c, e in rep.items()
            },
        }
        if stage == "fg":  # what the controller's cancel rule reads
            c = compounds[0]
            vals = job.raw(c)["values"]
            if vals:
                mean, se, n = funnel.fg_stats(t, c, vals)
                out.update(fg_mean=mean, fg_se=se, fg_n=n)
        return out

    try:
        fill()
        await progress(snapshot())
        while running:
            done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                tool, cid = running.pop(task)
                job.apply(tool, cid, task.result()["value"])
                funnel.tasks_by_tool[tool] = funnel.tasks_by_tool.get(tool, 0) + 1
            fill()
            await progress(snapshot())
    finally:
        for task in running:
            task.cancel()
        job.finish()
        funnel._record_leads(t)
    return snapshot()
