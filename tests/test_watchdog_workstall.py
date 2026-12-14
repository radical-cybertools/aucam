"""The watchdog fires on a campaign that logs while every unit of work is dead.

[183](asteer `plans/BACKLOG.md`). Job `25116081` logged a `[BANDIT]`/`[POLICY]`/`[SPEND]`
heartbeat every 2-5 s for four hours -- 24 227 lines, the last 1 s before the wall -- while
every inner campaign was dead from minute 36 of 240. The watchdog's only liveness signal was
`wc -l < campaign.log`, so it scored **0 stalls through a 3 h 22 m stall** and the stacks file
is 0 bytes. This file is the proof that the second detector sees that.

**Every test runs the SHIPPED `_watchdog`**, extracted from `delta_sbatch.sh` with `sed` and
`eval`ed, because a retyped copy of the loop would be a fixture asking a fixture -- the thing
this project's own notes call *"a joint that asks a fixture a question is not asking
production"*.

**`test_the_decoy_still_fires` is the load-bearing one.** The first design of this detector
took the newest mtime under `provenance/` and was dropped by measuring it: a dead inner
campaign appends `campaign_ended: completed` at its cancellation, so `transitions.jsonl`,
`results.jsonl`, `executions.jsonl` and `stages.jsonl` all kept advancing until 02:25:28 while
`tasks.jsonl` froze at 23:42:21. The decoy reproduces exactly that -- frozen `tasks.jsonl`,
the other four touched every tick -- and a detector keyed on the wrong file passes every other
test in this file and fails only this one.

**`test_it_bites` is the other half**: the same injection against the pre-change watchdog, read
out of git, must produce nothing. A mutation that does not bite is a claim about the mutation
first.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
SBATCH = ASD / "delta_sbatch.sh"

# Compressed so a case finishes in seconds instead of 15 minutes. The shipped script honours
# these ONLY when SLURM_JOB_ID is unset, which is itself asserted below.
FAST = {
    "ASD_WD_POLL_S": "1",
    "ASD_WD_WORK_FIRE": "3",
    "ASD_WD_WORK_HARD": "8",
    "ASD_WD_WORK_AGAIN": "4",
    "ASD_WD_WORK_MAX": "2",
    "ASD_WD_GPU_ROWS": "8",
}

# A stand-in driver: it heartbeats in the real LOG_FORMAT so the watchdog's pid discovery
# (field four) finds it, arms SIGUSR1 the way the campaign driver does, and -- depending on
# the case -- touches provenance files. It never does any work.
DRIVER = r"""
import faulthandler, os, signal, sys, time
log, stacks, runs, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
active = sys.argv[5]
faulthandler.register(signal.SIGUSR1, file=open(stacks, "a"), all_threads=True)
prov = os.path.join(runs, "r-a", "provenance")
os.makedirs(prov, exist_ok=True)
DECOYS = ["transitions.jsonl", "results.jsonl", "executions.jsonl", "stages.jsonl"]
if mode != "no_tasks":
    open(os.path.join(prov, "tasks.jsonl"), "a").write('{"task": 0}\n')
t0 = time.time()
with open(log, "a", buffering=1) as fh:
    while time.time() - t0 < 60:
        # `silent` logs for 4 s and THEN stops, which is 166's actual shape. A driver that
        # never logs at all is not that case: the watchdog reads the pid out of `campaign.log`
        # (field four), so with an empty log it never starts watching and the test would
        # measure nothing -- which is how this fixture was wrong on its first run.
        if mode != "silent" or time.time() - t0 < 4:
            fh.write("2026-12-09 00:00:00,000 INFO    %d asd: [POLICY-x] cycle: "
                     "active=%s queued=1 decisions=0\n" % (os.getpid(), active))
        if mode == "healthy":
            open(os.path.join(prov, "tasks.jsonl"), "a").write('{"task": 1}\n')
        if mode == "decoy":
            for name in DECOYS:
                open(os.path.join(prov, name), "a").write('{"event": "campaign_ended"}\n')
        time.sleep(0.2)
"""


def _watchdog_source(text: str) -> str:
    """The `_watchdog` function and the threshold block above it, from a script's text."""
    # Through `_watchdog`'s own closing brace, not the first one: the block also holds helpers
    # it calls (`_pool_col`, asteer row 198).
    body = re.search(r"^# ── BACKLOG 183.*?^_watchdog\(\) \{.*?^\}", text, re.S | re.M)
    if body is None:  # pre-change script: the function alone, no threshold block
        body = re.search(r"^_watchdog\(\) \{.*?^\}", text, re.S | re.M)
    assert body is not None, "could not find _watchdog in the script"
    return body.group(0)


def _run_case(tmp_path, mode, *, active="2", gpu="idle", script=None, seconds=14,
              pool_state=None, stream_state=None):
    """Run the shipped watchdog against a stand-in driver. Returns the watchdog log."""
    text = script if script is not None else SBATCH.read_text()
    log = tmp_path / "campaign.log"
    wlog = tmp_path / "wd.log"
    stacks = tmp_path / "stacks"
    runs = tmp_path / "runs"
    gpucsv = tmp_path / "gpu.csv"
    runs.mkdir()
    stacks.touch()
    gpucsv.write_text("".join(
        "%d, %s %%, 0 %%, 5 MiB\n" % (i, 97 if gpu == "busy" else 0)
        for _ in range(60) for i in range(4)))

    driver = subprocess.Popen(
        [sys.executable, "-c", DRIVER, str(log), str(stacks), str(runs), mode, active])
    try:
        for _ in range(100):           # let the log exist so pid discovery succeeds
            if log.exists() and log.stat().st_size:
                break
            time.sleep(0.05)
        harness = textwrap.dedent(f"""
            set -euo pipefail
            CAMPAIGN_LOG={log}
            WATCHDOG_LOG={wlog}
            STACK_DUMP={stacks}
            GPU_SAMPLE={gpucsv}
            RUN_ROOT={runs}
            {f"POOL_STATE={pool_state}" if pool_state is not None else ""}
            {f"STREAM_STATE={stream_state}" if stream_state is not None else ""}
            {_watchdog_source(text)}
            _watchdog &
            WD=$!
            sleep {seconds}
            kill $WD 2>/dev/null || true
            wait $WD 2>/dev/null || true
        """)
        env = {**os.environ, **FAST}
        env.pop("SLURM_JOB_ID", None)   # overrides are honoured only off a compute node
        subprocess.run(["bash", "-c", harness], env=env, timeout=120,
                       capture_output=True, text=True, check=False)
    finally:
        driver.terminate()
        driver.wait(timeout=10)
    return wlog.read_text() if wlog.exists() else ""


def _count(out, token):
    return len([l for l in out.splitlines() if f" {token} " in l or l.endswith(f" {token}")])


# ── the case that proves the file choice ────────────────────────────────────────────────────


def test_the_decoy_still_fires(tmp_path):
    """Frozen `tasks.jsonl`, the other four provenance files touched every tick.

    This is what 25116081's dead inner campaigns did: four of the five files advancing to
    02:25:28 while `tasks.jsonl` stayed at 23:42:21. A detector keyed on the newest mtime
    under `provenance/` passes every other test here and fails this one.
    """
    out = _run_case(tmp_path, "decoy")
    assert _count(out, "WORKSTALL-DUMP") >= 1, out


def test_the_plain_hang_fires_and_captures_a_stack(tmp_path):
    out = _run_case(tmp_path, "hang")
    assert _count(out, "WORKSTALL-DUMP") >= 1, out
    assert (tmp_path / "stacks").stat().st_size > 0, "SIGUSR1 landed but nothing was written"


def test_the_dump_budget_is_capped(tmp_path):
    """176 died on dump 52. The cap is what keeps this instrument from becoming that."""
    out = _run_case(tmp_path, "hang", seconds=30)
    assert _count(out, "WORKSTALL-DUMP") <= int(FAST["ASD_WD_WORK_MAX"]), out
    assert "WORKSTALL-CAPPED" in out, "the cap must say so, or a reader reads the gap as recovery"


# ── the controls: each must NOT fire ────────────────────────────────────────────────────────


def test_a_healthy_campaign_does_not_fire(tmp_path):
    out = _run_case(tmp_path, "healthy", seconds=20)
    assert _count(out, "WORKSTALL-DUMP") == 0, out


def test_a_legitimately_idle_campaign_does_not_fire(tmp_path):
    """`active=0` is startup, a drained queue or a spending-limit shutdown -- not a hang."""
    out = _run_case(tmp_path, "hang", active="0")
    assert _count(out, "WORKSTALL-DUMP") == 0, out


def test_startup_does_not_fire(tmp_path):
    """No `tasks.jsonl` at all is the first ~5.6 min of a real run, not silence."""
    out = _run_case(tmp_path, "no_tasks")
    assert _count(out, "WORKSTALL-DUMP") == 0, out


def test_a_busy_gpu_holds_the_soft_tier(tmp_path):
    """Idle is a TIER, not a gate: a hot GPU must suppress the SOFT tier.

    Run shorter than `WORK_HARD` so only the soft tier could fire. On the first run this case
    was given a window longer than `WORK_HARD` and the hard tier fired correctly at
    `nowork=8s gpu_busy=1` -- the test was wrong, not the detector, and the pair of cases
    below is what that bought.
    """
    assert int(FAST["ASD_WD_WORK_FIRE"]) < 6 < int(FAST["ASD_WD_WORK_HARD"])
    out = _run_case(tmp_path, "hang", gpu="busy", seconds=6)
    assert _count(out, "WORKSTALL-DUMP") == 0, out


def test_a_busy_gpu_still_fires_the_hard_tier(tmp_path):
    """And the escape hatch must work: a hang that spins a kernel cannot hide forever.

    This is the half an idle-only gate would miss, and the reason idle is a tier.
    """
    out = _run_case(tmp_path, "hang", gpu="busy", seconds=16)
    fired = [l for l in out.splitlines() if "WORKSTALL-DUMP " in l]
    assert fired, out
    assert "gpu_busy=1" in fired[0], fired[0]
    nowork = int(re.search(r"nowork=(\d+)s", fired[0]).group(1))
    assert nowork >= int(FAST["ASD_WD_WORK_HARD"]), (
        f"fired at {nowork} polls, before the GPU-blind tier at "
        f"{FAST['ASD_WD_WORK_HARD']}: {fired[0]}")


def test_the_two_classes_are_separable(tmp_path):
    """A driver that stops logging is 166's class and must fire the OLD token only."""
    out = _run_case(tmp_path, "silent")
    assert _count(out, "WORKSTALL-DUMP") == 0, out
    assert _count(out, "STALL-DUMP") >= 1, out


# ── and it bites ────────────────────────────────────────────────────────────────────────────


def test_it_bites(tmp_path):
    """The same injection against the pre-change watchdog must produce nothing.

    Read out of git rather than reconstructed, so this compares against what actually
    shipped. If the old code also fires, the decoy test is a claim about the test.
    """
    old = subprocess.run(
        ["git", "show", f"HEAD:campaigns/asd_campaign/{SBATCH.name}"],
        cwd=SBATCH.parent.parent.parent, capture_output=True, text=True, check=False)
    if old.returncode != 0 or "_watchdog()" not in old.stdout:
        pytest.skip("HEAD does not carry a readable delta_sbatch.sh")
    if "WORKSTALL-DUMP" in old.stdout:
        pytest.skip("the detector is already committed at HEAD; the bite was shown pre-commit")
    out = _run_case(tmp_path, "decoy", script=old.stdout)
    assert _count(out, "WORKSTALL-DUMP") == 0, "the old code cannot emit this token"
    assert _count(out, "STALL-DUMP") == 0, (
        "the old watchdog fired on a heartbeating driver, so this injection does not "
        "isolate the new class:\n" + out)


# ── the override is not a loaded gun ────────────────────────────────────────────────────────


def test_the_thresholds_are_overridable_only_off_a_compute_node():
    """`ASD_WD_WORK_FIRE=3` leaking into a production submission would be a dump storm."""
    text = SBATCH.read_text()
    guard = re.search(r'if \[ -z "\$\{SLURM_JOB_ID:-\}" \]; then(.*?)\nfi', text, re.S)
    assert guard is not None, "the override block must be gated on SLURM_JOB_ID being unset"
    for var in FAST:
        assert var in guard.group(1), f"{var} is overridable outside the gate"


def test_the_watchdog_log_records_the_thresholds_it_ran_with():
    """A silent override is a lie about which numbers ran."""
    assert "# thresholds: poll=" in SBATCH.read_text()


# ── the SHIPPED numbers, against what three jobs measured (asteer 193) ──────────────────────


def _shipped(var: str) -> int:
    """The default in `delta_sbatch.sh`, not the compressed test value."""
    m = re.search(rf"^{var}=(\d+)$", SBATCH.read_text(), re.M)
    assert m is not None, f"{var} has no shipped default"
    return int(m.group(1))


def test_the_soft_tier_is_reachable_inside_a_one_hour_leg():
    """Job `25143064` died for its last 15.43 min and the soft tier came due at 15.00.

    It was one poll from firing, so the dead quarter-hour went unrecorded.  The bar is the
    dead window itself: a detector that cannot fire inside the window it is watching for is
    not armed.  A margin of one poll is not a margin.
    """
    due_s = _shipped("_WD_WORK_FIRE") * _shipped("_WD_POLL_S")
    dead_window_s = 15.43 * 60
    assert due_s < dead_window_s - 120, (
        f"the soft tier comes due at {due_s / 60:.2f} min, which leaves "
        f"{(dead_window_s - due_s) / 60:.2f} min of 25143064's 15.43 min dead window -- "
        "under two minutes is not enough to take a stack before the wall")


def test_the_soft_tier_cannot_come_due_before_its_own_gpu_gate():
    """Below `GPU_ROWS` worth of samples, `gpubusy=0` cannot yet be true.

    A `WORK_FIRE` under that window is not a tighter detector, it is a number that can only
    fire through the hard tier -- so the idle evidence the soft tier is named for would never
    be the thing that fired it.

    AMENDED 2026-12-10: the gate went 240 -> 120 rows, so WORK_FIRE (12 min) is now well ABOVE
    it (5 min) rather than just past it, and THIS inequality is no longer the tight one. Which
    clock binds depends on when each starts, and they do not start together: in job 25153700
    the work clock was due 7 minutes before the gate opened, because `tasks.jsonl` froze four
    minutes before the GPUs went idle. Kept because the direction still has to hold -- a gate
    wider than WORK_FIRE would make the soft tier unreachable through its own evidence.
    """
    due_s = _shipped("_WD_WORK_FIRE") * _shipped("_WD_POLL_S")
    gate_s = _shipped("_WD_GPU_ROWS") / 4 * 10  # 4 GPUs per round, 10 s apart
    assert due_s > gate_s, (
        f"the soft tier comes due at {due_s}s but its GPU gate needs {gate_s}s of samples")


def test_the_gpu_blind_tier_still_clears_a_legitimate_label():
    """`WORK_HARD` ignores the GPUs, so only its size keeps it off a live label.

    A 1 ns `md_label` writes nothing to `tasks.jsonl` for its whole run: 1309 s was the
    longest measured (`25143064`).  The hard tier must clear that, or it dumps on healthy
    work.  **This is the check that refuses a "make the hard tier reachable in an hour"
    edit**, which would set it below a label's own silence.
    """
    hard_s = _shipped("_WD_WORK_HARD") * _shipped("_WD_POLL_S")
    longest_label_s = 1309.1
    assert hard_s > longest_label_s * 1.5, (
        f"the GPU-blind tier comes due at {hard_s}s against a label that legitimately runs "
        f"{longest_label_s}s in silence -- under 1.5x it will fire on healthy work")


def test_the_task_gap_margin_is_not_claimed_by_the_soft_tier_alone():
    """The measured longest LEGITIMATE `tasks.jsonl` gap is 15.08 min (`25143064`).

    `WORK_FIRE` is below it on purpose, because no threshold on that file can separate a dead
    label from a live one -- both write nothing.  The separation is the GPU gate.  This test
    exists so that fact stays written down where the numbers are: if someone later raises
    `WORK_FIRE` past the gap to "make it safe", they have rebuilt the blind spot that cost
    `25143064` its last quarter-hour.
    """
    due_s = _shipped("_WD_WORK_FIRE") * _shipped("_WD_POLL_S")
    longest_legitimate_gap_s = 15.08 * 60
    assert due_s < longest_legitimate_gap_s, (
        "WORK_FIRE now exceeds the longest legitimate task gap, so the soft tier is gated on "
        "the task file rather than on the GPUs -- read asteer 193 before changing this")
    text = SBATCH.read_text()
    assert "3.00 min" in text and "13.83 min" in text, (
        "the GPU gate's two measured numbers must stay beside the thresholds they justify")


# ── The GPU gate, resized 2026-12-10 from every ASD gpusample.csv on disk ────────────────────
#
# Item 183 recurred in job 25153700 and the detector stayed silent, and the reason was NOT
# WORK_FIRE: the work clock had been due for 7 minutes. `gpubusy=0` needs a FULL `GPU_ROWS`
# window of samples, and at 240 rows that window only closed ~36 s before the wall. Four jobs
# of four have now ended in a dead window and `*.stacks` is 0 bytes in every one.
#
# These two tests pin the gate between the two measured populations, so it cannot drift back
# over either edge. Numbers from the four jobs' samplers, 10 s rounds, 4 GPUs per round.

#: Longest all-GPU-idle stretch EXCLUDING each job's trailing dead window -- what the gate must
#: TOLERATE. 25116081 / 25139314 / 25143064 / 25153700.
_LEGITIMATE_IDLE_MIN = (3.2, 2.2, 3.0, 2.5)
#: Each job's trailing dead window -- what the gate must CATCH.
_DEAD_WINDOW_MIN = (202.7, 9.3, 13.8, 10.8)


def _gate_s() -> float:
    """Seconds of sampler history `gpubusy=0` needs: 4 GPUs per round, 10 s apart."""
    return _shipped("_WD_GPU_ROWS") / 4 * 10


def test_the_gpu_gate_tolerates_the_longest_legitimate_idle_stretch():
    """A gate at or under a legitimate stretch turns the detector into a false-alarm source.

    The campaign idles every GPU legitimately whenever the design chain is in its CPU-only
    Rosetta stages (packmin / fastrelax / filter_shape, asteer 111), so this is a real
    population and not a theoretical one.
    """
    worst = max(_LEGITIMATE_IDLE_MIN) * 60
    assert _gate_s() > worst, (
        f"the GPU gate opens after {_gate_s()}s but a LEGITIMATE all-idle stretch has been "
        f"measured at {worst}s ({max(_LEGITIMATE_IDLE_MIN)} min) -- it would false-fire")
    margin = _gate_s() / worst
    assert margin >= 1.5, (
        f"the gate is only {margin:.2f}x the longest legitimate stretch; under 1.5x, re-measure "
        f"that population before tightening it further (asteer 193)")


def test_the_gpu_gate_opens_inside_the_shortest_dead_window_ever_observed():
    """THE TEST THIS RESIZE EXISTS FOR, and the one 240 failed.

    A gate wider than a dead window cannot fire inside it, so no stack is ever taken -- which
    is why item 183 has four instances and zero stacks.
    """
    shortest = min(_DEAD_WINDOW_MIN) * 60
    assert _gate_s() < shortest, (
        f"the GPU gate needs {_gate_s()}s of samples but the SHORTEST dead window on record is "
        f"{shortest}s ({min(_DEAD_WINDOW_MIN)} min) -- the detector cannot fire inside it and "
        f"183 gets no stack again")
    # And with room for the dump itself: the soft tier takes a py-spy/faulthandler sample after
    # it fires, which is worthless if the wall arrives first.
    assert shortest - _gate_s() >= 120, (
        f"only {shortest - _gate_s()}s between the gate opening and the shortest dead window "
        f"ending; a fire with no time to dump is a detector that reports and proves nothing")


def test_the_resize_keeps_its_own_measured_numbers_beside_the_thresholds():
    """A threshold whose justification is not in the file is a number nobody can re-derive."""
    text = SBATCH.read_text()
    for n in ("3.2", "9.3", "1.56"):
        assert n in text, (
            f"{n} is missing from delta_sbatch.sh: the gate's measured population bounds and "
            f"its margin must stay beside the threshold they justify")


# ── the `local` pool's column (asteer row 198) ──────────────────────────────────────────────


def _pool_state(path, **over):
    """A state file as `impress_a.exec.backend.SaturationPool._write` writes it: flat one-line
    JSON with `separators=(", ", ": ")`, which is the spelling `_pool_col`'s `sed` reads."""
    state = {"pool": "local", "pid": 1, "seq": 9, "saturated": True, "workers": 4, "busy": 4,
             "queued": 3, "peak_queued": 5, "saturations": 1, "oldest": "r0002_l0_s4_preorg_score",
             "oldest_age_s": 100.0, "oldest_started_at": round(time.time() - 100, 3),
             "at": round(time.time(), 3), "held_s": 1.0}
    state.update(over)
    path.write_text(json.dumps(state, separators=(", ", ": ")) + "\n")


def _samples(out):
    return [l for l in out.splitlines() if not l.startswith("#") and " pool=" in l]


def test_a_saturated_pool_is_on_every_sample_with_a_live_age(tmp_path):
    """The age is computed by the watchdog from an absolute start, so it keeps growing through a
    wedge in which nothing rewrites the file."""
    state = tmp_path / "pool.json"
    _pool_state(state, oldest_age_s=0.0)   # the WRITTEN age is stale on purpose: not the one read
    out = _run_case(tmp_path, "healthy", pool_state=state, seconds=4)
    rows = _samples(out)
    assert rows, out
    for row in rows:
        col = re.search(r"pool=(\S+) q=(\S+) oldest=(\S+)@(\d+)s sat=(\S+) stream=-$", row)
        assert col, row
        assert col.group(1, 2, 3, 5) == ("4/4", "3", "r0002_l0_s4_preorg_score", "1"), row
        assert int(col.group(4)) >= 100, row


def test_a_cleared_pool_and_an_absent_file_keep_the_column_count(tmp_path):
    state = tmp_path / "pool.json"
    _pool_state(state, saturated=False, busy=0, queued=0, oldest=None, oldest_age_s=None,
                oldest_started_at=None)
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    cleared = _samples(_run_case(tmp_path / "a", "healthy", pool_state=state, seconds=3))
    absent = _samples(_run_case(tmp_path / "b", "healthy", seconds=3))
    assert cleared and all(r.endswith("pool=0/4 q=0 oldest=-@-s sat=0 stream=-") for r in cleared), cleared
    assert absent and all(r.endswith("pool=- q=- oldest=- sat=- stream=-") for r in absent), absent
    assert {len(r.split()) for r in cleared} == {len(r.split()) for r in absent}


def test_sat_reads_the_held_episode_when_the_pool_reports_one(tmp_path):
    """IMPRESS Q3a: inside a hand-off at the threshold the FACT is false while the EPISODE is
    still open. The column shows the episode, so it does not flicker between samples the way job
    `25249809`'s did; a file from a pool that predates the field still reads its fact."""
    state = tmp_path / "pool.json"
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    _pool_state(state, saturated=False, busy=4, queued=0, episode_open=True)
    held = _samples(_run_case(tmp_path / "a", "healthy", pool_state=state, seconds=3))
    assert held and all(r.endswith(" sat=1 stream=-") for r in held), held
    _pool_state(state, saturated=True, episode_open=False)   # the field wins over the fact
    closed = _samples(_run_case(tmp_path / "b", "healthy", pool_state=state, seconds=3))
    assert closed and all(r.endswith(" sat=0 stream=-") for r in closed), closed


def test_the_job_exports_the_variable_the_pool_reads():
    """`SaturationPool` reads `ASD_POOL_STATE` (`impress_a.exec.backend.POOL_STATE_ENV`); the
    driver inherits it from this script, and the watchdog reads the same path."""
    text = SBATCH.read_text()
    assert 'export ASD_POOL_STATE="${POOL_STATE}"' in text
    assert re.search(r'^POOL_STATE="\$\{CAMPAIGN_DIR\}/logs/', text, re.M), \
        "beside the watchdog, outside the run root (row 166's measurement)"


# ── the stream heartbeat column (asteer Q3b) ──────────────────────────────────────────────


def _stream_state(prefix, name, index=0, **over):
    """A heartbeat as `rome.StreamHeartbeat.write` writes it: flat one-line JSON."""
    now = time.time()
    state = {"stream": name, "index": index, "pid": 1, "host": "n", "status": "RUNNING",
             "step": "sleep", "step_age_s": 0.0, "step_started_at": round(now, 3),
             "loops": 9, "claimed": 3, "emitted": 3, "reaped": 0, "last_emit_at": None,
             "failed": None, "stacks": 0, "at": round(now, 3), "interval_s": 5.0}
    state.update(over)
    path = f"{prefix}.{name}.{index}.json"
    with open(path, "w") as fh:
        fh.write(json.dumps(state, separators=(", ", ": ")) + "\n")


def _stream_cols(out):
    return [re.search(r" (stream=\S+)$", r).group(1) for r in _samples(out)]


def test_a_hung_stream_step_is_on_every_sample_with_a_live_age(tmp_path):
    """The age comes from the absolute step start, so it grows through a hang in which the
    loop never moves -- and `hb` (the file's own age) says the writer is still alive."""
    prefix = str(tmp_path / "asd.stream")
    _stream_state(prefix, "pocket_preorg", step="claim",
                  step_started_at=round(time.time() - 300, 3))
    cols = _stream_cols(_run_case(tmp_path, "healthy", stream_state=prefix, seconds=3))
    assert cols, "no samples"
    for col in cols:
        m = re.fullmatch(r"stream=pocket_preorg:RUNNING:claim@(\d+)s:hb(\d+)s", col)
        assert m and int(m.group(1)) >= 300 and int(m.group(2)) <= 10, col


def test_a_failed_stream_and_a_second_one_share_the_column(tmp_path):
    """One token per stream, comma-joined; a failed loop and a stale writer both show."""
    prefix = str(tmp_path / "asd.stream")
    _stream_state(prefix, "lig_anchor")
    _stream_state(prefix, "pocket_preorg", status="FAILED", step="claim",
                  failed="KeyError: 'n1'", at=round(time.time() - 120, 3))
    cols = _stream_cols(_run_case(tmp_path, "healthy", stream_state=prefix, seconds=3))
    assert cols
    for col in cols:
        tokens = col[len("stream="):].split(",")
        assert len(tokens) == 2, col
        failed = next(t for t in tokens if t.startswith("pocket_preorg:"))
        assert failed.startswith("pocket_preorg:FAILED:claim@"), col
        assert int(re.search(r":hb(\d+)s$", failed).group(1)) >= 120, col


def test_the_job_exports_the_variable_the_stream_config_reads():
    """`streams.STREAM_STATE_ENV` is read by the DRIVER, which inherits it from this script."""
    text = SBATCH.read_text()
    assert 'export ASD_STREAM_STATE="${STREAM_STATE}"' in text
    assert re.search(r'^STREAM_STATE="\$\{CAMPAIGN_DIR\}/logs/', text, re.M)
