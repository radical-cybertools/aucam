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
    body = re.search(r"^# ── BACKLOG 183.*?^}", text, re.S | re.M)
    if body is None:  # pre-change script: the function alone, no threshold block
        body = re.search(r"^_watchdog\(\) \{.*?^\}", text, re.S | re.M)
    assert body is not None, "could not find _watchdog in the script"
    return body.group(0)


def _run_case(tmp_path, mode, *, active="2", gpu="idle", script=None, seconds=14):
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
