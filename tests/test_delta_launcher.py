"""The job script hands the campaign its two roots, and names the chain that asks Model B.

[144](asteer `plans/BACKLOG.md`), joint 0 of E6's pre-flight. Every assertion here reads the
**shipped** `delta_sbatch.sh`, `README.md` and `campaign.yaml` rather than a fixture, because
the defect was in those files and a test over a mock of them would have passed throughout.

**Nothing in this row raises**, which is why it is worth a test file. With no `ASD_LABEL_ROOT`
the campaign logs *"label: no label store configured, so this measurement reaches no trainer"*
and runs the design and label halves to the wall; with no `ASD_REGISTRY_ROOT` it promotes
inside `<run_root>/registry`, which `run_asd_surrogates_rome.py` never publishes into, so the
gate is handed no candidate and says `INSUFFICIENT_EVIDENCE` about a corpus that was never the
problem; and pointed at the control arm it would do all of that correctly while consulting no
model at all.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import run_campaign  # noqa: E402

SBATCH = (ASD / "delta_sbatch.sh").read_text()
README = (ASD / "README.md").read_text()
CONFIG = ASD / "campaign_configs" / "campaign.yaml"


# ── the two roots ───────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("var", ["ASD_LABEL_ROOT", "ASD_REGISTRY_ROOT"])
def test_the_job_script_exports_the_root_the_other_side_reads(var):
    """`run_asd_surrogates_rome.py:180-181` reads both from the environment."""
    assert re.search(rf"^export {var}=", SBATCH, re.M), f"{var} is not exported"


@pytest.mark.parametrize("var", ["ASD_LABEL_ROOT", "ASD_REGISTRY_ROOT"])
def test_an_exported_root_wins_over_the_per_job_default(var):
    """`:-` and not `=`, so a store you keep is not overwritten with this job's id.

    The default sits under `${ASD_ROOT}`, which carries `$SLURM_JOB_ID`; labels bought by one
    job would then be invisible to the next, which is the half of the ddict-lifetime problem
    that lives on this side of the seam.
    """
    assert re.search(rf'^export {var}="\$\{{{var}:-', SBATCH, re.M)


def test_the_label_store_is_passed_and_not_merely_defaulted():
    """In ARGS, so the job's own `Running:` line says which store it used."""
    # `\n)` and not `)`: the array carries comments, and one of them says "(records.jsonl)".
    args = SBATCH.split("ARGS=(", 1)[1].split("\n)", 1)[0]
    assert "--label-store" in args


def test_both_roots_are_created_before_the_campaign_starts():
    """`LabelQueue` writes into the directory it is given rather than making it."""
    mkdir = [ln for ln in SBATCH.splitlines() if ln.startswith("mkdir -p") or "${ASD_LABEL_ROOT}" in ln]
    joined = "\n".join(mkdir)
    assert "${ASD_LABEL_ROOT}" in joined and "${ASD_REGISTRY_ROOT}" in joined


def test_the_summary_counts_the_store_the_trainer_reads():
    """`Records :` counts AuCaM's own `records.jsonl` and would report a number either way."""
    summary = SBATCH.split("ASD campaign done", 1)[1]
    assert "${ASD_LABEL_ROOT}" in summary, "a job that bought no usable label should say so"


def test_the_script_is_valid_bash():
    """The ARGS array grew a comment, and an array literal is where that is least obvious."""
    import subprocess

    done = subprocess.run(["bash", "-n", str(ASD / "delta_sbatch.sh")], capture_output=True)
    assert done.returncode == 0, done.stderr.decode()


# ── the registry the gate looks in ──────────────────────────────────────────────────────────


def _promotion(monkeypatch, *, config: dict, env: str | None) -> str:
    monkeypatch.delenv("ASD_REGISTRY_ROOT", raising=False)
    if env is not None:
        monkeypatch.setenv("ASD_REGISTRY_ROOT", env)
    return run_campaign._promotion_policy({"promotion": config}, "/runs")["registry_root"]


def test_the_shared_registry_is_preferred_over_the_per_run_default(monkeypatch):
    """The finding: `_promotion_policy`'s docstring claimed this and the code did not.

    ROME publishes every `ModelManifest` into `$ASD_REGISTRY_ROOT`. A campaign promoting in
    `<run_root>/registry` is promoting in a directory nobody publishes into, so the gate sees
    no candidate -- and reports `INSUFFICIENT_EVIDENCE`, which reads like a corpus problem.
    """
    root = _promotion(monkeypatch, config={"model_id": "pocket_preorg"}, env="/shared/registry")

    assert root == "/shared/registry"


def test_a_config_that_names_a_root_still_wins(monkeypatch):
    """A config that names one means it; the environment is the fallback, not the authority."""
    root = _promotion(monkeypatch, config={"model_id": "pocket_preorg",
                                           "registry_root": "/named"}, env="/shared/registry")

    assert root == "/named"


def test_with_neither_it_is_still_the_run_s_own_registry(monkeypatch):
    """The per-run default is last because nothing outside the process can see it."""
    root = _promotion(monkeypatch, config={"model_id": "pocket_preorg"}, env=None)

    assert root == os.path.join("/runs", "registry")


# ── the chain the run is actually about ─────────────────────────────────────────────────────


def test_neither_the_script_nor_the_readme_tells_anyone_to_use_the_control_arm():
    """`delta-small-molecule.yaml` declares no `preorg_score` stage: Model B is never asked.

    Checked on the `export` lines only, because both files discuss the control arm by name in
    prose -- saying why not to use it is the opposite of telling someone to. The CPU smoke
    recipe is skipped by name: it points at a mock chain on purpose, and it is not E6.
    """
    for name, text in (("delta_sbatch.sh", SBATCH), ("README.md", README)):
        for line in text.splitlines():
            if "ASD_DESIGN_SPEC=" in line and "mock" not in line:
                assert "delta-small-molecule" not in line, f"{name}: {line.strip()}"
                assert "asd-smb-delta.yaml" in line, f"{name}: {line.strip()}"


def test_neither_file_tells_anyone_to_use_a_label_spec_that_never_existed():
    """`delta-label.yaml` has never existed on any branch (asteer item 35)."""
    for name, text in (("delta_sbatch.sh", SBATCH), ("README.md", README)):
        for line in text.splitlines():
            if "ASD_LABEL_SPEC=" in line and "mock" not in line:
                assert "delta-label.yaml" not in line, f"{name}: {line.strip()}"


# ── the two knobs E6 was sized with ─────────────────────────────────────────────────────────


def test_the_shipped_config_still_loads_with_the_e6_sizing():
    """A config edited for one run and never loaded is backlog 112's failure in a new place."""
    import yaml

    cfg = yaml.safe_load(CONFIG.read_text())

    assert cfg["max_concurrency_per_workflow"] == 2, "two md_label tasks, 2 GPUs of 4"
    assert cfg["surrogates"]["models"] == ["pocket_preorg"], "Model B, and nothing idle beside it"


def test_the_per_model_constants_keep_every_model(monkeypatch):
    """Narrowing `models` is a selection; `min_samples` and `trainer_gpus` are not.

    Re-widening the selection should not also have to remember to re-add the constants.
    """
    import yaml

    surrogates = yaml.safe_load(CONFIG.read_text())["surrogates"]

    for key in ("min_samples", "trainer_gpus"):
        assert set(surrogates[key]) == {"pocket_preorg", "aff_delta", "lig_anchor"}


# ---------------------------------------------------------------------------
# job 24906887: the launcher built a command argparse refuses, and the job
# reported COMPLETED 0:0 anyway
# ---------------------------------------------------------------------------


def _args_flags() -> set[str]:
    """Every long flag the shipped ARGS array passes, comments stripped.

    Comments are stripped because the array now CARRIES a struck-through
    `~~--train-impl~~` note recording why it was removed; counting that would
    re-raise the very defect it documents.
    """
    body = re.search(r"^ARGS=\(\n(.*?)^\)", SBATCH, re.M | re.S)
    assert body, "ARGS array not found in delta_sbatch.sh"
    flags = set()
    for line in body.group(1).splitlines():
        line = line.split("#", 1)[0].strip()
        match = re.match(r"(--[a-z0-9-]+)", line)
        if match:
            flags.add(match.group(1))
    return flags


def test_every_flag_the_launcher_passes_is_one_the_campaign_defines():
    """The whole of job 24906887, as an assertion that costs no allocation.

    `run_campaign.py` dropped `--train-impl` with the training round (backlog
    127, c9368ab, 2026-12-02) and left a struck-through comment where it had
    been; `delta_sbatch.sh` kept passing it through nine later commits. The
    next launch was refused by argparse in 26 seconds -- one A100 node, four
    GPUs, four empty directories -- and `sacct` said COMPLETED, exit 0:0.

    Read as text rather than by building the parser, so this test says which
    flag is dead instead of only that the run died.
    """
    # EVERY long option of each call, not just the first string: `--verbose` is
    # declared as `add_argument("-v", "--verbose", ...)`, and a regex anchored on
    # the first argument calls it dead. The first draft of this test did exactly
    # that and accused the shipped script of a defect it does not have.
    defined = {
        flag
        for call in re.findall(r"add_argument\((.*?)\)",
                               (ASD / "run_campaign.py").read_text(), re.S)
        for flag in re.findall(r'"(--[a-z0-9-]+)"', call)
    }
    assert defined, "no add_argument calls found -- this test would pass vacuously"

    dead = sorted(_args_flags() - defined)
    assert not dead, (
        f"delta_sbatch.sh passes {dead}, which run_campaign.py does not define. "
        "argparse exits 2 before the campaign starts and the job still reports COMPLETED"
    )


def test_the_removed_flag_is_specifically_gone():
    """Named, because a generic check passes the moment someone deletes the array."""
    assert "--train-impl" not in _args_flags()


def test_the_campaigns_exit_code_reaches_the_job():
    """`|| true` keeps the summary; it must not keep the exit code.

    Two runs were read as successes because of this: 24877098 (refused at the
    interlock, reported success for eight runs that wrote nothing) and 24906887
    (refused by argparse). `sacct` is the first thing anyone reads.
    """
    assert "CAMPAIGN_RC=$?" in SBATCH, "the campaign's exit code is still being discarded"
    assert re.search(r'^exit "\$\{CAMPAIGN_RC\}"', SBATCH, re.M), (
        "the script does not exit with the campaign's code, so a refused run reports COMPLETED"
    )
    # The summary must still print: that is why `|| true` was there at all.
    rc_line = SBATCH.index("CAMPAIGN_RC=$?")
    assert SBATCH.index("=== ASD campaign done") > rc_line
    assert SBATCH.index('exit "${CAMPAIGN_RC}"') > SBATCH.index("=== ASD campaign done")


# ───────────────────────── the environment the job INHERITS, job 24993527 ─────────────────────


def test_the_launcher_refuses_a_cm_dir_that_does_not_hold_this_campaign():
    """Job 24993527 died in TEN SECONDS of a four-hour A100 allocation, silently.

    `~/.bashrc` on this account exports `CM_DIR` at the retired hdd filesystem, where the
    campaign has not lived since the checkouts moved, and `sbatch` forwards the whole
    environment by default. The script took that value, sourced a file that does not
    exist, and `set -e` ended the job after five lines of header.

    The guard must come BEFORE the `source`, or it guards nothing.
    """
    assert 'if [ ! -r "${CAMPAIGN_DIR}/delta_env_setup.sh" ]; then' in SBATCH
    guard = SBATCH.index('if [ ! -r "${CAMPAIGN_DIR}/delta_env_setup.sh" ]')
    src = SBATCH.index('source "${CAMPAIGN_DIR}/delta_env_setup.sh"')
    assert guard < src, "the check must precede the source it protects"
    assert "unset IMPRESS_DIR CM_DIR" in SBATCH, "the refusal must name the remedy"


def test_the_launcher_prints_cm_dir_before_it_uses_it():
    """The 24993527 log named the spec and the backend and never said which checkout."""
    echo = SBATCH.index('echo "CM_DIR      : ${CM_DIR}"')
    assert echo < SBATCH.index('source "${CAMPAIGN_DIR}/delta_env_setup.sh"')


def test_stderr_is_not_sent_somewhere_the_output_is_not():
    """An `--error` directive and a command-line `--output` put the streams in two files.

    That is how 24993527's ONE diagnostic line -- `No such file or directory` -- came to
    sit in `campaign_manager/logs/` while the log being watched ended mid-header. With
    no `--error`, Slurm merges stderr into whatever `--output` resolves to, the
    command-line one included.
    """
    assert not re.search(r"^#SBATCH --error", SBATCH, re.M), (
        "an --error directive splits the streams from a command-line --output"
    )
    assert re.search(r"^#SBATCH --output", SBATCH, re.M), "the default output path is gone"


# ── 166: the instrument, and where it is allowed to write ───────────────────────────────────
#
# Six runs of this campaign have stopped logging 10--31 minutes before their job ended, and
# **2.0 node-hours of allocation have run after the last line was written**. Five candidates are
# open and NONE is attributed; what separates them is one thing no run has produced, a stack of
# the driver taken during the silence. These tests are about the instrument, not the cause.


def test_the_stack_dumps_are_armed_whatever_the_invocation(tmp_path):
    """**Always on, by the user's decision 2026-12-07.**

    An instrument switched on when somebody suspects a problem is one that is never on when a
    problem appears. A laptop run with no `--log-file` arms to stderr rather than not at all.
    """
    import faulthandler

    try:
        assert run_campaign.arm_stack_dumps("").startswith("stderr")
        assert faulthandler.is_enabled()
        target = str(tmp_path / "deep" / "asd.stacks")
        assert run_campaign.arm_stack_dumps(target).startswith(target)
        assert Path(target).exists(), "the directory is made rather than assumed"
    finally:
        faulthandler.cancel_dump_traceback_later()


def test_no_timer_is_armed_by_default_and_the_signal_is(tmp_path, monkeypatch):
    """**Backlog 176, and it is the whole episode.**

    The repeat timer walks every Python thread's frame chain *while those threads run* --
    `_Py_DumpTracebackThreads(current_tstate=0x0)` is CPython's marker for holding no GIL --
    and over the only two runs that carried it, 111 complete dumps killed one of them. What
    stays armed is the signal, which the watchdog fires on an observed stall.

    **This test is also the `chain=False` guarantee, and it enforces it by surviving.**
    `chain=True` calls the previous disposition after dumping; with no previous handler that is
    `SIG_DFL`, whose default action for `SIGUSR1` is *terminate*. Measured in a child:
    `chain=True` dies `rc=138` and `chain=False` survives. Flip it and this test does not fail,
    it takes the whole pytest process down mid-run -- which is how it was found.
    """
    import faulthandler
    import signal

    monkeypatch.delenv(run_campaign.DUMP_EVERY_ENV, raising=False)
    target = str(tmp_path / "asd.stacks")
    try:
        where = run_campaign.arm_stack_dumps(target)
        assert "on SIGUSR1" in where
        assert "every" not in where, "no periodic dump unless it was asked for"
        # The signal is armed for real: raise it and the frames land in the file.
        signal.raise_signal(signal.SIGUSR1)
        written = Path(target).read_text()
        assert "Current thread" in written or "Thread 0x" in written
    finally:
        faulthandler.cancel_dump_traceback_later()
        run_campaign.disarm_stack_dumps()
        signal.signal(signal.SIGUSR1, signal.SIG_DFL)


def test_the_parser_can_actually_be_built():
    """**The one that cost job 25107803, 29 seconds into a one-hour allocation.**

    Every other test here calls `arm_stack_dumps` directly, and the pre-flight's joint 0 reads
    both files as TEXT and asks whether every flag the launcher passes is *defined*.
    `--stack-dump-interval` was defined, and its `default=` named a constant that had just been
    renamed -- so the parser raised `NameError` while being BUILT, before argparse ever saw
    argv. Neither a direct call nor a text scan can see that; only running it can.

    `--help` is the cheapest argv that exercises every `add_argument` call and every expression
    inside a `default=`. In a child, because importing the campaign pulls `rome`.
    """
    import subprocess
    import sys

    script = Path(run_campaign.__file__)
    done = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=str(script.parent), capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, (done.stderr or done.stdout)[-800:]
    assert "--stack-dump-interval" in done.stdout


def test_the_timer_is_still_available_when_it_is_asked_for(tmp_path, monkeypatch):
    """Made opt-in, not deleted -- the same shape as
    `IMPRESS/agent/scripts/delta_run_campaign.py`'s `IMPRESS_A_DUMP_AFTER_S`. A run whose
    PURPOSE is the periodic sampling can still have it, and pays the measured price knowingly.
    """
    import faulthandler

    monkeypatch.setenv(run_campaign.DUMP_EVERY_ENV, "900")
    target = str(tmp_path / "asd.stacks")
    try:
        assert "every 900s" in run_campaign.arm_stack_dumps(target)
    finally:
        faulthandler.cancel_dump_traceback_later()
        run_campaign.disarm_stack_dumps()


def test_a_late_signal_after_disarm_neither_dumps_nor_kills(tmp_path):
    """**`SIG_IGN`, not `faulthandler.unregister`.**

    The default disposition of `SIGUSR1` is *terminate*. Unregistering would turn a watchdog
    signal arriving during Dragon's teardown into a kill -- backlog 176's own `FAILED 245:0`
    wearing a different hat. This test would not survive that: it raises the signal at itself.
    """
    import faulthandler
    import signal

    target = str(tmp_path / "asd.stacks")
    try:
        run_campaign.arm_stack_dumps(target)
        run_campaign.disarm_stack_dumps()
        before = Path(target).read_text()
        signal.raise_signal(signal.SIGUSR1)  # survives, and writes nothing
        assert Path(target).read_text() == before
    finally:
        faulthandler.cancel_dump_traceback_later()
        signal.signal(signal.SIGUSR1, signal.SIG_DFL)


def test_the_dump_file_is_held_past_the_call_that_opened_it(tmp_path):
    """**The failure mode that would look exactly like success.**

    `faulthandler` keeps the file DESCRIPTOR, not the object. Let the object fall out of scope
    and CPython closes the fd under it: the log still says the instrument is armed, the timer
    still fires, and nothing is ever written -- which is indistinguishable from the silence it
    was installed to measure.
    """
    import faulthandler
    import gc

    target = str(tmp_path / "asd.stacks")
    try:
        run_campaign.arm_stack_dumps(target, 3600)
        gc.collect()
        assert run_campaign._STACK_DUMP is not None
        assert not run_campaign._STACK_DUMP.closed
    finally:
        faulthandler.cancel_dump_traceback_later()


def test_the_instrument_writes_outside_the_run_root():
    """Backlog 166's own measurement is that *the newest file anywhere under the run root is
    `campaign.log` itself*, in all six silent runs. An instrument sampling every 30 s under
    there would destroy the next instance of that measurement while claiming to investigate it.
    """
    for var in ("WATCHDOG_LOG", "STACK_DUMP"):
        line = re.search(rf'^{var}="([^"]+)"', SBATCH, re.M)
        assert line, f"{var} is not set in the job script"
        assert "${CAMPAIGN_DIR}/logs/" in line.group(1), line.group(1)
        assert "${ASD_ROOT}" not in line.group(1), f"{var} writes under the run root"


def test_the_stack_dump_path_is_passed_and_not_merely_defaulted():
    """It would default to `${CAMPAIGN_LOG}.stacks`, which is under `${ASD_ROOT}`."""
    assert re.search(r'--stack-dump\s+"\$\{STACK_DUMP\}"', SBATCH)


def test_the_watchdog_reads_the_driver_pid_from_the_log_and_not_from_the_shell():
    """Under `dragon -s` the shell never holds the driver's pid -- the campaign is launched in
    the FOREGROUND, so there is no `$!` for it at all, and `dragon` is not the process doing the
    logging either way. `LOG_FORMAT` carries `%(process)d` on every line, which is how backlog
    166 identified pids 2940254 and 810388 after the fact.

    The pid is field **four**, because `%(asctime)s` carries a space.
    """
    assert "awk 'NF>=4 {print $4; exit}' \"${CAMPAIGN_LOG}\"" in SBATCH
    assert "%(process)d" in run_campaign.LOG_FORMAT
    # And the campaign really is launched in the foreground, so `$!` is not an option.
    for engine in ("dragon -s run_campaign.py", "python run_campaign.py"):
        launch = next(l for l in SBATCH.splitlines() if engine + ' "${ARGS[@]}"' in l)
        assert not launch.rstrip().endswith("&"), launch


def test_the_watchdog_is_stopped_on_the_timeout_path_too():
    """Five of the six silent runs ended at the wall or at a cancel, so a cleanup that runs only
    after a clean return is a cleanup that never runs on the case being studied."""
    trap = next(l for l in SBATCH.splitlines() if l.startswith("trap "))
    assert "WATCHDOG_PID" in trap
    for signal in ("EXIT", "INT", "TERM"):
        assert signal in trap, f"{signal} is not trapped: {trap}"


# ── the GPU sampler (asteer row 111) ────────────────────────────────────────────────────────


def test_the_gpu_sampler_writes_outside_the_run_root():
    """ROW 166'S MEASUREMENT IS WHAT THIS PROTECTS.

    That row's evidence is that in six silent runs *the newest file anywhere under the run
    root is `campaign.log` itself*. An instrument appending every 10 s under `${ASD_ROOT}`
    would destroy the next instance of that measurement while claiming to investigate a
    different question -- so the sampler goes beside the watchdog and the stacks, in the job's
    own `logs/`, for the reason already written above those two.
    """
    line = [ln for ln in SBATCH.splitlines() if ln.startswith("GPU_SAMPLE=")]
    assert len(line) == 1, "exactly one definition, so there is one place to read it from"
    assert "${CAMPAIGN_DIR}/logs/" in line[0], line[0]
    assert "${ASD_ROOT}" not in line[0] and "${RUN_ROOT}" not in line[0], line[0]


def test_the_sampler_is_stopped_on_every_exit_path():
    """`TIMEOUT` is the path that matters: every shakedown so far has ended at the wall, so a
    sampler reaped only on a clean return is one that leaks on the case being measured."""
    trap = [ln for ln in SBATCH.splitlines() if "NVSMI_PID" in ln and "kill" in ln]
    assert trap, "the trap must reap the sampler"
    assert "EXIT INT TERM" in SBATCH


def test_the_sampling_interval_matches_the_run_row_111_compares_against():
    """Row 111's figures come from the four-arm production run, which sampled every 10 s
    (`IMPRESS/agent/scripts/delta_gpu_run.sh`). A different interval here would produce a
    number that cannot be read against the one the row already carries."""
    assert "--format=csv,noheader -l 10" in SBATCH
    assert "utilization.gpu" in SBATCH, "the utilisation column is the one row 111 reads"
