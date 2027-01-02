"""The campaigns' Delta job scripts, run as Slurm runs them.

Slurm copies a script to its own directory and runs the copy from the folder the
job was submitted from.  `dragon` and `python` are stand-ins here, so this checks
how a script starts its campaign and what the job ends with, not the campaign.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CAMPAIGNS = REPO / "campaigns"
JOBS = ["ddsim_aucam", "hpc_campaign", "impeccable_campaign", "impress_campaign", "rose_campaign"]

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _stub(path: Path, body: str) -> None:
    path.write_text(f"#!/bin/bash\n{body}\n")
    path.chmod(0o755)


def _job(tmp_path: Path, name: str, submit_from: Path, dragon: str, **env: str):
    """A Popen of the job script for campaign ``name``."""
    ve = tmp_path / "ve"
    stubs = ve / "bin"
    stubs.mkdir(parents=True)
    (stubs / "activate").write_text("")
    _stub(stubs / "dragon", f'echo "$@" > "{tmp_path}/dragon.args"\n{dragon}')
    for tool in ("dragon-config", "dragon-cleanup", "dragon-network-config", "module"):
        _stub(stubs / tool, "exit 0")
    # `python run_campaign.py` is the concurrent engine; anything else only prints versions.
    _stub(
        stubs / "python",
        f'case "$1" in *.py) echo "$@" > "{tmp_path}/python.args"; exit 7;; esac',
    )
    spool = tmp_path / "spool"
    spool.mkdir()
    script = shutil.copy(CAMPAIGNS / name / "delta_sbatch.sh", spool / "slurm_script")
    return subprocess.Popen(
        ["bash", script],
        cwd=submit_from,
        env={
            "PATH": f"{stubs}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "SLURM_JOB_ID": "1",
            "SLURM_NNODES": "1",
            "SLURM_SUBMIT_DIR": str(submit_from),
            "WORK_DIR": str(tmp_path),
            "CM_DIR": str(REPO),
            "VE": str(ve),
            "ROSE_VENV": str(ve),
            "IMPECCABLE_VENV": str(ve),
            "IMPRESS_SPEC": "spec.yaml",
            "FOUNDRY_SIF_PATH": str(tmp_path / "foundry.sif"),
            "TELEMETRY_DIR": str(tmp_path / "tel"),
            **env,
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


@pytest.mark.parametrize("name", JOBS)
def test_job_starts_dragon_and_ends_with_the_campaigns_exit_code(tmp_path, name) -> None:
    job = _job(tmp_path, name, CAMPAIGNS / name, "exit 7")
    out, _ = job.communicate(timeout=30)
    assert job.returncode == 7, out
    args = (tmp_path / "dragon.args").read_text().split()
    assert args[:2] == ["-s", "run_campaign.py"]
    assert args[args.index("--engine") + 1] == "dragon"


@pytest.mark.parametrize(("written", "expected"), [("0", 0), ("1", 1), (None, 1)])
def test_two_node_job_ends_with_the_campaigns_exit_code(tmp_path, written, expected) -> None:
    """`dragon` on several nodes exits with 0 whatever the program returned."""
    write = f'echo {written} > "${{@: -1}}"' if written else ":"
    job = _job(
        tmp_path, "hpc_campaign", CAMPAIGNS / "hpc_campaign", f"{write}\nexit 0", SLURM_NNODES="2"
    )
    out, _ = job.communicate(timeout=30)
    assert job.returncode == expected, out
    args = (tmp_path / "dragon.args").read_text().split()
    assert args[args.index("-w") + 1] == "ssh"
    assert args[-2:] == ["--exit-code-file", str(tmp_path / "tel" / "exit_code")]


@pytest.mark.parametrize("name", ["ddsim_aucam", "hpc_campaign", "impress_campaign"])
def test_job_with_the_concurrent_engine(tmp_path, name) -> None:
    job = _job(tmp_path, name, CAMPAIGNS / name, "exit 0", ENGINE="concurrent")
    out, _ = job.communicate(timeout=30)
    assert job.returncode == 7, out
    args = (tmp_path / "python.args").read_text().split()
    assert args[args.index("--engine") + 1] == "concurrent"


@pytest.mark.parametrize("name", ["impeccable_campaign", "rose_campaign"])
def test_runs_are_kept_under_the_work_dir(tmp_path, name) -> None:
    """Also with $SCRATCH set, which has a quota of its own."""
    job = _job(tmp_path, name, CAMPAIGNS / name, "exit 0", SCRATCH=str(tmp_path / "scratch"))
    out, _ = job.communicate(timeout=30)
    assert job.returncode == 0, out
    made = [d.name for d in tmp_path.iterdir() if d.is_dir()]
    assert name.replace("_", "-") in made and "scratch" not in made


@pytest.mark.parametrize("name", ["impeccable_campaign", "rose_campaign"])
def test_no_environment_is_made_with_a_python_too_old_for_aucam(tmp_path, name) -> None:
    stubs = tmp_path / "bin"
    stubs.mkdir()
    _stub(stubs / "module", f'echo "$@" >> "{tmp_path}/modules"')
    # As /usr/bin/python3 on Delta: the version check fails.
    _stub(
        stubs / "python3",
        f'case "$1" in -c) exit 1;; --version) echo Python 3.9.21;; '
        f'*) echo "$@" > "{tmp_path}/made";; esac',
    )
    done = subprocess.run(
        ["bash", "-c", "source ./delta_env_setup.sh"],
        cwd=CAMPAIGNS / name,
        env={
            "PATH": f"{stubs}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "WORK_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode != 0 and "3.11" in done.stderr and "3.9.21" in done.stderr
    assert not (tmp_path / "made").exists()
    assert "load python/3." in (tmp_path / "modules").read_text()


@pytest.mark.parametrize("name", ["impeccable_campaign", "rose_campaign"])
def test_a_job_without_a_work_dir_says_so(tmp_path, name) -> None:
    job = _job(tmp_path, name, CAMPAIGNS / name, "exit 0", WORK_DIR="")
    out, _ = job.communicate(timeout=30)
    assert job.returncode != 0 and "set WORK_DIR" in out


@pytest.mark.skipif(shutil.which("pkill") is None, reason="needs pkill")
@pytest.mark.parametrize("name", ["impeccable_campaign", "rose_campaign"])
def test_sigterm_reaches_the_campaign(tmp_path, name) -> None:
    # As under Dragon: the campaign is a child of the launcher, which does not
    # pass the signal on.
    campaign = tmp_path / "campaign.sh"
    campaign.write_text(
        f'trap "echo stopped > {tmp_path}/stopped; exit 0" TERM\n'
        f"touch {tmp_path}/up\nwhile :; do sleep 0.1; done\n"
    )
    job = _job(tmp_path, name, CAMPAIGNS / name, f'bash {campaign} "$2" & wait $!; exit $?')
    deadline = time.time() + 20
    while not (tmp_path / "up").exists() and time.time() < deadline:
        time.sleep(0.05)
    job.send_signal(signal.SIGTERM)
    out, _ = job.communicate(timeout=20)
    assert (tmp_path / "stopped").exists(), out
    assert job.returncode == 0, out


@pytest.mark.parametrize("name", ["impeccable_campaign", "rose_campaign"])
def test_job_submitted_from_another_folder_says_so(tmp_path, name) -> None:
    job = _job(tmp_path, name, REPO, "exit 0")
    out, _ = job.communicate(timeout=30)
    assert job.returncode == 1
    assert f"submit this job from campaigns/{name}" in out
