"""A Dragon worker is a fresh interpreter, so `sys.path` cannot reach it and `$PYTHONPATH` must.

**What these guard, in one sentence**: the stream task's `StreamConfig` carries `load_func` and
`process_func` as module-level functions, which cloudpickle sends BY REFERENCE, so the worker
that unpickles it has to `import examples.impress.small_molecule_binding.streams` -- and bare
`run_asd_surrogates_rome`, for `load_kwargs["build"]` -- before any of the body runs.

Three jobs died there (`24974004`, `24981542`, `24988747`) and only the third said so, because
the reason sat on a future nobody read. The driver could import both the whole time: a worker is
`sys.executable -c ...` with no fork (`dragon/native/process.py:454-464`), so an in-memory
`sys.path` never crossed.

**The subprocess tests are the point, not decoration.** An in-process `import` passes on a tree
where every worker fails -- this test module itself puts the example on `sys.path` to import
`workflows` at all. Only a child that gets `os.environ` and nothing else is asking the question
a worker asks.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import workflows  # noqa: E402

ROME = Path(__file__).resolve().parents[2] / "ROME"
EXAMPLE = ROME / "examples" / "impress" / "small_molecule_binding"

#: Exactly what the worker imports, and why each one. Kept here as the single list so a test
#: cannot drift from the probe's `_WORKER_IMPORTS`.
WORKER_IMPORTS = ("examples.impress.small_molecule_binding.streams", "run_asd_surrogates_rome")

needs_rome = pytest.mark.skipif(not EXAMPLE.is_dir(),
                                reason="ROME's example is not a sibling of this checkout")


@pytest.fixture
def clean_env(monkeypatch):
    """No ambient `$PYTHONPATH`, because the fix must not depend on a sourced shell."""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("ASD_ROME_ROOT", raising=False)
    monkeypatch.delenv("ROME_DIR", raising=False)
    return monkeypatch


# ───────────────────────────── the environment the worker inherits ──────────────────────────


@needs_rome
def test_both_entries_reach_pythonpath_and_only_one_was_ever_in_the_traceback(clean_env):
    """BOTH, and this is the test that stops the next run buying the next ModuleNotFoundError.

    Job 24988747 reported `examples.impress` and nothing else, because unpickling stops at the
    first missing name. The same pickle also carries `build=preorg_build`, whose `__module__`
    is the BARE `run_asd_surrogates_rome` -- so a fix that exported only ROME's root would have
    produced an identical-looking failure on the next allocation.
    """
    workflows.rome_example_dir(str(ROME))
    entries = os.environ["PYTHONPATH"].split(os.pathsep)
    assert str(ROME) in entries, "the checkout root resolves examples.impress...streams"
    assert str(EXAMPLE) in entries, "the example dir resolves bare run_asd_surrogates_rome"


@needs_rome
def test_calling_it_twice_does_not_grow_the_variable(clean_env):
    """It is called from `main()` AND from the surrogate body; both must be safe.

    A `$PYTHONPATH` that doubles on every call is still correct and is unreadable in a log,
    which is its own kind of defect in a project whose rule is to read what a job produced.
    """
    workflows.rome_example_dir(str(ROME))
    once = os.environ["PYTHONPATH"]
    workflows.rome_example_dir(str(ROME))
    workflows.rome_example_dir(str(ROME))
    assert os.environ["PYTHONPATH"] == once


@needs_rome
def test_an_existing_pythonpath_is_kept(clean_env):
    """Delta's VE and `delta_env_setup.sh` may both have put something there first."""
    clean_env.setenv("PYTHONPATH", f"/somewhere/else{os.pathsep}/another/place")
    workflows.rome_example_dir(str(ROME))
    entries = os.environ["PYTHONPATH"].split(os.pathsep)
    assert "/somewhere/else" in entries and "/another/place" in entries
    assert entries.index(str(ROME)) < entries.index("/somewhere/else"), "ours must win"


def test_the_helper_reads_rome_dir(clean_env, tmp_path):
    """`delta_env_setup.sh` has always exported ROME_DIR and this never read it.

    It read `$ASD_ROME_ROOT`, which NOTHING in any of the five checkouts exports -- so the
    variable the environment sets and the variable the code consults were different variables.
    """
    example = tmp_path / "examples" / "impress" / "small_molecule_binding"
    example.mkdir(parents=True)
    clean_env.setenv("ROME_DIR", str(tmp_path))
    assert workflows.rome_example_dir() == str(example)


def test_a_missing_example_names_every_place_it_looked(clean_env, monkeypatch, tmp_path):
    """The refusal is the diagnostic, so it must list the candidates and the variables."""
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    monkeypatch.setattr(workflows, "__file__", str(tmp_path / "a" / "b" / "c" / "workflows.py"))
    with pytest.raises(FileNotFoundError) as exc:
        workflows.rome_example_dir()
    assert "ROME_DIR" in str(exc.value) and "WORK_DIR" in str(exc.value)


# ───────────────────────────── the question only a child can answer ─────────────────────────


@needs_rome
def test_a_cold_child_imports_what_the_stream_pickles_by_reference(clean_env):
    """Criterion 1. The whole episode, in the only process that can fail at it.

    `cwd` is a scratch directory on purpose: a child started inside the example directory
    would import `run_asd_surrogates_rome` from `''` and pass without the fix.
    """
    workflows.rome_example_dir(str(ROME))
    code = "; ".join(f"import {name}" for name in WORKER_IMPORTS)
    done = subprocess.run([sys.executable, "-c", code], env=dict(os.environ),
                          cwd=tempfile.gettempdir(), capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, (
        f"a worker could not import what the stream was pickled against: {done.stderr[-800:]}"
    )


@needs_rome
def test_without_the_export_that_child_fails_exactly_as_the_job_did(clean_env):
    """The negative half. Without this, the test above could be passing for another reason.

    Reproduces job 24988747's own line -- `ModuleNotFoundError: No module named
    'examples.impress'` -- by giving the child the environment the driver had BEFORE the fix:
    `sys.path` mutated in the parent, nothing in `$PYTHONPATH`.
    """
    code = "; ".join(f"import {name}" for name in WORKER_IMPORTS)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run([sys.executable, "-c", code], env=env,
                          cwd=tempfile.gettempdir(), capture_output=True, text=True, timeout=180)
    assert done.returncode != 0, "the child imported it with no PYTHONPATH; this test is blind"
    assert "No module named" in done.stderr


# ───────────────────────────── the ordering, which is the subtle half ───────────────────────


def test_the_path_is_set_before_the_backend_is_built():
    """Criterion 6, and the reason the obvious fix does not work.

    Every link of Dragon's chain snapshots `os.environ` AT CREATION -- the Batch managers from
    the driver's environ when `Batch()` is constructed, the pool workers from the manager's --
    so a `$PYTHONPATH` set after `backends(...)` reaches nothing. Read as source because
    importing `run_campaign` pulls the engine.
    """
    source = (ASD / "run_campaign.py").read_text()
    body = source.split("async def main(", 1)[1]
    call = body.index("rome_example_dir(")
    backend = body.index("await backends(")
    assert call < backend, (
        "rome_example_dir must be called BEFORE the execution backend is constructed, or the "
        "exported PYTHONPATH reaches no Dragon worker"
    )


def test_the_launcher_exports_it_too():
    """Criterion 7. `run_campaign.py` covers any launcher; this covers `dragon` itself."""
    setup = (ASD / "delta_env_setup.sh").read_text()
    assert re.search(r"^export PYTHONPATH=", setup, re.M), "PYTHONPATH is not exported"
    line = next(ln for ln in setup.splitlines() if ln.startswith("export PYTHONPATH="))
    assert "${ROME_DIR}" in line
    assert "examples/impress/small_molecule_binding" in line, "the second entry is missing"
    assert "${PYTHONPATH:+" in line, "an existing PYTHONPATH must be preserved, not replaced"


def test_the_launcher_still_parses():
    """A shell file is only guarded by tests if something runs `bash -n` over it."""
    done = subprocess.run(["bash", "-n", str(ASD / "delta_env_setup.sh")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
