#!/bin/bash
# Create and configure the asd_campaign VE on Delta HPC.
#
# Run once to create the VE:
#   export WORK_DIR=<your_work_dir>
#   bash campaigns/asd_campaign/delta_env_setup.sh
#
# Sourced by delta_sbatch.sh to set path variables and activate (no creation).
# Any path can be overridden by exporting it first.
#
# FIVE repos are required under WORK_DIR (clone if missing), EACH ON ITS OWN
# BRANCH. A fresh `git clone` lands on the default branch, and three of these
# five keep all of the ASD work somewhere else -- so a VE built straight after
# cloning installs code that has never heard of this project, and fails later,
# far from the cause. This script checks the directories exist; it does not and
# cannot know which branch you meant, so check them yourself:
#
#   campaign_manager — AuCaM (this repo)                  asd_campaign
#   IMPRESS          — the design and label campaigns     asd-steering
#   ROME             — the fine-tuning half               asd-surrogates
#   autoagent_steered_diffusion — `asteer`, the contracts main
#   interface-targeting — `itgt`, Model A's train wrapper  main
#
#   for r in campaign_manager IMPRESS ROME \
#            autoagent_steered_diffusion interface-targeting; do
#     printf "%-30s %s\n" "$r" "$(git -C "${WORK_DIR}/$r" branch --show-current)"
#   done
#
# It was four until 2026-11-22. The fifth is not optional for the ASD
# surrogates: ROME's `examples/impress/small_molecule_binding` Model A wrapper
# imports `itgt.common.nn.batch`, `itgt.common.scoring.base`,
# `itgt.method2_hotspots.data` and `.train`. Every heavy import in those
# wrappers is function-local, so a missing `itgt` is invisible until a training
# task is already running on a GPU node.
#
# asteer declares no dependencies, so installing it costs nothing but the path.
# It and itgt are installed from a path rather than pinned to a commit for now;
# the pin waits on those repos being reachable from CI.
#
# WHICH MIDDLEWARE THIS VE RUNS. ~~By default, whatever the editables above
# resolve, which is the released line (radical.asyncflow 0.7.0, rhapsody-py
# 0.7.0).~~ **PINNED TO 0.8.0 ON 2026-12-09** by an explicit install of
# `radical.asyncflow==${ASYNCFLOW_VERSION}` and
# `rhapsody-py[dragon,telemetry]==${RHAPSODY_VERSION}` -- see the pin below and
# asteer backlog 171. "Whatever the editables resolve" meant the version was
# decided by whoever last built the VE, and the VE in place since 2026-11-24
# holds two unmerged branches that both call themselves 0.7.0.
#
# Export ASYNCFLOW_REF and/or RHAPSODY_REF to install a git ref over the top
# instead, which is now the ESCAPE HATCH for measuring an unmerged branch
# rather than the way the VE is normally built:
#
#   export ASYNCFLOW_REF=feature/policy-resource   # ResourcePolicy, Pool, NodeShape
#   export RHAPSODY_REF=feature/dragon-placement   # _placement_policy on the Dragon backend
#
# Those two branches are where per-task placement exists at all: the released
# 0.7.0 has no `policies` module and no `policy` keyword on
# `WorkflowEngine.create`, so a runner asking for a ResourcePolicy against it
# gets neither. EII.6 sets both; nothing else should need to.
#
# A REF CANNOT BE TOLD FROM THE RELEASE BY ITS VERSION. Both branches declare
# version 0.7.0 -- the same string as the release -- so `rhapsody.__version__`
# prints 0.7.0 either way and a check on it passes on both answers. What
# differs is `direct_url.json`, which pip writes only for a VCS install, and
# that is what the verification block below reads.
#
# The VE is built once: this script exits early when it already exists, so
# changing a ref means removing ${VE} and re-running.
#
# THE MD LABEL STACK (group K). `impress_a.md` is the md_label protocol:
# apo + holo OpenMM, a seeded replicate ensemble, and MM/GBSA over the frames.
# It imports openmm and mdtraj, both of which come from PyPI and are installed
# below. What does NOT come from PyPI is AmberTools, and the protocol cannot
# build a system without it -- see the next paragraph.
#
# TLEAP IS REQUIRED AND IS NOT INSTALLABLE HERE. K2 builds both legs with
# tleap and K5 builds three dry topologies with it; `antechamber` and
# `parmchk2` are K1's and have already run, because ALR is typed ONCE into a
# committed artifact (IMPRESS/agent/campaigns/data/alr/md/). So what an
# allocation needs is tleap, from one of three places, in this order of
# preference:
#
#   1. an AmberTools module on the cluster  -> export AMBERHOME and the
#      protocol finds `${AMBERHOME}/bin/tleap` without any PATH change;
#   2. a conda-forge `ambertools` environment, with its bin/ on PATH;
#   3. a user build under ${WORK_DIR}.
#
# ON DELTA IT IS 2 (measured 2026-11-24, asteer row 82). There is no Amber
# module (`module avail`/`spider`/`keyword amber` all empty) and no user build.
# The env is built once, outside this VE, per ambermd.org/GetAmber.php:
#
#   module load miniforge3-python
#   conda create --prefix ${WORK_DIR}/ve/AmberTools26 --override-channels \
#       -c conda-forge --strict-channel-priority \
#       python=3.12 'dacase::ambertools-dac=26'
#
# and this script defaults AMBERHOME to it when `bin/tleap` is there. EXPORT
# AMBERHOME; DO NOT SOURCE ITS amber.sh. That script also prepends the env's
# python3.12 site-packages to PYTHONPATH, which this 3.13 VE would then import
# from. tleap needs AMBERHOME and nothing else (verified with PATH=/usr/bin:/bin).
#
# This script still does not guess a module name, and reports where tleap
# resolved from, or MISSING. A guessed `module load amber` that failed would
# print an error and carry on, which is how a setup script lies.
#
# pdbfixer is deliberately NOT installed. The K6 plan listed it, and nothing in
# `impress_a.md` imports it: tleap's `loadpdb` adds hydrogens and refuses a
# residue with missing heavy atoms rather than repairing it. If a design
# complex ever needs repair, that is a change in K2's builder and a line here,
# in that order -- not a package installed against a future.
#
# ROME is installed with --no-deps by default: the prototype trains with
# ROME's DummyTrainer, which needs only numpy/asyncflow/Dragon (already here),
# while ROME's declared dependencies pull torch, transformers, trl, peft,
# pandas and pyarrow — gigabytes for a round that sleeps. Export ROME_FULL=1
# when switching to a real trainer.

: "${WORK_DIR:?WORK_DIR must be set}"

VE="${VE:-${WORK_DIR}/ve/asd_campaign}"
CM_DIR="${CM_DIR:-${WORK_DIR}/campaign_manager}"
IMPRESS_DIR="${IMPRESS_DIR:-${WORK_DIR}/IMPRESS}"
ROME_DIR="${ROME_DIR:-${WORK_DIR}/ROME}"
ASTEER_DIR="${ASTEER_DIR:-${WORK_DIR}/autoagent_steered_diffusion}"
ITGT_DIR="${ITGT_DIR:-${WORK_DIR}/interface-targeting}"
export VE CM_DIR IMPRESS_DIR ROME_DIR ASTEER_DIR ITGT_DIR

# ROME'S EXAMPLE, FOR THE DRAGON WORKERS THAT UNPICKLE THE SURROGATE STREAM.
# Exported rather than merely set, for the same reason AMBERHOME is below: the
# process that needs it inherits this environment rather than sourcing this file.
#
# A Dragon worker is a brand-new interpreter, not a fork, so the campaign's own
# `sys.path` cannot reach it -- and the stream task's `StreamConfig` carries
# `load_func`/`process_func` as module-level functions, which cloudpickle sends by
# REFERENCE. The worker therefore imports them by name at unpickle time, and died
# doing so in jobs 24974004, 24981542 and 24988747 (asteer item 148). PYTHONPATH is
# the channel that survives: Dragon copies os.environ at every process-creation link,
# and PYTHONPATH is one of six variables it forwards across its ssh hop.
#
# BOTH entries are required and the failure only ever named the first. The checkout
# root resolves `examples.impress.small_molecule_binding.streams`; the example
# directory resolves bare `run_asd_surrogates_rome`, which the same pickle needs for
# its `build=`. `run_campaign.py` sets the same two from Python, for launchers that
# never source this file; this line makes it true before `dragon` starts at all.
export PYTHONPATH="${ROME_DIR}:${ROME_DIR}/examples/impress/small_molecule_binding${PYTHONPATH:+:${PYTHONPATH}}"

# A REF is the escape hatch for measuring an unmerged branch, and it stays EMPTY by default:
# a ref installs over `git+https` (`:415`-`:423`), and recommendation A is to take the
# RELEASES, not a tag. What is pinned instead is the VERSION, just below.
ASYNCFLOW_REF="${ASYNCFLOW_REF:-}"
RHAPSODY_REF="${RHAPSODY_REF:-}"
# PINNED TO 0.8.0, 2026-12-09 (asteer backlog 171, the user's decision; recommendation A of
# asteer plans/2026-12-07-dependency-drift-episode.md).
#
# UNPINNED WAS THE DEFECT, not the default. `:246`-`:247` exit early when the VE exists, so
# the VE standing today was built on 2026-11-24 with both REFs set to feature branches and
# has been skipped ever since: it holds `feature/policy-resource@70d61e73` and
# `feature/dragon-placement@546402c7`, BOTH DECLARING 0.7.0, the release's own number. With
# nothing pinned and 0.8.0 on the index, the next rebuild would have taken this move WITHOUT
# ANYONE DECIDING IT. A version in this file makes a rebuild reproducible and puts the
# decision in a diff somebody can review.
#
# BOTH 0.8.0 ARE PUBLISHED AND THE INDEX IS REACHABLE FROM A LOGIN NODE -- measured
# 2026-12-09, `pip index versions`, which is the question the evaluation left open as
# "cannot be [checked] from here". pip also reported `INSTALLED: 0.7.0` for both, which is
# the branches' lying version string confirming itself.
#
# The A/B that justifies the move: jobs `25086905` and `25087798` -- 14/14 in-process checks
# on BOTH columns, two of four suites identical by name, and the two single-test differences
# shown by repetition (5/5 against 0/5) to be node variance rather than the release. WHAT IT
# COSTS is the middleware policy layer, which no release carries and which nothing in the
# five checkouts uses: `grep` finds no runtime writer of `task["placement"]`.
ASYNCFLOW_VERSION="${ASYNCFLOW_VERSION:-0.8.0}"
RHAPSODY_VERSION="${RHAPSODY_VERSION:-0.8.0}"
ASYNCFLOW_URL="${ASYNCFLOW_URL:-https://github.com/radical-cybertools/radical.asyncflow}"
RHAPSODY_URL="${RHAPSODY_URL:-https://github.com/radical-cybertools/rhapsody}"
export ASYNCFLOW_REF RHAPSODY_REF ASYNCFLOW_URL RHAPSODY_URL
export ASYNCFLOW_VERSION RHAPSODY_VERSION

# AmberTools, for the MD label protocol's build step. Exported rather than
# merely set: `impress_a.md.system._run_tleap` reads AMBERHOME before falling
# back to PATH, and md_label runs inside a task that inherits this environment
# rather than sourcing this file. Defaults to the conda env the header names,
# but only when its tleap exists: otherwise empty, which is honest -- the
# protocol then looks on PATH and refuses by name if it finds nothing.
AMBERTOOLS_ENV="${AMBERTOOLS_ENV:-${WORK_DIR}/ve/AmberTools26}"
if [ -z "${AMBERHOME:-}" ] && [ -x "${AMBERTOOLS_ENV}/bin/tleap" ]; then
    AMBERHOME="${AMBERTOOLS_ENV}"
fi
AMBERHOME="${AMBERHOME:-}"
export AMBERHOME

# Boltz, for `boltz_predict`.  It is EXECUTED and never imported: the tool runs
# `boltz predict ...` through `run_cmd` and preflight only does `shutil.which("boltz")`
# (`boltz_agents.py:157`, `cli/__init__.py:1083`).  So it does not need to be importable
# by this 3.13 VE -- which is just as well, because `boltz 2.2.1` declares
# `requires_python: <3.13` and pins `numpy<2.0` and `scipy==1.13.1`, and this VE has
# numpy 2.5.5 and scipy 1.18.1.  Trying to install it here fails building scipy from
# source, which is the symptom rather than the cause.
#
# `${WORK_DIR}/ve/small_mol` (Python 3.12.12) has boltz 2.2.1 with a shebang pointing at
# its own interpreter, so it runs self-contained -- verified under
# `env -i PATH=/usr/bin:/bin`.
#
# A SYMLINK IN A DIRECTORY OF ITS OWN, not that venv's `bin/` appended to PATH: that
# directory also holds a `python`, and a second interpreter anywhere on a campaign's PATH
# is the kind of thing that gets discovered three hours into an allocation.  One name is
# exposed, and it is the one the tool asks for.
BOLTZ_BIN="${BOLTZ_BIN:-${WORK_DIR}/ve/small_mol/bin/boltz}"
if ! command -v boltz >/dev/null 2>&1 && [ -x "${BOLTZ_BIN}" ]; then
    BOLTZ_SHIM_DIR="${WORK_DIR}/ve/shims"
    mkdir -p "${BOLTZ_SHIM_DIR}"
    ln -sfn "${BOLTZ_BIN}" "${BOLTZ_SHIM_DIR}/boltz"
    export PATH="${PATH}:${BOLTZ_SHIM_DIR}"
fi

# mpi4py needs libmpi.so at runtime; Cray MPICH sets MPICH_DIR but not LD_LIBRARY_PATH.
if [ -n "${MPICH_DIR:-}" ]; then
    export LD_LIBRARY_PATH="${MPICH_DIR}/lib:${LD_LIBRARY_PATH:-}"
fi

# Prevent OpenBLAS/OMP from spawning a thread per core in every task.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "VE          : ${VE}"
echo "CM_DIR      : ${CM_DIR}"
echo "IMPRESS_DIR : ${IMPRESS_DIR}"
echo "ROME_DIR    : ${ROME_DIR}"
echo "ASTEER_DIR  : ${ASTEER_DIR}"
echo "ITGT_DIR    : ${ITGT_DIR}"
echo "AMBERHOME   : ${AMBERHOME:-<unset: tleap must be on PATH>}"
# ~~echo "ASYNCFLOW   : ${ASYNCFLOW_REF:-<released>}"~~
# ~~echo "RHAPSODY    : ${RHAPSODY_REF:-<released>}"~~
# DELETED 2026-12-09 (asteer backlog 171's first half). These two lines reported WHAT WAS
# EXPORTED THIS RUN, not what the VE holds, and said `<released>` while the VE held two
# feature branches -- job `25086905`'s log prints exactly that, sourcing this file. The
# truthful lines already exist: `asd_middleware_origin` below reads `direct_url.json`, and
# `:413`-`:414` here and `delta_sbatch.sh:242`-`:244` call it. So the log was carrying a lie
# and the truth side by side, and the lie was the one at the top. What a rebuild WOULD
# install is now the pin above, visible in this file rather than in an exported variable.
echo "ASYNCFLOW   : ${ASYNCFLOW_REF:-==${ASYNCFLOW_VERSION}} <- what a REBUILD would install,"
echo "RHAPSODY    : ${RHAPSODY_REF:-==${RHAPSODY_VERSION}} <- NOT what this VE holds; for that"
echo "              read the 'asyncflow :' / 'rhapsody :' lines, which read direct_url.json"

# What a distribution was installed FROM, not just which version it calls
# itself. Defined above the sourced-return below so delta_sbatch.sh gets it by
# sourcing this file -- one implementation, two callers, because the job log is
# where a run records which middleware it actually had.
asd_middleware_origin() {
    python - "$1" <<'ASD_ORIGIN_PY'
import importlib.metadata as md
import json
import sys

dist = sys.argv[1]
try:
    version = md.version(dist)
except md.PackageNotFoundError:
    print("MISSING")
    raise SystemExit(0)
# pip writes direct_url.json only for a VCS or path install. Its absence is the
# only reliable sign of a PyPI release here, because both placement branches
# declare the release's own version number.
raw = md.distribution(dist).read_text("direct_url.json")
if not raw:
    print(f"{version} (released)")
    raise SystemExit(0)
info = json.loads(raw)
vcs = info.get("vcs_info") or {}
ref = vcs.get("requested_revision") or ""
commit = (vcs.get("commit_id") or "")[:12]
where = info.get("url", "?")
if info.get("dir_info") is not None:
    print(f"{version} (editable {where})")
else:
    print(f"{version} from {where}@{ref or commit or '?'}" + (f" ({commit})" if ref and commit else ""))
ASD_ORIGIN_PY
}

# Sourced: activate and return.  Executed: fall through and build the VE.
[[ "${BASH_SOURCE[0]}" != "${0}" ]] && source "${VE}/bin/activate" && return 0

if [ -d "${VE}" ]; then
    echo "VE already exists — skipping creation."
    exit 0
fi

for dir in "${CM_DIR}" "${IMPRESS_DIR}" "${ROME_DIR}" "${ASTEER_DIR}" "${ITGT_DIR}"; do
    if [ ! -d "${dir}" ]; then
        echo "ERROR: not found: ${dir} — clone it under ${WORK_DIR} first."
        exit 1
    fi
done

echo ""
echo "Creating VE at ${VE} ..."
module load python/3.13.5-gcc13.3.1
# --copies so ${VE}/bin/python is a real binary Dragon can execute.
python3 -m venv --copies "${VE}"
source "${VE}/bin/activate"

pip install --upgrade pip --quiet
pip install --quiet -e "${CM_DIR}[dragon,telemetry]"
# NOT `[aucam]`. That extra is a direct git URL pinned to a commit
# (IMPRESS/agent/pyproject.toml), and a direct-URL requirement differs from the
# local editable's direct_url, so pip replaces the AuCaM installed on the line
# above with a GitHub copy. It costs nothing today -- the pin is an ancestor of
# this branch and its src/ is identical -- but the campaign would then be
# running a distribution nobody is editing, and the day src/aucam diverges
# nothing would say so.
pip install --quiet -e "${IMPRESS_DIR}/agent[dragon,telemetry]"
pip install --quiet -e "${ASTEER_DIR}"

# itgt: Model A's train wrapper imports it. '[ml]' adds torch and
# scikit-learn; the two halves of the extra fail independently, so fall back to
# the bare install rather than leaving itgt uninstalled. Same shape as
# ROME's own examples/impress_r/delta_env_setup.sh.
pip install --quiet -e "${ITGT_DIR}[ml]" || pip install --quiet -e "${ITGT_DIR}"

# The MD label protocol (group K). openmm is the engine and mdtraj reads the
# trajectories back; both are what `impress_a.md` imports, and neither is
# declared by IMPRESS because the protocol is a toolkit rather than a library
# dependency -- which is exactly why this script has to. Versions proved
# locally on 2026-11-23: openmm 8.6.1, mdtraj 1.11.2.
#
# THE [cuda13] EXTRA IS LOAD-BEARING. PyPI's bare `openmm` wheel ships the
# Reference, CPU and OpenCL platforms only; CUDA is a separate wheel
# (OpenMM-CUDA-13) that only the extra pulls. Measured 2026-11-24, job
# 24502845 on an A100 node: the bare install listed `Reference, CPU, OpenCL`,
# and the protocol runs on `CUDA` in a job. cuda13 rather than cuda12 because
# the torch that itgt[ml] installs above already uses the CUDA 13 runtime
# wheels, so both share one set of nvidia libraries.
pip install --quiet "openmm[cuda13]" mdtraj

# botorch: Model C's GP is botorch's SingleTaskGP. ROME declares neither it nor
# itgt, because the surrogates are an example rather than a library dependency
# -- which is exactly why this script has to.
pip install --quiet botorch

# pymbar: the free-energy estimator `abfe_label` runs over its lambda windows
# (the user's decision, 2026-12-16, S4). PINNED, beside ASYNCFLOW_VERSION and
# RHAPSODY_VERSION above and for the same reason: a rebuild must be
# reproducible and the decision must be in the diff rather than in whatever
# the index happened to serve.
#
# WHY A PIN AND NOT AN IN-REPO UWHAM: a second implementation of MBAR would be
# a second answer to compare against the first, and the dependency cost does
# not survive measurement. Checked against the live VE before taking it --
# `pip install --dry-run` resolves 4.0.3 pulling exactly ONE new package,
# `numexpr`; numpy and scipy are already installed and satisfy it, and
# jax/jaxlib are an extra that is NOT pulled.
#
# CON-4 is untouched: `asteer` still declares no runtime dependencies. This is
# IMPRESS's dependency, and IMPRESS already imports numpy, scipy and OpenMM.
#
# The version is read back from the package at run time, never copied from
# here: `abfe.estimate._pymbar_version` records what actually loaded, so this
# pin and the live VE cannot silently disagree (criterion D-4).
PYMBAR_VERSION="${PYMBAR_VERSION:-4.0.3}"
export PYMBAR_VERSION
pip install --quiet "pymbar==${PYMBAR_VERSION}"

# pytest-asyncio, so this VE can run the suites it is the interpreter for.
#
# `impress-a` declares it under the `dev` extra and this script installs
# `[dragon,telemetry]`, so it was absent -- and `pyproject.toml` sets
# `asyncio_mode = "auto"`, which without the plugin turns every `async def` test
# into a failure reading "async def functions are not natively supported". On
# 2026-11-28 that was 31 of them in `tests/test_real_toolkits.py` alone: a third
# of the file unrunnable, and unrunnable in the way most likely to be read as
# "these tests are broken" rather than "this venv cannot run them".
#
# Just the plugin rather than the whole `dev` extra: ruff, httpx and cloudpickle
# are not what a Delta allocation is for, and a test dependency that earns its
# place here is one that decides whether a change can be checked at all.
pip install --quiet pytest-asyncio

# openai, which `impress-a` declares under its `oracle` extra -- the live client
# for every arm that has a reasoner.  Absent for the same reason pytest-asyncio
# was: this script installs [dragon,telemetry].
#
# The failure was loud rather than quiet, and that is worth recording because the
# opposite was the real risk: `--model B` with no profile falls back to
# `RehearsalOracle`, so a missing client could have produced a clean, plausible,
# entirely fake campaign.  It raised instead, naming the extra
# (`policy/llm.py:266`).  H2's probe exists to catch exactly that class of thing,
# and here the code caught it first.
pip install --quiet "openai>=1.40"

# ── The real design chain's own dependencies ─────────────────────────────────
#
# Everything above this line serves the mock chain and the MD labels. These four
# are what `delta-small-molecule*.yaml` needs, and without them
# `impress-a preflight` fails on the real chain while passing on the mock one --
# which is how M2 could be green on 2026-11-27 with none of them installed.
#
# PyRosetta is NOT on PyPI. It ships as a ~1.7 GB wheel from Rosetta Commons,
# one per interpreter version, and `pyrosetta-installer` exists to find the
# right one. It is installed here rather than through that installer because
# the installer also runs a bare `pip install numpy` as its last act, and this
# VE's numpy is pinned by everything else in it.
#
# IT MUST BE IN *THIS* VE AND NOT MERELY ON THE BOX. The Rosetta tools run a
# generated worker script in a fresh interpreter, and that interpreter is
# `sys.executable` (`rosetta_agents.py:287,301`) -- the campaign's own. The
# copies in ve/impress_a and ve/small_mol are Python 3.12 and cannot serve it.
#
# A cp313 wheel exists (verified 2026-11-27: pyrosetta 2026.48, 1.67 GB, built
# 2026-11-20) and its only dependency is an unpinned numpy, so it installs into
# this VE without moving anything. Boltz is the opposite case and is handled by
# the shim near the top of this file -- see there.
PYROSETTA_WHEEL_BASE="${PYROSETTA_WHEEL_BASE:-https://west.rosettacommons.org/pyrosetta/release/release}"
PYROSETTA_WHEEL_DIR="PyRosetta4.Release.python$(python -c 'import sys;print(f"{sys.version_info.major}{sys.version_info.minor}")').ubuntu.wheel"
if python -c 'import pyrosetta' 2>/dev/null; then
    echo "  pyrosetta already installed, skipping the 1.7 GB download"
else
    # `latest.html` is a redirect stub naming the current wheel; this is the same
    # two-step `pyrosetta-installer` does, without its trailing numpy install.
    PYROSETTA_WHEEL="$(curl -fsSL --max-time 120 \
        "${PYROSETTA_WHEEL_BASE}/${PYROSETTA_WHEEL_DIR}/latest.html" 2>/dev/null \
        | grep -o 'url=[^"]*' | head -1 | cut -c5-)"
    if [ -n "${PYROSETTA_WHEEL}" ]; then
        echo "  pyrosetta: ${PYROSETTA_WHEEL}"
        pip install --quiet --no-cache-dir \
            "${PYROSETTA_WHEEL_BASE}/${PYROSETTA_WHEEL_DIR}/${PYROSETTA_WHEEL}"
    else
        echo "  WARNING: no PyRosetta wheel for this interpreter at"
        echo "           ${PYROSETTA_WHEEL_BASE}/${PYROSETTA_WHEEL_DIR}/"
        echo "           The mock chain is unaffected; the real chain will fail preflight."
    fi
fi

# LigandMPNN's imports, which its own requirements.txt cannot supply: that file
# pins torch 2.2.1, numpy 1.23.5 and scipy 1.12.0, and installing it would walk
# this VE backwards past openmm and torch. These are the three it actually
# imports -- `prody` and, through its vendored openfold, `ml_collections` and
# `tree` (the dm-tree package). Unpinned on purpose: all three resolved clean
# on 3.13 (prody 2.6.1, ml_collections 1.1.0, dm-tree 0.1.10) and moved no
# other distribution. `dm-tree` needs >= 0.1.9 for a cp313 wheel; 0.1.8, which
# LigandMPNN pins, has none and would try to build from source.
pip install --quiet prody ml-collections "dm-tree>=0.1.9"
# The middleware refs, last, so an explicit install is the last word on which
# asyncflow and rhapsody this VE holds.
#
# --force-reinstall IS LOAD-BEARING, and this was measured rather than assumed
# (2026-11-22, throwaway 3.13 VE). Both branches declare version 0.7.0, the
# release's own number, so without the flag pip finds the requirement already
# satisfied: it exits 0, prints nothing under --quiet, leaves the release
# installed, and `radical.asyncflow.policies` still does not exist. A run would
# then measure placement against a middleware that has no policy layer while
# this log said a branch had been asked for -- a silent success, which is the
# one failure mode worth a flag nobody can drop.
#
# --no-deps because the editables above already resolved the dependency set,
# including the dragonhpc==0.15.0 the branch's own [dragon] extra pins.
if [ -n "${ASYNCFLOW_REF}" ]; then
    echo "Installing radical.asyncflow from ${ASYNCFLOW_URL}@${ASYNCFLOW_REF} ..."
    pip install --quiet --force-reinstall --no-deps \
        "radical.asyncflow @ git+${ASYNCFLOW_URL}@${ASYNCFLOW_REF}"
else
    echo "Installing radical.asyncflow==${ASYNCFLOW_VERSION} (released) ..."
    pip install --quiet --force-reinstall --no-deps \
        "radical.asyncflow==${ASYNCFLOW_VERSION}"
fi
if [ -n "${RHAPSODY_REF}" ]; then
    echo "Installing rhapsody-py from ${RHAPSODY_URL}@${RHAPSODY_REF} ..."
    pip install --quiet --force-reinstall --no-deps \
        "rhapsody-py[dragon,telemetry] @ git+${RHAPSODY_URL}@${RHAPSODY_REF}"
else
    echo "Installing rhapsody-py[dragon,telemetry]==${RHAPSODY_VERSION} (released) ..."
    pip install --quiet --force-reinstall --no-deps \
        "rhapsody-py[dragon,telemetry]==${RHAPSODY_VERSION}"
fi
# The `else` arms are new on 2026-12-09 and they are the pin (asteer backlog 171/168). Before
# them, an empty REF meant the editables' own unpinned `radical.asyncflow` requirement decided
# the version, so WHOEVER LAST BUILT THE VE decided which middleware this project runs -- and
# the log said `<released>` either way. `--force-reinstall` is load-bearing in the `else` arms
# for the same reason the comment above gives for the refs: a VE already holding a BRANCH that
# calls itself 0.7.0 would otherwise satisfy `==0.7.0` and keep the branch. `--no-deps` keeps
# the resolver off the network beyond these two names.

if [ "${ROME_FULL:-0}" = "1" ]; then
    echo "Installing ROME with its full dependency set (torch, transformers, trl) ..."
    pip install --quiet -e "${ROME_DIR}"
else
    pip install --quiet --no-deps -e "${ROME_DIR}"
fi

echo ""
echo "=== VE ready ==="
echo "Python      : $(python --version)"
# Origin, not just version: see the header on why 0.7.0 cannot answer this.
echo "asyncflow   : $(asd_middleware_origin radical.asyncflow)"
echo "rhapsody    : $(asd_middleware_origin rhapsody-py)"
# The distribution, never `dragon.__version__`: that attribute is absent in
# dragonhpc 0.13.1 and present in 0.15.0, so reading it turns an older Dragon
# into an AttributeError in the middle of a setup log.
echo "dragon      : $(asd_middleware_origin dragonhpc)"
# What the refs are FOR. Asked of the code rather than of a version string, so
# a run that meant to measure placement cannot report success without it.
echo "placement   : $(python -c '
import importlib.util as u
policies = u.find_spec("radical.asyncflow.policies") is not None
try:
    from radical.asyncflow import WorkflowEngine
    import inspect
    kwarg = "policy" in inspect.signature(WorkflowEngine.create).parameters
except Exception:
    kwarg = False
pin = False
try:
    from rhapsody.backends.execution import dragon as _d
    pin = hasattr(_d, "_placement_policy")
except Exception:
    pass
print("asyncflow policies=%s policy-kwarg=%s | rhapsody _placement_policy=%s"
      % (policies, kwarg, pin))')"
# The MD stack, asked three ways because three different things can be missing:
# the engine, the devices it can see, and the binary that builds a system.
echo "openmm      : $(python -c 'import openmm; print(openmm.__version__)' 2>/dev/null || echo MISSING)"
# A LOGIN NODE'S ANSWER IS NOT A COMPUTE NODE'S. This lists the platforms the
# plugins loaded here; CUDA appearing depends on libcuda being present, which
# on Delta's login nodes it may not be. The protocol runs on `CUDA` in a job
# and on `CPU` in every test, and the job log is where that gets confirmed.
echo "  platforms : $(python -c 'import openmm; print(", ".join(openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())))' 2>/dev/null || echo MISSING)"
echo "mdtraj      : $(python -c 'import mdtraj; print(mdtraj.__version__)' 2>/dev/null || echo MISSING)"
# tleap by where it came from, not merely whether it is there: AMBERHOME and
# PATH can disagree, and the protocol prefers AMBERHOME.
echo "tleap       : $(
    if [ -n "${AMBERHOME}" ] && [ -x "${AMBERHOME}/bin/tleap" ]; then
        echo "${AMBERHOME}/bin/tleap (from AMBERHOME)"
    elif command -v tleap >/dev/null 2>&1; then
        echo "$(command -v tleap) (from PATH)"
    else
        echo "MISSING -- md_label cannot build a system; see the header"
    fi)"
echo "impress-a   : $(python -c 'import impress_a; print(getattr(impress_a, "__version__", "installed"))')"
# itgt and botorch are what Models A and C import; a missing one is otherwise
# only discovered inside a training task on a GPU node.
echo "itgt        : $(python -c 'import importlib.util as u; print("importable" if u.find_spec("itgt") else "MISSING")')"
echo "botorch     : $(python -c 'import importlib.util as u; print("importable" if u.find_spec("botorch") else "MISSING")')"
# Where AuCaM came from: a path means this checkout, a URL means something
# replaced it (see the `[aucam]` note above).
echo "aucam from  : $(python -c 'import json,importlib.metadata as m; d=m.distribution("aucam").read_text("direct_url.json"); print(json.loads(d).get("url","?") if d else "?")' 2>/dev/null || echo "?")"
# `import rome` needs the Dragon runtime, so it is checked inside the job, not here.
echo "rome        : $(python -c 'import importlib.util; print("importable" if importlib.util.find_spec("rome") else "MISSING")')"
