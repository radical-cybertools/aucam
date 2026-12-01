#!/bin/bash
# Create and configure the impress_campaign VE on Delta HPC.
#
# Run once to create the VE:
#   export WORK_DIR=<your_work_dir>
#   bash campaigns/impress_campaign/delta_env_setup.sh
#
# Sourced by delta_sbatch.sh to set path variables and activate the VE (it never
# creates the VE then: delta_sbatch.sh reports a missing one).
# All paths can be overridden by exporting the variable before calling this script.
#
# Repos required under WORK_DIR (clone if missing):
#   IMPRESS — github.com/radical-collaboration/IMPRESS, branch feature/aucam_integration
#             (the AuCaM integration: impress_backends(), the aucam extra)
#   campaign_manager — this repository
#
# Tools the real (non-mock) IMPRESS spec runs, NOT installed here; delta_sbatch.sh
# looks for them in WORK_DIR (export the variable to point elsewhere):
#   $WORK_DIR/foundry.sif       RFD3 container (FOUNDRY_SIF_PATH); a link to a
#                               group copy works
#   $WORK_DIR/LigandMPNN        LigandMPNN checkout with model_params/ (MPNN_DIR)
#   $WORK_DIR/.cache/boltz      Boltz-2 weights (BOLTZ_CACHE)
# IMPRESS's own scripts/delta_env_setup.sh installs LigandMPNN and the Boltz weights.

: "${WORK_DIR:?WORK_DIR must be set}"

VE="${VE:-${WORK_DIR}/ve/impress_campaign}"
IMPRESS_DIR="${IMPRESS_DIR:-${WORK_DIR}/IMPRESS}"
export VE IMPRESS_DIR

# mpi4py needs libmpi.so at runtime; Cray MPICH sets MPICH_DIR but not LD_LIBRARY_PATH.
# (The default matters: delta_sbatch.sh sources this file under `set -u`.)
if [ -n "${MPICH_DIR:-}" ]; then
    export LD_LIBRARY_PATH="${MPICH_DIR}/lib:${LD_LIBRARY_PATH:-}"
fi

# Prevent OpenBLAS/OMP from spawning 64 threads per task under concurrency.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "VE           : ${VE}"
echo "IMPRESS_DIR  : ${IMPRESS_DIR}"

# When sourced: activate the VE if it exists, and always return here. Without the
# VE, delta_sbatch.sh stops with "VE not found"; creating one inside a batch job
# is not what anyone wants.
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    if [ -f "${VE}/bin/activate" ]; then
        # shellcheck source=/dev/null
        source "${VE}/bin/activate"
    fi
    return 0
fi

if [ -d "${VE}" ]; then
    echo "VE already exists — skipping creation."
    exit 0
fi

if [ ! -d "${IMPRESS_DIR}" ]; then
    echo "ERROR: IMPRESS_DIR not found: ${IMPRESS_DIR}"
    echo "       Clone it first:"
    echo "       git clone -b feature/aucam_integration https://github.com/radical-collaboration/IMPRESS ${IMPRESS_DIR}"
    exit 1
fi

CM_DIR="${CM_DIR:-${WORK_DIR}/campaign_manager}"

# The versions IMPRESS-A was tested with; newer ones are allowed by both
# packages' requirements but untested together (rhapsody 0.8 was picked up once).
ASYNCFLOW_VERSION="${ASYNCFLOW_VERSION:-0.7.0}"
RHAPSODY_VERSION="${RHAPSODY_VERSION:-0.7.0}"

echo ""
echo "Creating VE at ${VE} ..."
module load python/3.13.5-gcc13.3.1
# --copies so ${VE}/bin/python is a real binary Dragon can execute.
python3 -m venv --copies "${VE}"
# shellcheck source=/dev/null
source "${VE}/bin/activate"

CONSTRAINTS="$(mktemp)"
trap 'rm -f "${CONSTRAINTS}"' EXIT
printf 'radical.asyncflow==%s\nrhapsody-py==%s\n' "${ASYNCFLOW_VERSION}" "${RHAPSODY_VERSION}" >"${CONSTRAINTS}"

pip install --upgrade pip --quiet
pip install --quiet -c "${CONSTRAINTS}" -e "${CM_DIR}[dragon,telemetry]"
pip install --quiet -c "${CONSTRAINTS}" -e "${IMPRESS_DIR}/agent[aucam,dragon,telemetry]"

# ── Run-time dependencies of the real toolkits ────────────────────────────────
# Each of these cost one GPU job to find (24810380-24816462): the chain failed
# one stage at a time until all were present. IMPRESS BACKLOG item 11.

# LigandMPNN: prody (data_utils), ml_collections, and dm-tree, which the
# bundled openfold imports as `tree` when --pack_side_chains 1 is used.
pip install --quiet prody ml_collections dm-tree

# PyRosetta for packmin / fastrelax / filter_shape. Those agents run their
# workers with sys.executable, so it has to live in THIS venv, not beside it.
# Licensed by RosettaCommons (free for academic use); the installer fetches it.
# It picks the first pip on PATH, which is this venv's because it is activated.
if python -c "import pyrosetta" >/dev/null 2>&1; then
    echo "PyRosetta already present."
else
    echo "Installing PyRosetta (RosettaCommons licence, academic use) ..."
    pip install --quiet pyrosetta-installer
    python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"
fi

# Boltz pins numpy==1.26, which this venv cannot satisfy (torch needs numpy 2),
# so it gets a venv of its own on python 3.12. Only its `boltz` executable is
# exposed, via a directory holding nothing else, so that venv's python cannot
# shadow this one at run time. delta_sbatch.sh puts that directory on PATH.
BOLTZ_VE="${BOLTZ_VE:-${WORK_DIR}/ve/boltz}"
BOLTZ_BIN_DIR="${BOLTZ_BIN_DIR:-${WORK_DIR}/ve/boltz-bin}"
if [ -x "${BOLTZ_VE}/bin/boltz" ]; then
    echo "Boltz VE already present at ${BOLTZ_VE}."
else
    echo ""
    echo "Creating Boltz VE at ${BOLTZ_VE} (python 3.12) ..."
    (
        deactivate 2>/dev/null || true
        module load cray-python/3.12.12
        _v="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
        if [ "${_v}" != "3.12" ]; then
            echo "ERROR: python3 is ${_v}, expected 3.12 (cray-python module)."
            exit 1
        fi
        python3 -m venv "${BOLTZ_VE}"
        "${BOLTZ_VE}/bin/pip" install --upgrade pip --quiet
        "${BOLTZ_VE}/bin/pip" install --quiet boltz
    ) || echo "WARNING: Boltz VE setup failed - boltz_predict will not run."
fi
if [ -x "${BOLTZ_VE}/bin/boltz" ]; then
    mkdir -p "${BOLTZ_BIN_DIR}"
    ln -sf "${BOLTZ_VE}/bin/boltz" "${BOLTZ_BIN_DIR}/boltz"
fi

echo ""
echo "=== VE ready ==="
echo "Python      : $(python --version)"
echo "asyncflow   : $(python -c 'import radical.asyncflow; print(radical.asyncflow.__version__)')"
echo "rhapsody    : $(python -c 'import rhapsody; print(rhapsody.__version__)')"
echo "dragon      : $(python -c 'import dragon; print(dragon.__version__)')"
echo "impress-a   : $(python -c 'import impress_a; print(getattr(impress_a, "__version__", "installed"))')"

echo ""
echo "=== Python packages the real toolkits need (installed above) ==="
_pymod() {
    if python -c "import $2" >/dev/null 2>&1; then
        echo "  ok       $1"
    else
        echo "  MISSING  $1  (import $2)"
    fi
}
_pymod "PyRosetta      " "pyrosetta"
_pymod "LigandMPNN deps" "prody, ml_collections, tree"

echo ""
echo "=== Tools that must be staged separately (not installed by this script) ==="
_tool() {
    if [ -e "$2" ]; then echo "  ok       $1: $2"; else echo "  MISSING  $1: $2"; fi
}
_tool "RFD3 container " "${FOUNDRY_SIF_PATH:-${WORK_DIR}/foundry.sif}"
_tool "LigandMPNN     " "${MPNN_DIR:-${WORK_DIR}/LigandMPNN}/run.py"
_tool "Boltz exe      " "${BOLTZ_BIN_DIR:-${WORK_DIR}/ve/boltz-bin}/boltz"
_tool "Boltz weights  " "${BOLTZ_CACHE:-${WORK_DIR}/.cache/boltz}/boltz2_conf.ckpt"
echo "  (Boltz weights download on first use; a mock spec with"
echo "   ENGINE=concurrent needs none of these)"
