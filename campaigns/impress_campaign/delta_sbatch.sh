#!/bin/bash
#
# IMPRESS AuCaM Campaign — Delta HPC
#
# Usage — submit from this folder (the --output path below is relative to the
# folder you submit from):
#
#   GPU smoke test (delta-small-molecule-smoke.yaml, ENGINE=dragon, the default):
#     export WORK_DIR=<your_work_dir>
#     export SBATCH_ACCOUNT=<project>-delta-gpu
#     export IMPRESS_SPEC=<path>/campaigns/delta-small-molecule-smoke.yaml
#     cd $WORK_DIR/campaign_manager/campaigns/impress_campaign
#     ./delta_sbatch.sh          # makes logs/ and submits; `sbatch delta_sbatch.sh`
#                                # works too, but then `mkdir -p logs` first
#
#   CPU mock test (mock-small-molecule-binding.yaml, ENGINE=concurrent):
#     export WORK_DIR=<your_work_dir>
#     export SBATCH_ACCOUNT=<project>-delta-cpu
#     export IMPRESS_SPEC=<path>/campaigns/mock-small-molecule-binding.yaml
#     export ENGINE=concurrent
#     cd $WORK_DIR/campaign_manager/campaigns/impress_campaign
#     mkdir -p logs
#     sbatch --partition=cpu --gpus-per-node=0 --mem=16G delta_sbatch.sh
#
#   E-mail when the job ends: sbatch --mail-user=<you> --mail-type=END,FAIL ...
#
# ENGINE=dragon     → dragon -s run_campaign.py (GPU partition, real tools)
# ENGINE=concurrent → python run_campaign.py    (any partition, mock spec)
# Run parameters live in campaign_configs/global.yaml + campaign_hpc.yaml.
# The job exits with run_campaign.py's exit code, so a failed campaign shows as
# FAILED in sacct and in the end-of-job e-mail.
#
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
# All of the node's memory. Without this Slurm gives 1 GB per CPU (16 GB),
# and RFdiffusion3/Boltz go over that: the job ends OUT_OF_MEMORY.
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --job-name=aucam_impress
# One file for the whole job: without --error Slurm sends stderr to --output
# too, and the campaign's own logs go to stderr.  Slurm opens this file before
# the script runs, so logs/ has to exist at submit time -- see the guard below.
#SBATCH --output=logs/impress_%j.out

set -euo pipefail

# Submitted with `sbatch delta_sbatch.sh`, Slurm has already opened the output
# file by now and a missing logs/ has failed the job with nothing written.  Run
# directly (`./delta_sbatch.sh`) and this makes the directory and submits.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p logs
    exec sbatch "$0" "$@"
fi

ENGINE="${ENGINE:-dragon}"  # GPU default; set ENGINE=concurrent for CPU/mock runs

_FOUNDRY_TMP=""
_finish() {
    if [ -n "${_FOUNDRY_TMP}" ]; then rm -rf "${_FOUNDRY_TMP}" || true; fi
    if [ "${ENGINE}" = "dragon" ]; then dragon-cleanup -s 2>/dev/null || true; fi
}
trap _finish EXIT

# ── Sanity checks ─────────────────────────────────────────────────────────────
if [ -z "${SBATCH_ACCOUNT:-}${SLURM_JOB_ACCOUNT:-}" ]; then
    echo "WARNING: SBATCH_ACCOUNT is not set — job may be charged to default account."
fi
echo "Account  : ${SLURM_JOB_ACCOUNT:-unknown}"
echo "Job ID   : ${SLURM_JOB_ID:-unknown}"
echo "Nodes    : ${SLURM_NNODES:-?} (${SLURM_JOB_NODELIST:-?})"
echo "ENGINE   : ${ENGINE}"

if [ -z "${WORK_DIR:-}" ]; then
    echo "ERROR: WORK_DIR is not set."
    echo "       export WORK_DIR=<your_work_dir> && sbatch ..."
    exit 1
fi

if [ -z "${IMPRESS_SPEC:-}" ]; then
    echo "ERROR: IMPRESS_SPEC is not set."
    echo "       export IMPRESS_SPEC=<path/to/spec.yaml> && sbatch ..."
    exit 1
fi

# ── Paths ─────────────────────────────────────────────────────────────────────
CM_DIR="${CM_DIR:-${WORK_DIR}/campaign_manager}"
CAMPAIGN_DIR="${CM_DIR}/campaigns/impress_campaign"
# shellcheck source=delta_env_setup.sh
source "${CAMPAIGN_DIR}/delta_env_setup.sh"
if [ ! -d "${VE}" ]; then
    echo "ERROR: VE not found at ${VE}."
    echo "       Run: bash ${CAMPAIGN_DIR}/delta_env_setup.sh"
    exit 1
fi
TELEMETRY_DIR="${TELEMETRY_DIR:-${CAMPAIGN_DIR}/aucam-tel-${SLURM_JOB_ID:-local}}"

GLOBAL_CONFIG="${GLOBAL_CONFIG:-campaign_configs/global.yaml}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    CAMPAIGN_CONFIG="${CAMPAIGN_CONFIG:-campaign_configs/campaign_hpc.yaml}"
else
    CAMPAIGN_CONFIG="${CAMPAIGN_CONFIG:-campaign_configs/campaign.yaml}"
fi

mkdir -p "${TELEMETRY_DIR}"

# ── System libraries ──────────────────────────────────────────────────────────
export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/cuda/12.8
export MPI_LIB=/opt/cray/pe/mpich/8.1.32/ofi/gnu/11.2/lib-abi-mpich
export FAB_LIB=/opt/cray/libfabric/1.22.0/lib64
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${MPI_LIB}:${FAB_LIB}:${LD_LIBRARY_PATH:-}"

# ── Thread limits ─────────────────────────────────────────────────────────────
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# ── Activate venv ─────────────────────────────────────────────────────────────
unset SLURM_EXPORT_ENV
export PYTHONUNBUFFERED=1
source "${VE}/bin/activate"

if [ "${ENGINE}" = "dragon" ]; then
    dragon-config add --ofi-runtime-lib="${FAB_LIB}"
    # Dragon starts its per-node workers with a plain srun; they need to share the
    # job's allocation and inherit this environment (venv, tool paths).
    export SLURM_OVERLAP=1
fi

# ── IMPRESS-A tools (as IMPRESS's scripts/delta_gpu_run.sh sets them) ─────────
# The real toolkit reads these from the environment; without them its first
# stage fails at once (e.g. "FOUNDRY_SIF_PATH is not set").  Export any of them
# before sbatch to override.
export WORK_DIR
export MPNN_DIR="${MPNN_DIR:-${WORK_DIR}/LigandMPNN}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-${WORK_DIR}/.cache/boltz}"
mkdir -p "${BOLTZ_CACHE}"
# Boltz runs from its own venv: it pins numpy 1.26, which the campaign venv
# (numpy 2.x, torch 2.15) cannot satisfy. Only its `boltz` executable is put on
# PATH, so its python 3.12 does not shadow the campaign interpreter.
export BOLTZ_BIN_DIR="${BOLTZ_BIN_DIR:-${WORK_DIR}/ve/boltz-bin}"
if [ -x "${BOLTZ_BIN_DIR}/boltz" ]; then
    export PATH="${BOLTZ_BIN_DIR}:${PATH}"
else
    echo "WARNING: no boltz at ${BOLTZ_BIN_DIR}/boltz - boltz_predict will fail."
fi
export IMPRESS_A_TRUST_DIR="${IMPRESS_A_TRUST_DIR:-${WORK_DIR}/_trust}"
mkdir -p "${IMPRESS_A_TRUST_DIR}"
# IMPRESS's provenance for this job (default would be ./campaigns/_runs, shared
# by every job run from this folder).
export IMPRESS_A_RUN_ROOT="${IMPRESS_A_RUN_ROOT:-${CAMPAIGN_DIR}/runs/${SLURM_JOB_ID:-local}}"
mkdir -p "${IMPRESS_A_RUN_ROOT}"
# RFD3's container: $FOUNDRY_SIF_PATH, else $WORK_DIR/foundry.sif, else the
# sandbox tarball extracted to /tmp for this job (removed on exit).
if [ -z "${FOUNDRY_SIF_PATH:-}" ] && [ -f "${WORK_DIR}/foundry.sif" ]; then
    export FOUNDRY_SIF_PATH="${WORK_DIR}/foundry.sif"
fi
if [ -z "${FOUNDRY_SIF_PATH:-}" ]; then
    FOUNDRY_TAR="${FOUNDRY_TAR:-${WORK_DIR}/foundry_sandbox.tar.gz}"
    if [ -f "${FOUNDRY_TAR}" ]; then
        _FOUNDRY_TMP="/tmp/foundry_${SLURM_JOB_ID:-$$}"
        echo "Extracting foundry sandbox from ${FOUNDRY_TAR} to ${_FOUNDRY_TMP} ..."
        mkdir -p "${_FOUNDRY_TMP}"
        tar -xzf "${FOUNDRY_TAR}" -C "${_FOUNDRY_TMP}" --strip-components=1
        export FOUNDRY_SIF_PATH="${_FOUNDRY_TMP}"
    elif [ "${ENGINE}" = "dragon" ]; then
        echo "ERROR: no RFD3 container: set FOUNDRY_SIF_PATH, or put foundry.sif or"
        echo "       foundry_sandbox.tar.gz in ${WORK_DIR} (see IMPRESS's"
        echo "       scripts/delta_env_setup.sh). A mock spec runs with ENGINE=concurrent."
        exit 1
    fi
fi

echo ""
echo "Python      : $(python --version)"
echo "asyncflow   : $(python -c 'import radical.asyncflow; print(radical.asyncflow.__version__)')"
echo "rhapsody    : $(python -c 'import rhapsody; print(rhapsody.__version__)')"
if [ "${ENGINE}" = "dragon" ]; then
    echo "dragon      : $(python -c 'import dragon; print(dragon.__version__)')"
fi
echo "impress-a   : $(python -c 'import impress_a; print(getattr(impress_a, "__version__", "installed"))')"
echo ""
echo "IMPRESS_DIR     : ${IMPRESS_DIR}"
echo "IMPRESS_SPEC    : ${IMPRESS_SPEC}"
echo "TELEMETRY_DIR   : ${TELEMETRY_DIR}"
echo "GLOBAL_CONFIG   : ${GLOBAL_CONFIG}"
echo "CAMPAIGN_CONFIG : ${CAMPAIGN_CONFIG}"
echo "FOUNDRY_SIF_PATH: ${FOUNDRY_SIF_PATH:-(not set)}"
echo "MPNN_DIR        : ${MPNN_DIR}"
echo "BOLTZ_CACHE     : ${BOLTZ_CACHE}"
echo "BOLTZ_BIN_DIR   : ${BOLTZ_BIN_DIR}"
echo "IMPRESS RUN ROOT: ${IMPRESS_A_RUN_ROOT}"
echo ""

# ── Run ───────────────────────────────────────────────────────────────────────
cd "${CAMPAIGN_DIR}"
rm -f ddict_orc* asyncflow.session*.telemetry.jsonl 2>/dev/null || true
# AsyncFlow writes each task's stdout and stderr into asyncflow.session.*/ here,
# two files per task, and they pile up across runs (file quota). Remove those
# older than 6 hours: more than any job's time limit, so a job still running
# from this folder keeps its own, and the last run's stay for debugging.
find . -maxdepth 1 -type d -name 'asyncflow.session.*' -mmin +360 \
    -exec rm -rf {} + 2>/dev/null || true

COMMON_ARGS=(
    --spec            "${IMPRESS_SPEC}"
    --global-config   "${GLOBAL_CONFIG}"
    --campaign-config "${CAMPAIGN_CONFIG}"
    --telemetry-dir   "${TELEMETRY_DIR}"
    --verbose
)

rc=0
if [ "${ENGINE}" = "dragon" ]; then
    echo "Running: dragon -s run_campaign.py ..."
    dragon -s run_campaign.py "${COMMON_ARGS[@]}" || rc=$?
else
    echo "Running: python run_campaign.py --engine concurrent ..."
    python run_campaign.py --engine concurrent "${COMMON_ARGS[@]}" || rc=$?
fi

echo ""
echo "=== IMPRESS campaign done (ENGINE=${ENGINE}, exit code ${rc}): $(date) ==="
echo "Telemetry : ${TELEMETRY_DIR}"
ls -lh "${TELEMETRY_DIR}"/asyncflow.session*.telemetry.jsonl 2>/dev/null || echo "(no telemetry file found)"
echo "IMPRESS records: ${IMPRESS_A_RUN_ROOT}"
exit "${rc}"
