#!/usr/bin/env bash
# Environment for the ROSE campaign on Delta (NSF ACCESS, NCSA).
#
#   export WORK_DIR=<your_work_dir>
#   source delta_env_setup.sh
#
# Sets ROSE_RUN_DIR, which campaign_hpc.yaml expands: the learners' state,
# on a filesystem every compute node can see.  The learners are in-process
# mocks (mock_learner.py), so no task interpreter is needed.

set -u

module reset >/dev/null 2>&1 || true
module load python/3.13.5-gcc13.3.1 || true  # checked below

# The venv holding aucam, rose, radical.asyncflow, rhapsody and numpy.
: "${ROSE_VENV:=$HOME/ve/rose-campaign}"
if [ ! -d "$ROSE_VENV" ]; then
    if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
        echo "ERROR: AuCaM needs Python 3.11 or newer, and python3 is $(python3 --version)" >&2
        # shellcheck disable=SC2317
        return 1 2>/dev/null || exit 1
    fi
    echo "creating $ROSE_VENV"
    # --copies: Dragon resolves links, and with a linked python its workers
    # would start the system one, outside this environment.
    python3 -m venv --copies "$ROSE_VENV"
fi
# shellcheck disable=SC1091
source "$ROSE_VENV/bin/activate"

export ROSE_RUN_DIR="${ROSE_RUN_DIR:-${WORK_DIR:?set WORK_DIR, or ROSE_RUN_DIR}/rose-campaign/runs}"
mkdir -p "$ROSE_RUN_DIR"

echo "ROSE_RUN_DIR = $ROSE_RUN_DIR"
python - <<'PY'
import importlib
for name in ("rose", "radical.asyncflow", "rhapsody", "dragon", "numpy"):
    try:
        importlib.import_module(name)
        print(f"  ok      {name}")
    except Exception as exc:  # noqa: BLE001
        print(f"  MISSING {name}: {exc}")
PY
