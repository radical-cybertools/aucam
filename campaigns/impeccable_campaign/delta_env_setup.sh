#!/usr/bin/env bash
# Environment for the IMPECCABLE campaign on Delta (NSF ACCESS, NCSA).
#
#   export WORK_DIR=<your_work_dir>
#   source delta_env_setup.sh
#
# Sets the variables campaign_hpc.yaml expands: IMPECCABLE_DIR (the mini-app's
# example folder, which holds the `impeccable` package) and IMPECCABLE_RUN_DIR.

set -u

module reset >/dev/null 2>&1 || true
module load python/3.13.5-gcc13.3.1 || true  # checked below

# The venv holding aucam, radical.asyncflow, rhapsody, numpy, pyyaml and
# wfMiniAPI (the kernel).  Flowgentic is NOT needed: nothing agentic runs.
: "${IMPECCABLE_VENV:=$HOME/ve/impeccable-campaign}"
if [ ! -d "$IMPECCABLE_VENV" ]; then
    if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
        echo "ERROR: AuCaM needs Python 3.11 or newer, and python3 is $(python3 --version)" >&2
        # shellcheck disable=SC2317
        return 1 2>/dev/null || exit 1
    fi
    echo "creating $IMPECCABLE_VENV"
    # --copies: Dragon resolves links, and with a linked python its workers
    # would start the system one, outside this environment.
    python3 -m venv --copies "$IMPECCABLE_VENV"
fi
# shellcheck disable=SC1091
source "$IMPECCABLE_VENV/bin/activate"

export IMPECCABLE_DIR="${IMPECCABLE_DIR:-$HOME/workflow-mini-apps/examples/agentic-impeccable}"
export IMPECCABLE_RUN_DIR="${IMPECCABLE_RUN_DIR:-${WORK_DIR:?set WORK_DIR, or IMPECCABLE_RUN_DIR}/impeccable-campaign}"
mkdir -p "$IMPECCABLE_RUN_DIR"

echo "IMPECCABLE_DIR     = $IMPECCABLE_DIR"
echo "IMPECCABLE_RUN_DIR = $IMPECCABLE_RUN_DIR"
PYTHONPATH="$IMPECCABLE_DIR${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
import importlib
for name in ("impeccable.state", "impeccable.workers", "radical.asyncflow", "rhapsody", "dragon",
             "wfMiniAPI.kernels", "numpy", "yaml"):
    try:
        importlib.import_module(name)
        print(f"  ok      {name}")
    except Exception as exc:  # noqa: BLE001
        print(f"  MISSING {name}: {exc}")
PY
