#!/usr/bin/env bash
# Environment for the ROSE campaign on Delta (NSF ACCESS, NCSA).
#
#   source delta_env_setup.sh
#
# Sets the variables campaign_hpc.yaml expands: ROSE_PYTHON (the interpreter
# the task scripts run under) and ROSE_RUN_DIR (per-learner state, which must
# be on a filesystem every compute node can see).

set -u

module reset >/dev/null 2>&1 || true
module load anaconda3_cpu >/dev/null 2>&1 || true

# The venv holding aucam, rose, radical.asyncflow, rhapsody and scikit-learn.
: "${ROSE_VENV:=$HOME/ve/rose-campaign}"
if [ ! -d "$ROSE_VENV" ]; then
    echo "creating $ROSE_VENV"
    python3 -m venv "$ROSE_VENV"
fi
# shellcheck disable=SC1091
source "$ROSE_VENV/bin/activate"

export ROSE_PYTHON="$ROSE_VENV/bin/python"
export ROSE_RUN_DIR="${ROSE_RUN_DIR:-$SCRATCH/rose-campaign/runs}"
mkdir -p "$ROSE_RUN_DIR"

echo "ROSE_PYTHON  = $ROSE_PYTHON"
echo "ROSE_RUN_DIR = $ROSE_RUN_DIR"
python - <<'PY'
import importlib
for name in ("rose", "radical.asyncflow", "rhapsody", "sklearn"):
    try:
        importlib.import_module(name)
        print(f"  ok      {name}")
    except Exception as exc:  # noqa: BLE001
        print(f"  MISSING {name}: {exc}")
PY
