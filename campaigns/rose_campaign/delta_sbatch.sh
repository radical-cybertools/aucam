#!/usr/bin/env bash
#SBATCH --job-name=rose-campaign
#SBATCH --account=CHANGE_ME
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=rose-campaign-%j.out
#
# Run the ROSE campaign on Delta; arguments pass through to run_campaign.py,
# or to run_rose_baseline.py (ROSE alone) with SCRIPT=run_rose_baseline.py:
#
#   sbatch delta_sbatch.sh --policy both --seed 1
#   SCRIPT=run_rose_baseline.py sbatch delta_sbatch.sh --seed 1
#
# Export WORK_DIR, set --account, and submit from this folder.  --signal gives AuCaM time to
# write a final checkpoint before the walltime limit kills the job.
#SBATCH --signal=B:TERM@120

set -euo pipefail

# Slurm runs a copy of this script from its own directory, so $0 does not lead
# here: go to the folder the job was submitted from.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
if [ ! -f delta_env_setup.sh ] || [ ! -f controller.py ]; then
    echo "ERROR: submit this job from campaigns/rose_campaign (now in $PWD)" >&2
    exit 1
fi
# shellcheck disable=SC1091
source ./delta_env_setup.sh
if ! command -v dragon >/dev/null; then
    echo "ERROR: no dragon in this environment: pip install \"aucam[dragon]\" there" >&2
    exit 1
fi
trap 'dragon-cleanup -s >/dev/null 2>&1 || true' EXIT
dragon-config add --ofi-runtime-lib="${FAB_LIB:-/opt/cray/libfabric/1.22.0/lib64}"

script="${SCRIPT:-run_campaign.py}"
dragon -s "$script" --hpc --engine dragon "$@" &
launcher=$!
# The dragon command does not pass SIGTERM on: send it to the campaign itself,
# which then writes its final checkpoint.
stopping=""
trap 'stopping=1; pkill -TERM -P "$launcher" -f "$script" || true' TERM
rc=0
wait "$launcher" || rc=$?
if [ -n "$stopping" ]; then  # the signal ended the first wait, not the campaign
    rc=0
    wait "$launcher" || rc=$?
fi
exit "$rc"
