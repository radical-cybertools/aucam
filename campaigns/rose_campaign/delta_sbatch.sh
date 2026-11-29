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
# Run the ROSE campaign on Delta; arguments pass through to run_campaign.py.
# Set --account before submitting.  --signal gives AuCaM time to write a final
# checkpoint before the walltime limit kills the job.
#SBATCH --signal=B:TERM@120

set -euo pipefail

cd "$(dirname "$0")"
# shellcheck disable=SC1091
source ./delta_env_setup.sh

exec python run_campaign.py --hpc --engine dragon "$@"
