#!/usr/bin/env bash
#SBATCH --job-name=impeccable-campaign
#SBATCH --account=CHANGE_ME
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=01:00:00
#SBATCH --output=impeccable-campaign-%j.out
#
# Run the IMPECCABLE campaign on Delta; arguments pass through to
# run_campaign.py.  Set --account, and calibrate kernel_s_per_rep in
# campaign_hpc.yaml, before submitting.  --signal gives AuCaM time to write a
# final checkpoint before the walltime limit kills the job.
#SBATCH --signal=B:TERM@120

set -euo pipefail

cd "$(dirname "$0")"
# shellcheck disable=SC1091
source ./delta_env_setup.sh

exec python run_campaign.py --hpc --engine dragon "$@"
