#!/usr/bin/env bash
# Find the diffusion_steps that makes the borderline arm marginal.
#
#   ./calibrate_borderline.sh              # tries 60 70 80 90 100
#   ./calibrate_borderline.sh 70 75 80     # or the values you want
#
# The arm has to clear its bars *sometimes*: at 0% it is a second hopeless arm
# and at 100% a second easy one, and either way the scheduler is not being
# asked to rank three. `difficulty` turned out to be a step (0.4 cleared
# everything, 0.45 and 0.5 cleared nothing), so the knob that works against it
# is the one to move -- see "Calibrating the arms" in README.md.
#
# One even-split campaign per value, about half a minute each: the even split,
# not the bandit, because the bandit starves the arm being measured.
set -u
cd "$(dirname "$0")"
mkdir -p runs logs
[ $# -gt 0 ] && STEPS=("$@") || STEPS=(60 70 80 90 100)

echo "steps   borderline"
for s in "${STEPS[@]}"; do
    python make_specs.py --borderline-steps "$s" > /dev/null || exit 1
    python run_campaign.py \
        --campaign-config campaign_configs/campaign_multi_arm.yaml \
        --multi-arm --policy even --goal-n 30 --max-concurrent 2 \
        --telemetry-out "runs/cal_$s.jsonl" --summary "" \
        > "logs/cal_$s.log" 2>&1 ||
        { echo "  $s: FAILED — see logs/cal_$s.log"; continue; }
    printf "%5s   " "$s"
    python plot_results.py --stats --telemetry "runs/cal_$s.jsonl" |
        awk '/^Borderline/ {printf "%s of %s runs (%s)\n", $5, $2, $6}'
done

echo
echo "Pick a value in the middle, then: python make_specs.py --borderline-steps <N>"
