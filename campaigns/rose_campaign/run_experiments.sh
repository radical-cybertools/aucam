#!/usr/bin/env bash
# The three arms, repeated, then the figure.
#
#   ./run_experiments.sh              # 5 repeats of each
#   REPEATS=10 ./run_experiments.sh   # more
#
# Every arm gets the same targets, capacity, learners and per-learner
# max_iter, and repeat i uses seed i in every arm, which sets the order the
# targets start in (the capacity does not hold them all at once).  The
# learners' random draws are independent between arms:
#
#   selector  ROSE AlgorithmSelector on each target: every strategy to its
#             criterion or max_iter, then ROSE picks one
#   parallel  ROSE ParallelActiveLearner on each target, stopped as soon as
#             one learner converges — ROSE doing everything it can
#   campaign  AuCaM steering ROSE learners across all the targets
#
# A target counts as delivered only if its surrogate passes the same
# validation in every arm.  Results land in results/, logs in logs/, the
# figure in figures/; runs/ is the learners' own working state.
set -u
cd "$(dirname "$0")"
mkdir -p results logs figures

REPEATS="${REPEATS:-5}"

# Archive any previous sweep first: results are averaged by filename, so a
# run left over from older settings would quietly change the result.
# KEEP_RESULTS=1 adds repeats to the existing sweep instead.
if [ -z "${KEEP_RESULTS:-}" ] && compgen -G "results/*.json" > /dev/null; then
    archive="results/archive-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$archive"
    mv results/*.json "$archive"/
    echo "archived the previous sweep to $archive"
fi

run() {  # run MODE REPEAT
    local mode=$1 i=$2
    local tag="${mode}-r${i}"
    printf '%s  %-14s ' "$(date +%T)" "$tag"
    if python run_campaign.py --mode "$mode" --seed "$i" --name "$tag" \
        --results-out "results/$tag.json" > "logs/$tag.log" 2>&1; then
        grep -oE 'exit_reason=[a-z_]+ spent=\{[^}]*\}' "logs/$tag.log" | tail -1
    else
        echo "FAILED — see logs/$tag.log"
        grep -E 'exit=|Error|Traceback' "logs/$tag.log" | tail -2 | sed 's/^/    /'
    fi
}

for i in $(seq 1 "$REPEATS"); do
    for mode in selector parallel campaign; do
        run "$mode" "$i"
    done
done

python plot_results.py
