#!/usr/bin/env bash
# Three campaigns, repeated, then the figure.
#
#   ./run_experiments.sh              # 3 repeats of each
#   REPEATS=5 ./run_experiments.sh    # more
#
# What is a campaign goal worth?  AuCaM stops as soon as a surrogate is good
# enough; the comparison is the two ways you would run the same learners
# without a campaign manager:
#
#   goal          stop when the science is in
#   single-batch  one learner of each kind, take the best
#   unbounded     keep launching until the allocation is gone
#
# Compared on cpu-hours spent *and* on the surrogate they came back with,
# since spending less only counts if the goal was still reached.  Repeats
# matter: which learner crosses first varies, so one run cannot tell a saving
# from noise.
#
# Results land in results/, logs in logs/, the figure in figures/;
# runs/ is the learners' own working state.
set -u
cd "$(dirname "$0")"
mkdir -p results logs figures

REPEATS="${REPEATS:-3}"

# Archive any previous sweep first: results are averaged by filename, so a
# run left over from older settings would quietly change the result.
# KEEP_RESULTS=1 adds repeats to the existing sweep instead.
if [ -z "${KEEP_RESULTS:-}" ] && compgen -G "results/*.json" > /dev/null; then
    archive="results/archive-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$archive"
    mv results/*.json "$archive"/
    echo "archived the previous sweep to $archive"
fi

run() {  # run NAME REPEAT [extra args...]
    local name=$1 i=$2; shift 2
    local tag="${name}-r${i}"
    printf '%s  %-16s ' "$(date +%T)" "$tag"
    if python run_campaign.py --name "$tag" "$@" \
        --results-out "results/$tag.json" > "logs/$tag.log" 2>&1; then
        grep -oE 'spent=\{[^}]*\}' "logs/$tag.log" | tail -1
    else
        echo "FAILED — see logs/$tag.log"
        grep -E 'exit=|Error|Traceback' "logs/$tag.log" | tail -2 | sed 's/^/    /'
    fi
}

for i in $(seq 1 "$REPEATS"); do
    run goal      "$i"
    run single-batch "$i" --mode none
    run unbounded "$i" --mode budget
done

python plot_results.py
