#!/usr/bin/env bash
# The four arms and the oracle bound, repeated, then the figure.
#
#   ./run_experiments.sh              # 5 repeats of each
#   REPEATS=10 ./run_experiments.sh   # more
#
# Every arm gets the same targets, capacity and learners, and repeat i uses
# seed i in every arm, which sets the order the targets start in:
#
#   parallel             ROSE ParallelActiveLearner on each target, on an equal
#                        static share of the cpus, stopped as soon as one
#                        learner converges — ROSE doing everything it can
#   campaign-controller  AuCaM: equal cpus, the controller kills learners
#                        projected to be far behind
#   campaign-bandit      AuCaM: the bandit assigns the cpus
#   campaign-both        AuCaM: the bandit assigns, the controller kills
#   oracle               ROSE told the best strategy per target in advance:
#                        the bound on what any campaign could reach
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

run() {  # run TAG REPEAT ARGS...
    local tag="$1-r$2"; shift 2
    printf '%s  %-24s ' "$(date +%T)" "$tag"
    if python run_campaign.py "$@" --name "$tag" \
        --results-out "results/$tag.json" > "logs/$tag.log" 2>&1; then
        grep -oE 'exit_reason=[a-z_]+ spent=\{[^}]*\} wall=[0-9.]+' "logs/$tag.log" | tail -1
    else
        echo "FAILED — see logs/$tag.log"
        grep -E 'exit=|Error|Traceback' "logs/$tag.log" | tail -2 | sed 's/^/    /'
    fi
}

for i in $(seq 1 "$REPEATS"); do
    run parallel "$i" --mode parallel --seed "$i"
    for policy in controller bandit both; do
        run "campaign-$policy" "$i" --mode campaign --policy "$policy" --seed "$i"
    done
    run oracle "$i" --mode oracle --seed "$i"
done

python plot_results.py
