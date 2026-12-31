#!/usr/bin/env bash
# The four arms, repeated, then the figure.
#
#   ./run_experiments.sh              # 5 repeats of each
#   REPEATS=10 ./run_experiments.sh   # more
#
# Every arm gets the same targets, capacity and learners, and repeat i uses
# seed i in every arm, which sets the criterion's noise and the stalls:
#
#   rose                 ROSE alone (run_rose_baseline.py, no AuCaM): a
#                        ParallelActiveLearner per target on an equal static
#                        share of the cpus; a learner whose reading is under
#                        its threshold is validated in the background, and the
#                        target stops once a surrogate passes
#   campaign-controller  AuCaM: equal cpus, the controller kills learners
#                        whose curve levels off above the bar
#   campaign-bandit      AuCaM: the bandit sizes each learner's cpus
#   campaign-both        AuCaM: the bandit sizes, the controller kills
#
# A target counts as delivered only if its surrogate passes the same
# validation in every arm.  Results land in results/, logs in logs/, AuCaM's
# summaries in summaries/, the figure in figures/; runs/ is the learners' own
# working state.
set -u
cd "$(dirname "$0")"
mkdir -p results logs figures summaries

REPEATS="${REPEATS:-5}"

# Whether to redraw the figures.  The committed ones come from the full sweep
# the README describes, and a spot check would replace them with something no
# text refers to.  "auto" draws only when results/ holds at least
# FIGURES_MIN_REPEATS runs of every arm the figure shows, whichever sweep they
# came from; FIGURES=1 always draws, FIGURES=0 never does.
FIGURES="${FIGURES:-auto}"
FIGURES_MIN_REPEATS="${FIGURES_MIN_REPEATS:-3}"
FIGURE_ARMS="rose campaign-controller campaign-bandit campaign-both"

draw_figures() {  # 0 (true) when the figures should be redrawn; says why not
    local arm n short=""
    case "$FIGURES" in
        1) return 0 ;;
        0) echo "figures not redrawn (FIGURES=0)"; return 1 ;;
    esac
    for arm in $FIGURE_ARMS; do
        n="$(compgen -G "results/$arm-r*.json" | wc -l)"
        [ "$n" -ge "$FIGURES_MIN_REPEATS" ] || short="$short $arm:$((n))"
    done
    [ -z "$short" ] && return 0
    echo "figures not redrawn: fewer than $FIGURES_MIN_REPEATS runs of$short (FIGURES=1 to force)"
    return 1
}

# Archive any previous sweep first: results are averaged by filename, so a
# run left over from older settings would quietly change the result.
# KEEP_RESULTS=1 adds repeats to the existing sweep instead.
if [ -z "${KEEP_RESULTS:-}" ] && compgen -G "results/*.json" > /dev/null; then
    archive="results/archive-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$archive"
    mv results/*.json "$archive"/
    echo "archived the previous sweep to $archive"
fi

run() {  # run SCRIPT TAG REPEAT ARGS...
    local script="$1" tag="$2-r$3"; shift 3
    printf '%s  %-24s ' "$(date +%T)" "$tag"
    if python "$script" "$@" --name "$tag" \
        --results-out "results/$tag.json" > "logs/$tag.log" 2>&1; then
        grep -oE '(exit_reason=[a-z_]+ )?(delivered=\{[^}]*\} )?spent=\{[^}]*\} wall=[0-9.]+' \
            "logs/$tag.log" | tail -1
    else
        echo "FAILED — see logs/$tag.log"
        grep -E 'exit=|Error|Traceback' "logs/$tag.log" | tail -2 | sed 's/^/    /'
    fi
}

# ARMS picks which to run (default: all four), e.g. to rerun the campaign
# alone: KEEP_RESULTS=1 ARMS="controller bandit both" ./run_experiments.sh
ARMS="${ARMS:-rose controller bandit both}"

for i in $(seq 1 "$REPEATS"); do
    case " $ARMS " in *" rose "*) run run_rose_baseline.py rose "$i" --seed "$i" ;; esac
    for policy in controller bandit both; do
        case " $ARMS " in *" $policy "*) ;; *) continue ;; esac
        run run_campaign.py "campaign-$policy" "$i" --policy "$policy" --seed "$i"
    done
done

if draw_figures; then
    python plot_results.py
fi
