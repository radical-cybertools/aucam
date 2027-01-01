#!/usr/bin/env bash
# IMPECCABLE with and without AuCaM: the same target, the same stage rules,
# the same evidence per compound, the same units -- only what AuCaM decides
# differs.  Repeated over seeds (each seed is another target protein).
#
#   ./run_experiments.sh                    # 5 seeds, up to 8 CPUs per stage
#   REPEATS=10 CPUS="2 4 8" ./run_experiments.sh
#
#   split  the mini-app: a coordinator and 120 units per target, no lending
#   pool   the same coordinators, sharing one pool of targets x 120 units
#   flood  + AuCaM launches: stages side by side, every qualifying compound at once
#   steer  + one compound at a time per target (a search), still the fixed threshold
#   rank0  + AuCaM promotes by P(lead) instead of the fixed threshold
#   rank   + the controller cancels fg runs that cannot pay off
#   full   + AuCaM scheduler: closest-to-a-lead first, CPUs sized to what is queued
#
# Every arm has the same units, the same stage rules and the same evidence, and
# ends with a confirmed lead for every target.  Results in results/, logs in logs/,
# the table on stdout, the figures in figures/ (plot_results.py).
set -u
cd "$(dirname "$0")"
: "${IMPECCABLE_DIR:?set IMPECCABLE_DIR to workflow-mini-apps/examples/agentic-impeccable}"
PY="${PYTHON:-python}"
mkdir -p results logs

REPEATS="${REPEATS:-5}"

# Whether to redraw the figures.  The committed ones come from the full sweep
# the README describes, and a spot check would replace them with something no
# text refers to.  "auto" draws only when results/ holds at least
# FIGURES_MIN_REPEATS runs of every arm the figure shows, whichever sweep they
# came from; FIGURES=1 always draws, FIGURES=0 never does.
FIGURES="${FIGURES:-auto}"
FIGURES_MIN_REPEATS="${FIGURES_MIN_REPEATS:-3}"
FIGURE_ARMS="split pool flood steer rank0"

draw_figures() {  # 0 (true) when the figures should be redrawn; says why not
    local arm n short=""
    case "$FIGURES" in
        1) return 0 ;;
        0) echo "figures not redrawn (FIGURES=0)"; return 1 ;;
    esac
    for arm in $FIGURE_ARMS; do
        n="$(compgen -G "results/$arm-c$FIGURE_CPUS-s*.json" | wc -l)"
        [ "$n" -ge "$FIGURES_MIN_REPEATS" ] || short="$short $arm:$((n))"
    done
    [ -z "$short" ] && return 0
    echo "figures not redrawn: fewer than $FIGURES_MIN_REPEATS runs of$short (FIGURES=1 to force)"
    return 1
}

# The most CPUs one stage workflow gets, one sweep for each.  It does not limit
# how many run at once, so the sweeps are not a comparison of capacities.
CPUS="${CPUS:-8}"
ARMS="${ARMS:-split pool flood steer rank0 rank full}"

if [ -z "${KEEP_RESULTS:-}" ] && compgen -G "results/*.json" > /dev/null; then
    archive="results/archive-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$archive"
    mv results/*.json "$archive"/
    echo "archived the previous sweep to $archive"
fi

args_for() {
    case "$1" in
        # --no-cancel on the two baselines: cancel defaults on in config.py and
        # _cancel() runs before the mode branch, so without it the mini-app arms
        # would carry AuCaM's P(lead) cancellation -- the rung `rank` adds.  It
        # never fired in either arm (0 cancels in 60 runs), so the published
        # numbers are unaffected; this keeps the ladder honest.
        split) echo "--mode split --no-pool --no-cancel --scheduler fifo" ;;
        pool)  echo "--mode split --no-cancel --scheduler fifo" ;;
        flood) echo "--mode steer --promote threshold --no-cancel --no-rate-limit --scheduler fifo" ;;
        steer) echo "--mode steer --promote threshold --no-cancel --scheduler fifo" ;;
        rank0) echo "--mode steer --promote rank --no-cancel --scheduler fifo" ;;
        rank)  echo "--mode steer --promote rank --scheduler fifo" ;;
        full)  echo "--mode steer --promote rank --scheduler impeccable" ;;
    esac
}

for cpus in $CPUS; do
  for seed in $(seq 1 "$REPEATS"); do
    for arm in $ARMS; do
      tag="${arm}-c${cpus}-s${seed}"
      if [ -s "results/$tag.json" ]; then continue; fi   # resume a stopped sweep
      printf '%s  %-20s ' "$(date +%T)" "$tag"
      # shellcheck disable=SC2046
      if "$PY" run_campaign.py --name "$tag" $(args_for "$arm") --seed "$seed" \
          --stage-cpus "$cpus" --summary '' \
          --results-out "results/$tag.json" > "logs/$tag.log" 2>&1; then
        grep -oE "'targets_with_lead': [0-9]+|'units_total': [0-9.]+|'time_to_goal_s': [0-9.]+" \
            "logs/$tag.log" | tr '\n' ' '
        echo
      else
        echo "FAILED — see logs/$tag.log"
        grep -E 'Error|Traceback' "logs/$tag.log" | tail -2 | sed 's/^/    /'
      fi
    done
  done
done

# The sweep the figures are drawn from, which is the one the README quotes.
# Not the first of CPUS: reordering that list would redraw the figures from
# another sweep and leave the README describing numbers no figure shows.
# Falls back to the first one swept, for a sweep that skips this one.
FIGURE_CPUS="${FIGURE_CPUS:-4}"
case " $CPUS " in
    *" $FIGURE_CPUS "*) ;;
    *) FIGURE_CPUS="${CPUS%% *}" ;;
esac

"$PY" summarize.py results
if draw_figures; then
    "$PY" plot_results.py results --out figures --cpus "$FIGURE_CPUS" \
        || echo "plot_results.py failed (pip install matplotlib?)"
fi
