#!/usr/bin/env bash
# The 2x2: four campaigns, repeated, then the figure.
#
#   ./run_experiments.sh              # 3 repeats of each rung
#   REPEATS=5 ./run_experiments.sh    # more
#
# What does AuCaM add to IMPRESS-A that IMPRESS-A cannot already do for itself?
#
# The baseline is IMPRESS at FULL capability: its own `target_front` and
# `stagnation_limit` are untouched, so a run stops itself when it has what it
# was asked for and the campaign gives up on a type that stops improving.  No
# campaign manager is involved in the `none` arm beyond launching the runs.
# Anything a higher rung saves on top of that is a real saving.
#
#   none        IMPRESS-A alone, its own stagnation_limit untouched
#   cancel      + AuCaM cancels a run that is not paying (cancellation ALONE)
#   controller  + it also ends a run that HAS delivered, forgoing target_front
#   scheduler   + the bandit stops launching a type that does not pay
#   both        + both, which is also what says whether they interact
#
# Scored on DESIGNS that satisfied every bounded objective (IMPRESS's own
# `front_satisfying`), summed over runs -- not on runs that produced one. An arm
# that ends its runs early returns fewer designs per run and more runs per
# budget; counting runs hid that trade entirely.
#
# EVERY rung runs the SAME specs and scores designs the SAME way.  Only whether
# the controller acts on that score changes.  Compared on gpu-hours spent *and*
# on the design that came back, since spending less only counts if the science
# still landed.
set -u
cd "$(dirname "$0")"
mkdir -p results logs figures

REPEATS="${REPEATS:-3}"

# Whether to redraw the figures.  The committed ones come from the full sweep
# the README describes, and a spot check would replace them with something no
# text refers to.  "auto" draws only when results/ holds at least
# FIGURES_MIN_REPEATS runs of every arm the figure shows, whichever sweep they
# came from; FIGURES=1 always draws, FIGURES=0 never does.
FIGURES="${FIGURES:-auto}"
FIGURES_MIN_REPEATS="${FIGURES_MIN_REPEATS:-3}"
FIGURE_ARMS="none cancel controller scheduler both_cancel both"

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

SPECS_DIR="${SPECS_DIR:-}"
PY="${PY:-python}"

# UNUSED. Every arm runs at the NO_GOAL sentinel: the campaign is scored on what
# it returns for a fixed budget, so there is no target to reach and nothing here
# binds. Kept only because run_campaign.py still accepts the flag.
GOAL_N="${GOAL_N:-8}"

# The allocation every arm gets. The baseline has no campaign goal, so this is
# the only thing that stops it.
BUDGET="${BUDGET:-2.0}"
# Per-workflow limit. Leave empty for the config's 0.5, which never binds.
WF_LIMIT="${WF_LIMIT:-}"
# How often the controller decides. THIS MUST BE WELL BELOW A WORKFLOW'S
# DURATION. campaign.yaml ships 5.0, which suits Delta where a run takes hours;
# a mock run lasts about 1.4s, so at 5.0 the controller never once sees a
# workflow in flight and no per-cycle capability can fire. Measured on `prune`:
# 5.0 -> 0 decisions, 0.546 gpu-h; 0.2 -> 16 decisions, 0.294 gpu-h.
POLICY_INTERVAL="${POLICY_INTERVAL:-0.2}"
# How often a workflow emits its digest. The published numbers were measured at
# 1.0, which is what a --ladder run used to inherit before the rung's quality bar
# was resolved in time to be seen. The bar now asks for 0.05 -- a run steered per
# cycle, seen per cycle -- so the value is pinned here instead of inherited: it
# changes what the controller can see, and with it the result. Re-measure the
# whole sweep before changing it, and say which value a reported number used.
REPORT_INTERVAL="${REPORT_INTERVAL:-1.0}"

# The surrogate's run-to-run spread. At 3 the arms are step functions and
# `marginal` clears every time; at 6 it clears about 3 times in 5, which is what
# gives the scheduler something to weigh rather than merely exclude.
# 6, not 10: at 10 `dead_end` starts clearing its bars (27% in one run) and the
# three types stop meaning what they are named. At 6: high_yield 100%,
# marginal ~50-70%, dead_end 0%.
export IMPRESS_A_MOCK_SPREAD="${IMPRESS_A_MOCK_SPREAD:-6}"

# NOTE: no --seed. It pins ONE tool seed into every workflow's spec, which
# overrides the per-workflow replica seed and makes every instance of a type a
# bit-identical clone -- `marginal` then yields 100% or 0% and never in
# between. Repeats differ without it.

# Archive any previous sweep: plot_results.py averages by filename, so runs
# left over from older settings would quietly change the result.
# KEEP_RESULTS=1 adds to the existing sweep instead.
if [ -z "${KEEP_RESULTS:-}" ] && compgen -G "results/*.json" > /dev/null; then
    archive="results/archive-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$archive"
    mv results/*.json "$archive"/
    echo "archived the previous sweep to $archive"
fi

args=(--multi-arm --goal-n "$GOAL_N" --budget-gpu-hours "$BUDGET"
      --policy-interval-s "$POLICY_INTERVAL"
      --report-interval-s "$REPORT_INTERVAL")
[ -n "$WF_LIMIT" ] && args+=(--wf-gpu-limit "$WF_LIMIT")
[ -n "$SPECS_DIR" ] && args+=(--specs-dir "$SPECS_DIR")

# Print what this sweep is actually using. An exported IMPRESS_A_MOCK_SPREAD
# from an earlier shell overrides the default above silently, and two sweeps
# that look differently configured then return bit-identical numbers.
cat <<CFG
configuration
  specs        ${SPECS_DIR:-<impress default>}
  repeats      $REPEATS
  budget       $BUDGET gpu-hours per arm
  wf limit     ${WF_LIMIT:-<config default>}
  policy every $POLICY_INTERVAL s
  reports every $REPORT_INTERVAL s
  mock spread  $IMPRESS_A_MOCK_SPREAD
CFG

run() {  # run RUNG REPEAT
    local rung=$1 i=$2
    local tag="${rung}-r${i}"
    printf '%s  %-14s ' "$(date +%T)" "$tag"
    if "$PY" run_campaign.py "${args[@]}" --ladder "$rung" \
        --results-out "results/$tag.json" > "logs/$tag.log" 2>&1; then
        "$PY" - "results/$tag.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"gpu_h={d.get('gpu_hours')}  margin={d.get('best_front_margin')}  "
      f"good={d.get('good_designs')}  exit={d.get('exit')}")
EOF
    else
        echo "FAILED - see logs/$tag.log"
        grep -E 'Error|Traceback' "logs/$tag.log" | tail -2 | sed 's/^/    /'
    fi
}

# ARMS=cancel adds one arm to an existing sweep (with KEEP_RESULTS=1).
ARMS="${ARMS:-none cancel controller scheduler both_cancel both}"

for i in $(seq 1 "$REPEATS"); do
    for rung in $ARMS; do
        run "$rung" "$i"
    done
done

if draw_figures; then
    "$PY" plot_results.py
fi
