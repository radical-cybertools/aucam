#!/bin/bash
#
# ASD prototype campaign (design -> label -> ROME fine-tune -> promote) on Delta.
#
# Usage:
#   export WORK_DIR=<your_work_dir>
#   export SBATCH_ACCOUNT=<project>-delta-gpu
#   export ASD_DESIGN_SPEC=$WORK_DIR/IMPRESS/agent/campaigns/asd-smb-delta.yaml
#   export ASD_LABEL_SPEC=$WORK_DIR/IMPRESS/agent/campaigns/asd-labels-md.yaml
#   mkdir -p $WORK_DIR/campaign_manager/campaigns/asd_campaign/logs
#   sbatch campaigns/asd_campaign/delta_sbatch.sh
#
# Optional, and the reason to set them is that they OUTLIVE the job: the labels
# and the registry below default under $ASD_ROOT, which carries $SLURM_JOB_ID.
#   export ASD_LABEL_ROOT=$WORK_DIR/asd-runs/labels       # the corpus, across jobs
#   export ASD_REGISTRY_ROOT=$WORK_DIR/asd-runs/registry  # the manifests, across jobs
#
# THE DESIGN SPEC IS `asd-smb-delta.yaml`, AND THIS LINE NAMED
# `delta-small-molecule.yaml` UNTIL 2026-12-03 (asteer item 144). That one is
# the CONTROL ARM -- its own header says so: no anchor edge and no surrogate
# client, so it declares no `preorg_score` stage and MODEL B IS NEVER CONSULTED.
# A campaign launched from it would design, label, train and promote correctly
# and still answer nothing about the loop, because the loop's last edge was not
# in the run. Nothing raises; the run is simply about something else.
#
# `delta-label.yaml` was named here, in README.md and in run_campaign.py until
# 2026-11-25 and has never existed on any branch (asteer item 35). The label
# campaign is `asd-labels-md.yaml` on IMPRESS `asd-steering`, with
# `asd-labels-md-mock.yaml` as its laptop twin. Using the real one needs
# `label_input_param: md_label.design_dir` and a `score_key` among its three
# objectives; ~~campaign.yaml still carries the design chain's
# `score_designs.input_dir` / `complex_plddt`, which match neither file~~ --
# struck 2026-12-03: it carries `md_label.design_dir` and `induced_fit_risk`,
# both set by backlog 141.
#
# A CPU smoke run of the same control flow, no GPU and no Dragon:
#   export SBATCH_ACCOUNT=<project>-delta-cpu
#   export ASD_DESIGN_SPEC=$WORK_DIR/IMPRESS/agent/campaigns/mock-small-molecule-binding.yaml
#   export ASD_LABEL_SPEC=$ASD_DESIGN_SPEC
#   export ENGINE=concurrent TRAIN_IMPL=fake CONFIG=campaign_configs/campaign_smoke.yaml
#   sbatch --partition=cpu --gpus-per-node=0 campaigns/asd_campaign/delta_sbatch.sh
#
# ENGINE=dragon     → dragon -s run_campaign.py   (GPU partition; ROME needs Dragon)
# ENGINE=concurrent → python run_campaign.py      (CPU partition; TRAIN_IMPL=fake)
#
# --cpus-per-task IS THE CONCURRENCY CEILING, not a CPU budget. Dragon's Batch
# starts `Node.num_cpus // 2` workers per node, lowered to the physical cores
# the job's affinity actually allows (rhapsody backends/execution/dragon.py,
# _workers_per_node_for_affinity). One never-returning task holds one worker,
# and each resident stream is one. Measured on a gpuA100x4 node, job 24157731:
# 64 CPUs gives 32 workers and 28 free under a long hold; this line said 16,
# which is 8 physical cores and therefore 8 workers, leaving 5 once the three
# surrogate streams are up. A round submitted into a full pool is never placed
# while asyncflow still reports RUNNING -- the probe reproduced that failure on
# purpose at pool size 4. Raised to a whole node 2026-11-22.
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --time=04:00:00
#SBATCH --job-name=asd_campaign
#SBATCH --output=logs/asd_%j.out
# NO --error ON PURPOSE: with it unset, Slurm merges stderr into whatever
# --output resolves to, INCLUDING an --output given on the sbatch command line,
# which wins over this directive.  With both set, a command-line --output moved
# stdout and left stderr here -- so job 24993527's only diagnostic line sat in
# campaign_manager/logs/ while the log everyone was reading ended mid-header.

set -euo pipefail

ENGINE="${ENGINE:-dragon}"
TRAIN_IMPL="${TRAIN_IMPL:-rome}"

if [ "${ENGINE}" = "dragon" ]; then
    # After every Dragon program, including a crash or a timeout: leftovers stop
    # the next run from starting.  Either name may be the one this install ships.
    trap 'dragon-cleanup-deprecated 2>/dev/null || dragon-cleanup -s 2>/dev/null || true' EXIT
fi

# ── Sanity checks ─────────────────────────────────────────────────────────────
if [ -z "${SBATCH_ACCOUNT:-}${SLURM_JOB_ACCOUNT:-}" ]; then
    echo "WARNING: SBATCH_ACCOUNT is not set — the job may be charged to the default account."
fi
echo "Account : ${SLURM_JOB_ACCOUNT:-unknown}"
echo "Job ID  : ${SLURM_JOB_ID:-unknown}"
echo "Nodes   : ${SLURM_NNODES:-?} (${SLURM_JOB_NODELIST:-?})"
echo "ENGINE  : ${ENGINE}   TRAIN_IMPL: ${TRAIN_IMPL}"

: "${WORK_DIR:?WORK_DIR must be set — export WORK_DIR=<your_work_dir>}"
: "${ASD_DESIGN_SPEC:?ASD_DESIGN_SPEC must be set (an IMPRESS-A design YAML)}"
: "${ASD_LABEL_SPEC:?ASD_LABEL_SPEC must be set (an IMPRESS-A label YAML)}"

if [ "${ENGINE}" != "dragon" ] && [ "${TRAIN_IMPL}" = "rome" ]; then
    echo "ERROR: TRAIN_IMPL=rome needs ENGINE=dragon — 'import rome' requires the"
    echo "       Dragon runtime.  Use TRAIN_IMPL=fake for a non-Dragon run."
    exit 1
fi

# ENGINE picks the LAUNCHER; the design spec picks the BACKEND.  `run_campaign.py`
# builds the execution backend from `impress_backends(ASD_DESIGN_SPEC)`, so a spec
# that says `backend: concurrent` runs on a thread pool no matter what ENGINE says.
# Job 24534359 did exactly that: launched under Dragon, ran on a ProcessPoolExecutor,
# and spent four hours and 16 GPU-hours on about two seconds of work.  Four lines
# here turn that into an error before the allocation is touched.  grep rather than a
# YAML parser on purpose: this runs before the VE is active.
SPEC_BACKEND="$(grep -m1 -E '^backend:[[:space:]]' "${ASD_DESIGN_SPEC}" 2>/dev/null \
                | sed -E 's/^backend:[[:space:]]*//; s/[[:space:]]*(#.*)?$//')"
echo "SPEC BACKEND : ${SPEC_BACKEND:-<unset>}   (from ${ASD_DESIGN_SPEC##*/})"
if [ "${ENGINE}" = "dragon" ] && [ "${SPEC_BACKEND}" != "dragon" ]; then
    echo "ERROR: ENGINE=dragon but the design spec asks for backend '${SPEC_BACKEND:-<unset>}'."
    echo "       ENGINE only chooses the launcher.  The backend comes from the spec, so"
    echo "       this job would launch under Dragon and then run on a local pool — which"
    echo "       is what job 24534359 did for four hours.  Either point ASD_DESIGN_SPEC"
    echo "       at a spec whose 'backend:' is dragon (e.g. the *-dragon.yaml twin of a"
    echo "       mock spec), or set ENGINE=concurrent TRAIN_IMPL=fake for a local run."
    exit 1
fi

# ── Paths ─────────────────────────────────────────────────────────────────────
# $CM_DIR IS INHERITED, AND ON THIS ACCOUNT IT IS STALE BY DEFAULT.  `~/.bashrc`
# exports CM_DIR and IMPRESS_DIR pointing at /work/hdd, where this campaign has
# not lived since the checkouts moved to /work/nvme; `sbatch` exports the whole
# environment unless told otherwise, so a job submitted from an ordinary login
# shell inherits them.  Job 24993527 (2026-12-04) sourced this file from the
# retired hdd checkout, where it does not exist, and `set -e` ended a
# four-hour A100 allocation TEN SECONDS in with five lines of header and no
# explanation in the file being watched -- the one line that said why went to
# stderr, and the --error directive below had sent that somewhere else.
#
# It REFUSES rather than falling back to ${WORK_DIR}/campaign_manager.  A launcher
# that quietly runs a different checkout than the operator named is the failure
# that cost jobs 24877098 and 24981542, and this file already says of AMBERHOME
# that a guess which fails and carries on is how a setup script lies.
CM_DIR="${CM_DIR:-${WORK_DIR}/campaign_manager}"
CAMPAIGN_DIR="${CM_DIR}/campaigns/asd_campaign"
echo "CM_DIR      : ${CM_DIR}"
if [ ! -r "${CAMPAIGN_DIR}/delta_env_setup.sh" ]; then
    echo "ERROR: no delta_env_setup.sh under CM_DIR=${CM_DIR}."
    echo "       Looked for ${CAMPAIGN_DIR}/delta_env_setup.sh and it is not readable."
    echo "       CM_DIR is INHERITED, and ~/.bashrc on this account exports a stale"
    echo "       /work/hdd value into every login shell, which sbatch then forwards."
    echo "       Submit with it cleared:  unset IMPRESS_DIR CM_DIR   (probes/e6_run.sh"
    echo "       does this at line 37, which is why runs through it have never hit it),"
    echo "       or export CM_DIR at the checkout you mean."
    exit 1
fi
# shellcheck source=delta_env_setup.sh
source "${CAMPAIGN_DIR}/delta_env_setup.sh"
if [ ! -d "${VE}" ]; then
    echo "ERROR: VE not found at ${VE}.  Run: bash ${CAMPAIGN_DIR}/delta_env_setup.sh"
    exit 1
fi

# Everything the campaign writes, on the shared filesystem: the corpus is the
# handoff between workflows and the checkpoints are read by a later launch, so
# neither may live in a node-local directory.
ASD_ROOT="${ASD_ROOT:-${WORK_DIR}/asd-runs/${SLURM_JOB_ID:-local}}"
RUN_ROOT="${ASD_ROOT}/runs"
CORPUS="${CORPUS:-${ASD_ROOT}/corpus}"          # keep across jobs to carry records over
CHECKPOINTS="${CHECKPOINTS:-${ASD_ROOT}/checkpoints}"
AUCAM_CKPT="${ASD_ROOT}/aucam_ckpt"
# THE TWO ROOTS THE OTHER SIDE READS, exported because that is how it reads them
# (asteer item 144, fixed 2026-12-03). `run_asd_surrogates_rome.py:180-181` takes
# the label store from $ASD_LABEL_ROOT and publishes its ModelManifests into
# $ASD_REGISTRY_ROOT; `run_campaign.py` defaults `--label-store` and (since the
# same item) `promotion.registry_root` to the same two. This script set neither
# and passed neither, and NEITHER OMISSION RAISES: with no store the campaign
# logs "label: no label store configured, so this measurement reaches no
# trainer" and runs the design and label halves to the wall anyway; with no
# registry root it promotes inside <run_root>/registry, which nothing publishes
# into, so the gate is handed no candidate and reports INSUFFICIENT_EVIDENCE for
# a corpus that was never the problem. Two silences one layer apart.
#
# `${ASD_ROOT}` carries $SLURM_JOB_ID, so these default to PER-JOB directories;
# export either one to a path you keep and the next job starts from the labels
# this one bought -- the other half of the ddict-lifetime problem ROME's
# `refresh` closed (asteer item 143). `:-` and not `=`, so an export wins.
export ASD_LABEL_ROOT="${ASD_LABEL_ROOT:-${ASD_ROOT}/labels}"
export ASD_REGISTRY_ROOT="${ASD_REGISTRY_ROOT:-${ASD_ROOT}/registry}"
# The campaign's own log, beside its results rather than in the job's error file.
# Under `dragon -s` the head process's stderr never reaches `asd_<jobid>.err`, so
# this is where the campaign's log actually survives — see run_campaign.py's
# --log-file and asteer row 85.
CAMPAIGN_LOG="${ASD_ROOT}/campaign.log"
# BACKLOG 166'S INSTRUMENT, AND IT GOES OUTSIDE THE RUN ROOT ON PURPOSE. One of that row's
# measurements is that in all six silent runs *the newest file anywhere under the run root is
# `campaign.log` itself*; a watchdog writing every 30 s under there would destroy the next
# instance of that measurement while claiming to investigate it. `logs/` is the job's own
# directory, beside `asd_<jobid>.out`, and is not under `${ASD_ROOT}`.
WATCHDOG_LOG="${CAMPAIGN_DIR}/logs/asd_${SLURM_JOB_ID:-local}.watchdog"
# Where `faulthandler` writes its periodic all-thread stacks -- same directory, same reason.
STACK_DUMP="${CAMPAIGN_DIR}/logs/asd_${SLURM_JOB_ID:-local}.stacks"
# asteer row 111: the GPU-busy share of billed GPU time. The four-arm production run measured
# it (`delta_gpu_run.sh:531`) and found 76-82% of 64 billed GPU-hours had no GPU work in
# flight; THIS campaign has never sampled it at all, so the same figure for the anchored chain
# is unknown. Same directory and the same reason as the two above: outside the run root.
GPU_SAMPLE="${CAMPAIGN_DIR}/logs/asd_${SLURM_JOB_ID:-local}.gpusample.csv"
# asteer row 198: the engine's `local` thread pool writes its own state here on each change
# (`impress_a.exec.backend.SaturationPool`, which reads `ASD_POOL_STATE`), and the watchdog
# prints it on every sample. That pool holds every tool adapter of every inner campaign for its
# whole life, so it is the campaign's concurrency ceiling, and in `25179321` it was full for 22
# minutes while `campaign.log` kept growing. Same directory and same reason as the three above.
POOL_STATE="${CAMPAIGN_DIR}/logs/asd_${SLURM_JOB_ID:-local}.poolstate.json"
export ASD_POOL_STATE="${POOL_STATE}"
# asteer Q3b: each surrogate stream's own process writes `<prefix>.<stream>.<index>.json` every
# 5 s (`rome.StreamHeartbeat`): the loop's step and its age, and the loop thread's stack beside
# it once a step is stuck 60 s. In `25249809` the stream stopped answering at 28.4 min with zero
# failed reads and nothing said where. The DRIVER reads this variable (`streams.STREAM_STATE_ENV`)
# and carries the prefix to the stream in its pickled config. Same directory, same reason.
STREAM_STATE="${CAMPAIGN_DIR}/logs/asd_${SLURM_JOB_ID:-local}.stream"
export ASD_STREAM_STATE="${STREAM_STATE}"
CONFIG="${CONFIG:-campaign_configs/campaign.yaml}"
# `${CAMPAIGN_DIR}/logs` is in the list because all four instruments above write there and
# NOTHING created it: it has existed only because `--output` points at it and the submitter
# was told to `mkdir` it (line 10). A backgrounded `nvidia-smi > ...` into a missing directory
# fails silently, which is the "armed and writing nothing" shape item 176 already met once.
mkdir -p "${RUN_ROOT}" "${CORPUS}" "${CHECKPOINTS}" "${AUCAM_CKPT}" \
         "${ASD_LABEL_ROOT}" "${ASD_REGISTRY_ROOT}" "${CAMPAIGN_DIR}/logs"

# ── System libraries ──────────────────────────────────────────────────────────
# Resolved by asteer, not written down here. These three paths were hardcoded
# until 2026-11-25, when all three turned out to name directories Delta had
# removed -- HPC SDK 25.3/CUDA 12.8, MPICH 8.1.32, libfabric 1.22.0 -- and a
# stale FAB_LIB is only ever discovered as a hang, because `dragon-config add`
# does not validate the path it stores. `asteer` is the repo all five
# checkouts already share, so the search and its fatal check live there and
# every launcher sources the one copy.
# shellcheck source=/dev/null
source "${ASTEER_DIR}/site/delta_paths.sh"

# ── Thread limits ─────────────────────────────────────────────────────────────
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

unset SLURM_EXPORT_ENV
# Dragon does not pass --overlap to the steps it issues, so without this its
# steps collide with the batch step at "job step creation temporarily
# disabled". The M0/M2 probes have carried it since job 24400895; this script
# never had it, and has also never run.
export SLURM_OVERLAP=1
export PYTHONUNBUFFERED=1
source "${VE}/bin/activate"

if [ "${ENGINE}" = "dragon" ]; then
    asd_dragon_config_ofi
fi

echo ""
echo "Python     : $(python --version)"
# Origin rather than version, through the helper delta_env_setup.sh defines:
# both middleware placement branches declare 0.7.0, the release's own version,
# so a log line reading `asyncflow : 0.7.0` says nothing about which one ran.
# This log is what a measurement gets written up from, so it has to say.
echo "asyncflow  : $(asd_middleware_origin radical.asyncflow)"
echo "rhapsody   : $(asd_middleware_origin rhapsody-py)"
echo "dragon     : $(asd_middleware_origin dragonhpc)"
echo "impress-a  : $(python -c 'import impress_a; print(getattr(impress_a, "__version__", "installed"))')"
# THE MD STACK, ASKED ON THE COMPUTE NODE. delta_env_setup.sh asks these same
# three questions, but its verification block sits below the sourced-early-
# return, so a job that sources the file prints only the banner -- AMBERHOME,
# which is where tleap was *told* to be rather than where it resolved, and no
# platform list at all. A login node's platform list is not a compute node's:
# CUDA appears only where libcuda does. Asked here, this job log answers
# asteer rows 77 and 82 by itself, which is what M2 is for.
echo "openmm     : $(python -c 'import openmm; print(openmm.__version__)' 2>/dev/null || echo MISSING)"
echo "  platforms: $(python -c 'import openmm; print(", ".join(openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())))' 2>/dev/null || echo MISSING)"
echo "tleap      : $(
    if [ -n "${AMBERHOME:-}" ] && [ -x "${AMBERHOME}/bin/tleap" ]; then
        echo "${AMBERHOME}/bin/tleap (from AMBERHOME)"
    elif command -v tleap >/dev/null 2>&1; then
        echo "$(command -v tleap) (from PATH)"
    else
        echo "MISSING -- md_label cannot build a system"
    fi)"
# The real chain's two, reported the same way and for the same reason: where a
# thing resolved, not where it was meant to be.  Both are MISSING on a mock-chain
# run and that is not a failure -- `mock_*` tools need neither.
echo "boltz      : $(command -v boltz 2>/dev/null || echo 'MISSING -- real chain only')"
# `find_spec`, not `import`: importing PyRosetta loads a 1.7 GB library and
# initialises a process-global singleton, and a banner has no business doing
# either.  This answers the only question a banner should ask -- is it there,
# and which one.
#
# A heredoc rather than `python -c '...'`, because the obvious one-liner cannot
# be written: the Python needs double quotes, it sits inside a single-quoted
# bash string inside a double-quoted `$(...)`, and the escaping that survives
# `bash -n` produces a SyntaxError that `2>/dev/null` then hides -- reporting
# MISSING for a package that is installed.  Caught by running it; not by reading it.
# `|| true` IS LOAD-BEARING.  This script runs under `set -e`, and an assignment
# from a command substitution that exits non-zero aborts it -- so without this,
# a VE with no PyRosetta (which is every mock-chain VE) would kill the job at the
# banner, before a single task ran.  Verified by running it under `set -e` both
# ways, because the first version of this line passed `bash -n` and still did the
# wrong thing.
PYROSETTA_WHERE="$(python - <<'PY' 2>/dev/null || true
import importlib.metadata as md
import importlib.util as iu
spec = iu.find_spec("pyrosetta")
print(f'{spec.origin.rsplit("/", 2)[0]} ({md.version("pyrosetta")})' if spec else "")
PY
)"
echo "pyrosetta  : ${PYROSETTA_WHERE:-MISSING -- real chain only}"
echo ""
echo "DESIGN_SPEC : ${ASD_DESIGN_SPEC}"
echo "LABEL_SPEC  : ${ASD_LABEL_SPEC}"
echo "CONFIG      : ${CONFIG}"
echo "ASD_ROOT    : ${ASD_ROOT}"
echo "LOG         : ${CAMPAIGN_LOG}"
echo "CORPUS      : ${CORPUS}  ($(ls "${CORPUS}"/records.jsonl 2>/dev/null | wc -l) existing record file(s))"
echo ""

# ── Run ───────────────────────────────────────────────────────────────────────
cd "${CAMPAIGN_DIR}"
rm -f ddict_orc* asyncflow.session*.telemetry.jsonl 2>/dev/null || true

ARGS=(
    --design-spec    "${ASD_DESIGN_SPEC}"
    --label-spec     "${ASD_LABEL_SPEC}"
    --config         "${CONFIG}"
    --run-root       "${RUN_ROOT}"
    --corpus         "${CORPUS}"
    # NOT the corpus above. `--corpus` is this campaign's own provenance of
    # labelled designs (records.jsonl); `--label-store` is the asteer.labels
    # queue the three ROME surrogates consume. Passed explicitly rather than
    # left to the $ASD_LABEL_ROOT default, so the job's own "Running:" line
    # says which store it used and a reader need not know the default.
    --label-store    "${ASD_LABEL_ROOT}"
    --checkpoints    "${CHECKPOINTS}"
    --checkpoint-dir "${AUCAM_CKPT}"
    # ~~--train-impl "${TRAIN_IMPL}"~~ -- REMOVED 2026-12-04. `run_campaign.py`
    # dropped the flag with the training round (backlog 127, cm c9368ab,
    # 2026-12-02) and said so in a struck-through comment where it used to be;
    # this array was never updated, so every launch since has passed a flag
    # argparse refuses. JOB 24906887 IS WHAT THAT COSTS: an A100 node, four
    # GPUs, refused in 26 seconds by `error: unrecognized arguments:
    # --train-impl rome`, and reported COMPLETED 0:0 because the campaign is
    # invoked under `|| true`. Four empty directories and a zero-line log.
    # TRAIN_IMPL is kept above: it still drives the ENGINE sanity check, which
    # is about whether `import rome` can work at all, not about this flag.
    --name           "asd-${SLURM_JOB_ID:-local}"
    --log-file       "${CAMPAIGN_LOG}"
    # Backlog 166. `run_campaign.py` arms the dumps whatever this says -- it would default to
    # `${CAMPAIGN_LOG}.stacks`, which is under `${ASD_ROOT}` -- and naming it here is what puts
    # them outside the run root beside the watchdog.
    --stack-dump     "${STACK_DUMP}"
    --verbose
)

# ── Backlog 166: the watchdog ─────────────────────────────────────────────────
# `faulthandler` says what the driver's threads were DOING; this says whether the
# process was running at all, which is the first fork in that row's candidate tree
# and the half a Python-level instrument cannot answer -- a process in `T` or `D`
# has no Python to dump. It also gives the ddict tracebacks a clock: they reach
# stdout UNTIMESTAMPED, so nothing on disk currently brackets them against the
# silence.
#
# THE PID COMES FROM `campaign.log`, NOT FROM `$!`. Under `dragon -s` the shell's
# `$!` is dragon's launcher, not the driver -- and `LOG_FORMAT` carries
# `%(process)d` on every line, which is exactly how backlog 166 identified pids
# 2940254 and 810388 after the fact. Reading it off the log works under both
# engines and needs no cooperation from either.
mkdir -p "$(dirname "${WATCHDOG_LOG}")"
# ── BACKLOG 183: THE COMPLEMENTARY FAILURE CLASS, AND ITS THRESHOLDS ──────────────────────
# 166/176 detect a driver that STOPS LOGGING. Job 25116081 was the complement: the driver
# logged a [BANDIT]/[POLICY]/[SPEND] heartbeat every 2-5 s for the full four hours (24 227
# lines, the last 1 s before the wall) while EVERY inner campaign was dead from minute 36 of
# 240 and no GPU ran anything after minute 36.8. `wc -l` grew on all 482 samples, so `stall`
# never reached STALL_FIRE and `asd_25116081.stacks` is 0 bytes. The instrument could not see
# it, which is why it is unattributed.
#
# EVERY NUMBER BELOW COMES FROM THAT RUN, measured and not chosen:
#   GPU_ROWS    240 rows = 60 rounds x 4 GPUs = 10 min. Longest live-phase all-idle stretch
#               was 3.33 min, so 3x.
#   WORK_HARD   80 polls = 40 min, the GPU-BLIND escape hatch: a hang that spins a CUDA
#               kernel would hide behind an idle-only test, so idle is a TIER not a GATE.
#   WORK_AGAIN  60 polls = 30 min. The stall ran 202 min and one dump cannot say whether a
#               frame moved.
#   WORK_MAX    6. Backlog 176 died on dump 52, so this is 12% of a measured lethal dose.
#
# ── WORK_FIRE REMEASURED 2026-12-09, 30 -> 24, AND THE OLD MARGIN WAS GONE (asteer 193) ───
# ~~WORK_FIRE 30 polls = 15 min, 1.7x the 8.7 min longest live-phase gap between
# `tasks.jsonl` writes~~ -- 8.7 min was job 25116081 alone, and TWO LATER JOBS BEAT IT:
# 9.60 min in 25139314, and 15.08 min in 25143064 (22:18:55 -> 22:34:00). That last gap is
# LEGITIMATE: only the two md_labels were running, each writing nothing for its whole
# 21.5 min. So 15 min was 0.99x the longest legitimate gap, not 1.7x, and the ONLY thing
# standing between the soft tier and a false dump was the GPU gate.
#
# A 1 ns md_label writes NOTHING to `tasks.jsonl` for ~21 min, so no threshold on that file
# can tell a dead label from a live one. THE GPU SAMPLER CAN, and in 25143064 it separated
# them cleanly: longest live-phase all-idle stretch 3.00 min, against 13.83 min continuous
# all-idle in the dead window. So WORK_FIRE is now sized off the GPU GATE and not off the
# task gap: 24 polls = 12 min, just past GPU_ROWS' own 10 min window (below which
# `gpubusy=0` cannot yet be true, so a lower number cannot fire anyway) and 4x the 3.00 min
# the gate must tolerate.
#
# WHY IT MATTERS: 25143064's dead window ran 15.43 min (16:34:40 -> the wall), so at 30
# polls the soft tier came due at 16:49:40 -- the watchdog's LAST sample before the job
# ended. It was one poll from firing and 15.5 min of allocation died unrecorded. At 24 it
# fires at 16:46:40, with 3.4 min of wall left to take a stack.
#
# WORK_HARD IS LEFT AT 80 DELIBERATELY. Lowering it is what would make the hard tier
# reachable in a one-hour leg, and it is also what would false-fire: it is GPU-blind, so a
# legitimate 1 ns label's 21.5 min of silence is only 1.9x from it already. A 5 ns label
# (40-66 min of wall, writing nothing) WOULD BLOW THROUGH 40 min -- see asteer 193; that is
# to be resolved BEFORE any 5 ns leg, and not by moving this number alone.
#
# Worst case: <=2 dumps in an hour, <=6 in four hours, and 0 on a healthy run -- healthy
# needs 12 min of zero task rows while active>0 and every GPU idle for ~~10~~ 5 of them, and
# 15.08 and 3.20 minutes do not coincide.
#
# ── GPU_ROWS 240 -> 120 ON 2026-12-10, AND THE PARAGRAPH ABOVE ALREADY SAID WHY ─────────────
# The block above is right that the GPU GATE, not WORK_FIRE, is what a lower number runs into:
# "below which `gpubusy=0` cannot yet be true, so a lower number cannot fire anyway". Job
# 25153700 proved it. Its dead window was 10.8 min, the work clock had been due since 14 min
# before the end (tasks.jsonl froze at 23:49:52) -- and the detector stayed silent because
# `gpubusy=0` needs a FULL 240-row window, which only completed ~36 s before the wall.
# `asd_25153700.stacks` is 0 bytes, which is the same gap item 183 was opened with: FOUR jobs
# of four have now ended in a dead window and not one has produced a stack.
#
# 120 rows / 4 GPUs = 30 sampler rounds x 10 s = 5.0 min of history, against 240's 10.0 min.
#
# SIZED FROM MEASUREMENT, over every ASD gpusample.csv on disk. Longest all-GPU-idle stretch
# EXCLUDING each job's trailing dead window -- i.e. the longest stretch the gate must
# tolerate -- is 3.2 / 2.2 / 3.0 / 2.5 min (25116081 / 25139314 / 25143064 / 25153700). The
# trailing dead windows are 202.7 / 9.3 / 13.8 / 10.8 min. That is a CLEAN SEPARATION:
# legitimate <= 3.2 min, dead >= 9.3 min, and 5.0 min sits in the gap at 1.56x the longest
# legitimate and 0.54x the shortest dead.
#
# WHAT IT COSTS, SAID PLAINLY: the gate's margin over a legitimate all-idle stretch thins from
# 3.3x to 1.56x. That margin is the only thing protecting a legitimate 15.08 min task-row gap
# (a healthy 1 ns md_label writes nothing for its whole leg) from the 12 min WORK_FIRE, which
# is BELOW it. A design chain whose CPU-only stages lengthen -- packmin/fastrelax/filter_shape
# are Rosetta on CPU, measured at ~50 s per lineage on /work/nvme -- is what would eat it.
# Re-measure the longest legitimate all-idle stretch before lowering this again.
#
# WITH 120: 25153700 fires at ~00:08:58, 5.6 min before the wall, with time to take a stack.
# WORK_FIRE STAYS AT 24 because it was never the binding constraint here -- its clock had been
# due for 7 min when the gate finally opened.
_WD_POLL_S=30
_WD_WORK_FIRE=24
_WD_WORK_HARD=80
_WD_WORK_AGAIN=60
_WD_WORK_MAX=6
# was 240 (10.0 min) until 2026-12-10; see the block above. NO trailing comment on this
# line: tests/test_watchdog_workstall.py's `_shipped()` matches `^VAR=(\d+)$`.
_WD_GPU_ROWS=120
# Overridable ONLY off a compute node, so the login-node test can compress time with no way
# for `WORK_FIRE=3` to leak into a production submission as a dump storm. The header below
# records whatever was used, because a silent override is a lie about which numbers ran.
if [ -z "${SLURM_JOB_ID:-}" ]; then
    _WD_POLL_S="${ASD_WD_POLL_S:-${_WD_POLL_S}}"
    _WD_WORK_FIRE="${ASD_WD_WORK_FIRE:-${_WD_WORK_FIRE}}"
    _WD_WORK_HARD="${ASD_WD_WORK_HARD:-${_WD_WORK_HARD}}"
    _WD_WORK_AGAIN="${ASD_WD_WORK_AGAIN:-${_WD_WORK_AGAIN}}"
    _WD_WORK_MAX="${ASD_WD_WORK_MAX:-${_WD_WORK_MAX}}"
    _WD_GPU_ROWS="${ASD_WD_GPU_ROWS:-${_WD_GPU_ROWS}}"
fi
# asteer row 198: one sample of the `local` pool's state file, as four tokens so the column count
# never changes -- `pool=<busy>/<workers> q=<queued> oldest=<task>@<age>s sat=<0|1>`, or all `-`
# before the first write. The file is flat one-line JSON written by `SaturationPool`, read with
# `sed` so the watchdog spawns no interpreter. The AGE is computed here, from the oldest task's
# absolute start: during a wedge nothing starts or ends to rewrite the file, so a written age
# would freeze at onset exactly when it matters. `q` is the count at the file's last write.
# One token per stream heartbeat file: `<stream>:<STATUS>:<step>@<age>s:hb<since>s`, where
# <age> is how long the loop has been in <step> (live, from the absolute start, so it keeps
# growing through a hang nobody rewrites) and <since> is how old the file is -- a stale file
# means the stream's process stopped writing. `stream=-` when there is none.
_stream_col() {
    local f s name st step since at now out="" age hb
    now="$(date +%s)"
    for f in "${STREAM_STATE:-/nonexistent}".*.json; do
        [ -s "${f}" ] || continue
        s="$(head -c 4096 "${f}" 2>/dev/null || true)"
        name="$(printf '%s' "${s}" | sed -n 's/.*"stream": "\([^"]*\)".*/\1/p')"
        st="$(printf '%s' "${s}" | sed -n 's/.*"status": "\([^"]*\)".*/\1/p')"
        step="$(printf '%s' "${s}" | sed -n 's/.*"step": "\([^"]*\)".*/\1/p')"
        since="$(printf '%s' "${s}" | sed -n 's/.*"step_started_at": \([0-9]*\).*/\1/p')"
        at="$(printf '%s' "${s}" | sed -n 's/.*"at": \([0-9]*\).*/\1/p')"
        case "${since}" in (''|*[!0-9]*) age="-" ;; (*) age="$(( now - since ))" ;; esac
        case "${at}" in (''|*[!0-9]*) hb="-" ;; (*) hb="$(( now - at ))" ;; esac
        name="${name//[^A-Za-z0-9_.-]/_}"; st="${st//[^A-Za-z_]/_}"; step="${step//[^A-Za-z_]/_}"
        out="${out:+${out},}${name:--}:${st:--}:${step:--}@${age}s:hb${hb}s"
    done
    echo "stream=${out:--}"
}

_pool_col() {
    local f="${POOL_STATE:-}" s="" busy wk q old since sat age="-"
    if [ -z "${f}" ] || [ ! -s "${f}" ]; then
        echo "pool=- q=- oldest=- sat=-"; return 0
    fi
    s="$(head -c 4096 "${f}" 2>/dev/null || true)"
    busy="$(printf '%s' "${s}" | sed -n 's/.*"busy": \([0-9]*\).*/\1/p')"
    wk="$(printf '%s' "${s}" | sed -n 's/.*"workers": \([0-9]*\).*/\1/p')"
    q="$(printf '%s' "${s}" | sed -n 's/.*"queued": \([0-9]*\).*/\1/p')"
    old="$(printf '%s' "${s}" | sed -n 's/.*"oldest": "\([^"]*\)".*/\1/p')"
    old="${old//[^A-Za-z0-9_.:-]/_}"   # one token, whatever a task was called
    since="$(printf '%s' "${s}" | sed -n 's/.*"oldest_started_at": \([0-9]*\).*/\1/p')"
    # `sat` is the held EPISODE when the pool reports one (IMPRESS Q3a: it stays open through a
    # hand-off at the threshold, so this column does not flicker between samples), else the
    # instantaneous fact from a pool that predates it. A wedge holds both, so a dead window
    # reads sat=1 either way.
    case "${s}" in
        (*'"episode_open": true'*) sat=1 ;;
        (*'"episode_open": false'*) sat=0 ;;
        (*'"saturated": true'*) sat=1 ;;
        (*'"saturated": false'*) sat=0 ;;
        (*) sat="-" ;;
    esac
    case "${since}" in (''|*[!0-9]*) ;; (*) age="$(( $(date +%s) - since ))" ;; esac
    echo "pool=${busy:--}/${wk:--} q=${q:--} oldest=${old:--}@${age}s sat=${sat}"
}
_watchdog() {
    local pid="" waited=0 line
    {
        echo "# asd watchdog, backlog 166 -- 30 s samples, job ${SLURM_JOB_ID:-local}"
        echo "# started $(date -Is) on $(hostname)"
        echo "# columns: iso_time pid stat etimes cputime pcpu rss_kb threads wchan log_lines shm_kb" \
             "work_mtime work_age_s active gpu_busy wstall pool q oldest sat"
        echo "# thresholds: poll=${_WD_POLL_S}s work_fire=${_WD_WORK_FIRE} work_hard=${_WD_WORK_HARD}" \
             "work_again=${_WD_WORK_AGAIN} work_max=${_WD_WORK_MAX} gpu_idle_rows=${_WD_GPU_ROWS}"
    } >> "${WATCHDOG_LOG}"
    # The log does not exist until the driver has configured logging, which is a
    # few seconds in. Five minutes is generous and bounded; giving up is reported.
    while [ -z "${pid}" ] && [ "${waited}" -lt 300 ]; do
        sleep 2; waited=$((waited + 2))
        [ -s "${CAMPAIGN_LOG}" ] || continue
        # `LOG_FORMAT` is "%(asctime)s %(levelname)-7s %(process)d ...", and asctime carries a
        # SPACE -- "2026-12-07 10:03:21,553 INFO 3681037 asd: ..." -- so the pid is field FOUR.
        # Checked against a real log rather than counted off the format string.
        pid="$(awk 'NF>=4 {print $4; exit}' "${CAMPAIGN_LOG}" 2>/dev/null || true)"
        case "${pid}" in (''|*[!0-9]*) pid="" ;; esac
    done
    if [ -z "${pid}" ]; then
        echo "$(date -Is) NO-PID: no numeric pid in ${CAMPAIGN_LOG} after ${waited}s" \
            >> "${WATCHDOG_LOG}"
        return 0
    fi
    echo "$(date -Is) WATCHING pid=${pid}" >> "${WATCHDOG_LOG}"
    # Backlog 176: this watchdog is now the TRIGGER for the stack dump, not just a record of
    # the silence. The driver arms `faulthandler` on SIGUSR1 and no longer on a repeat timer,
    # because the timer walks every Python thread's frame chain while those threads run and
    # killed job 25094107 on its 52nd dump -- one dead run in two, measured. Firing on an
    # observed stall means the frames are walked once per stall and never on a healthy run.
    #
    # STALL_FIRE=2 is 60 s with no new line, and the number comes from the thing being
    # measured: `campaign.log` carries a 5-second [POLICY]/[SPEND] heartbeat, so this is twelve
    # missed heartbeats. STALL_AGAIN=20 re-fires every 10 minutes while the stall persists --
    # 166's silences ran 10-31 minutes, so a single dump would not show whether it moved.
    local prev_lines=-1 lines=0 stall=0
    local -i STALL_FIRE=2 STALL_AGAIN=20
    # Backlog 183's counters. `wnext` is the next `wstall` at which a dump is due.
    local prev_work=0 work=0 work_age=-1 act=-1 gpubusy="-"
    local wstall=0 wdumps=0 wcapped=0 wnext="${_WD_WORK_FIRE}"
    while kill -0 "${pid}" 2>/dev/null; do
        line="$(ps -o stat=,etimes=,time=,pcpu=,rss= -p "${pid}" 2>/dev/null | tr -s ' ')"
        lines="$(wc -l < "${CAMPAIGN_LOG}" 2>/dev/null || echo 0)"
        # THE LIVENESS SIGNAL IS `tasks.jsonl` AND NOTHING ELSE UNDER `provenance/`, and the
        # alternatives were dropped by measuring them against 25116081's own run root rather
        # than by argument. Newest mtime across its 12 run dirs: tasks.jsonl 23:42:21, frozen
        # for the remaining 202 min -- while transitions.jsonl, results.jsonl,
        # executions.jsonl and stages.jsonl ALL read 02:25:28, because a dead inner campaign
        # appends `campaign_ended: completed` at its cancellation and so touches four of the
        # five files. A newest-mtime-under-`provenance/` detector would have reported life all
        # night and scored 0 stalls exactly like the one above: a SECOND BLIND INSTRUMENT.
        # Task rows are written only when work actually lands, and a campaign that does
        # nothing never creates the file at all -- hence the `work > 0` warmup guard, since
        # the first task row of 25116081 landed 5.6 min after the driver started.
        # 13 stats per poll, no file reads. Every substitution is guarded: this runs as a
        # background subshell under `set -euo pipefail` (:70), where one unguarded non-zero
        # exit -- a failing `stat`, a `sort | head` SIGPIPE -- would end the loop and leave
        # the job running blind with the watchdog log simply stopping.
        work="$( { stat -c %Y "${RUN_ROOT}"/*/provenance/tasks.jsonl 2>/dev/null || true; } \
                 | sort -rn | head -1 || true)"
        case "${work}" in (''|*[!0-9]*) work=0 ;; esac
        if [ "${work}" -gt 0 ]; then work_age=$(( $(date +%s) - work )); else work_age=-1; fi
        # `cycle: active=` and not a bare `active=`: the campaign also logs
        # `re-enqueued_active=`. 200 lines is ~2 min of a 2-5 s heartbeat.
        act="$( { tail -n 200 "${CAMPAIGN_LOG}" 2>/dev/null || true; } \
                | grep -o 'cycle: active=[0-9]*' | tail -1 || true)"
        act="${act##*=}"
        case "${act}" in (''|*[!0-9]*) act=-1 ;; esac
        # The sampler this script already starts below. Four rows per 10 s round and no
        # timestamp column, so "the last 10 minutes" is a row count.
        gpubusy="-"
        if [ -s "${GPU_SAMPLE}" ]; then
            if { tail -n "${_WD_GPU_ROWS}" "${GPU_SAMPLE}" 2>/dev/null || true; } \
                 | awk -F', *' '{ if ($2+0 > 0) busy=1 } END { exit busy?0:1 }'; then
                gpubusy=1
            else
                gpubusy=0
            fi
        fi
        echo "$(date -Is) ${pid} ${line:-GONE}" \
             "$(ls "/proc/${pid}/task" 2>/dev/null | wc -l)" \
             "$(cat "/proc/${pid}/wchan" 2>/dev/null || echo -)" \
             "${lines}" \
             "$(df -k /dev/shm 2>/dev/null | awk 'NR==2 {print $3}')" \
             "${work}" "${work_age}" "${act}" "${gpubusy}" "${wstall}" \
             "$(_pool_col)" "$(_stream_col)" \
            >> "${WATCHDOG_LOG}"
        # Never before the log has grown at all: an empty log is startup, not silence.
        if [ "${lines}" -gt 0 ] && [ "${lines}" -eq "${prev_lines}" ]; then
            stall=$((stall + 1))
            if [ "${stall}" -eq "${STALL_FIRE}" ] || \
               { [ "${stall}" -gt "${STALL_FIRE}" ] && \
                 [ $(( (stall - STALL_FIRE) % STALL_AGAIN )) -eq 0 ]; }; then
                if kill -USR1 "${pid}" 2>/dev/null; then
                    echo "$(date -Is) STALL-DUMP pid=${pid} lines=${lines} stalled=$((stall * _WD_POLL_S))s" \
                        >> "${WATCHDOG_LOG}"
                else
                    echo "$(date -Is) STALL-DUMP-FAILED pid=${pid}" >> "${WATCHDOG_LOG}"
                fi
            fi
        else
            stall=0
        fi
        # `lines > prev_lines` is not a formality: it is the POSITIVE marker of this class --
        # the driver IS logging -- and it makes this branch mutually exclusive with the one
        # above, which needs `lines == prev_lines`. The two can never dump in the same poll.
        # `act > 0` separates hung from legitimately idle, and costs almost nothing: 25116081
        # logged active>=2 on 2869 of its 2870 cycle lines and active=0 exactly once, on the
        # pre-launch cycle -- while still covering startup, a drained queue and a
        # spending-limit shutdown, all of which write no task rows on purpose.
        if [ "${work}" -gt 0 ] && [ "${work}" -eq "${prev_work}" ] \
           && [ "${lines}" -gt "${prev_lines}" ] && [ "${act}" -gt 0 ]; then
            wstall=$((wstall + 1))
            if [ "${wstall}" -ge "${wnext}" ] \
               && { [ "${gpubusy}" = "0" ] || [ "${wstall}" -ge "${_WD_WORK_HARD}" ]; }; then
                if [ "${wdumps}" -ge "${_WD_WORK_MAX}" ]; then
                    # Without this line a reader would read the gap as recovery.
                    if [ "${wcapped}" -eq 0 ]; then
                        echo "$(date -Is) WORKSTALL-CAPPED pid=${pid} dumps=${wdumps}" \
                             "nowork=$((wstall * _WD_POLL_S))s -- no further dumps this stall" \
                            >> "${WATCHDOG_LOG}"
                        wcapped=1
                    fi
                elif kill -USR1 "${pid}" 2>/dev/null; then
                    wdumps=$((wdumps + 1))
                    # `stacks_b` is how a reader tells a dump that LANDED from one that hit a
                    # disarmed handler: compare it against the next line's.
                    echo "$(date -Is) WORKSTALL-DUMP pid=${pid} dump=${wdumps}/${_WD_WORK_MAX}" \
                         "nowork=$((wstall * _WD_POLL_S))s work_age=${work_age}s active=${act}" \
                         "gpu_busy=${gpubusy} log_lines=${lines}" \
                         "stacks_b=$(stat -c %s "${STACK_DUMP}" 2>/dev/null || echo -1)" \
                        >> "${WATCHDOG_LOG}"
                else
                    echo "$(date -Is) WORKSTALL-DUMP-FAILED pid=${pid}" \
                         "nowork=$((wstall * _WD_POLL_S))s" >> "${WATCHDOG_LOG}"
                fi
                wnext=$((wstall + _WD_WORK_AGAIN))
            fi
        else
            if [ "${wstall}" -ge "${_WD_WORK_FIRE}" ]; then
                echo "$(date -Is) WORKSTALL-CLEARED pid=${pid}" \
                     "after $((wstall * _WD_POLL_S))s dumps=${wdumps}" >> "${WATCHDOG_LOG}"
            fi
            wstall=0; wnext="${_WD_WORK_FIRE}"; wcapped=0
        fi
        prev_work="${work}"
        prev_lines="${lines}"
        sleep "${_WD_POLL_S}"
    done
    echo "$(date -Is) EXITED pid=${pid} is gone" >> "${WATCHDOG_LOG}"
}
# Started before the campaign so the idle share covers startup too, which is where
# `25108025` spent its first 14 minutes. `-l 10` matches the production run's interval, so
# the two figures are comparable; without that they would be two different measurements.
NVSMI_PID=""
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used \
               --format=csv,noheader -l 10 > "${GPU_SAMPLE}" 2>/dev/null &
    NVSMI_PID=$!
    echo "GPUSAMPLE  : ${GPU_SAMPLE} (pid ${NVSMI_PID}, 10 s samples -- asteer row 111)"
else
    echo "GPUSAMPLE  : SKIPPED -- no nvidia-smi on $(hostname)"
fi

_watchdog &
WATCHDOG_PID=$!
echo "WATCHDOG   : ${WATCHDOG_LOG} (pid ${WATCHDOG_PID}, 30 s samples -- asteer row 166)"
echo "STACKS     : ${STACK_DUMP} (on SIGUSR1 from the watchdog -- asteer rows 166, 176)"
echo "STREAMSTATE: ${STREAM_STATE}.<stream>.<index>.json (written every 5 s by each stream's own process, sampled by the watchdog -- asteer Q3b)"
echo "POOLSTATE  : ${POOL_STATE} (written by the local pool on change, sampled by the watchdog -- asteer row 198)"
# ON EVERY PATH, AND THE `TIMEOUT` PATH IS THE ONE THAT MATTERS: five of the six
# silent runs ended at the wall or at a cancel, so a cleanup that only runs after
# a clean return is a cleanup that never runs on the case being studied.
trap 'kill "${WATCHDOG_PID}" 2>/dev/null || true; [ -n "${NVSMI_PID}" ] && kill "${NVSMI_PID}" 2>/dev/null || true' EXIT INT TERM

# `|| true`: the summary below is worth printing even when the campaign ends badly.
# BUT THE CODE IS KEPT AND RE-RAISED AT THE END (2026-12-04). Swallowing it is
# what let job 24906887 report COMPLETED 0:0 after argparse refused its argv in
# 26 seconds, and job 24877098 report success for eight runs that wrote nothing.
# `sacct` is the first thing anyone reads; a campaign that was refused must not
# look like one that worked. The summary still prints either way.
CAMPAIGN_RC=0
if [ "${ENGINE}" = "dragon" ]; then
    echo "Running: dragon -s run_campaign.py ..."
    dragon -s run_campaign.py "${ARGS[@]}" || CAMPAIGN_RC=$?
else
    echo "Running: python run_campaign.py ..."
    python run_campaign.py "${ARGS[@]}" || CAMPAIGN_RC=$?
fi

echo ""
echo "=== ASD campaign done (ENGINE=${ENGINE}): $(date) ==="
echo "Records  : $(wc -l < "${CORPUS}/records.jsonl" 2>/dev/null || echo 0) labelled design(s)"
echo "Consumed : $(python -c "
import json, pathlib
p = pathlib.Path('${CORPUS}/records.consumed')
print(len(json.loads(p.read_text())) if p.exists() else 0)
" 2>/dev/null || echo '?') already trained on"
echo "Checkpoints:"
find "${CHECKPOINTS}" -name 'checkpoint*' -o -name 'train_complete' 2>/dev/null | sort | tail -10
# The two counts are of DIFFERENT things and the pair is the point: `Records` is
# AuCaM's own provenance and `Labels` is what a trainer can actually read. Until
# 2026-12-03 only the first was printed, and it would have reported a number
# every cycle while the store the surrogates read stayed empty (asteer item 144).
echo "Labels   : $(ls -1 "${ASD_LABEL_ROOT}"/*.json 2>/dev/null | wc -l) record(s) in ${ASD_LABEL_ROOT}"
echo "Registry : ${ASD_REGISTRY_ROOT}"
echo "Runs     : ${RUN_ROOT}"
echo "Log      : ${CAMPAIGN_LOG} ($(wc -l < "${CAMPAIGN_LOG}" 2>/dev/null || echo 0) lines)"
# Backlog 166. The two numbers to read together: if the stacks kept coming while
# `campaign.log` stopped growing, the driver was alive and not logging, which is
# a different finding from a driver that stopped.
echo "Watchdog : ${WATCHDOG_LOG} ($(wc -l < "${WATCHDOG_LOG}" 2>/dev/null || echo 0) samples)"
echo "Stacks   : ${STACK_DUMP} ($(grep -c 'Timeout (.*)!' "${STACK_DUMP}" 2>/dev/null || echo 0) dump(s):" \
     "$(grep -c 'STALL-DUMP ' "${WATCHDOG_LOG}" 2>/dev/null || echo 0) log-silence," \
     "$(grep -c 'WORKSTALL-DUMP ' "${WATCHDOG_LOG}" 2>/dev/null || echo 0) no-work)"
# asteer row 63, answered from the job's own output rather than by reading the log
# afterwards.  The pool is `max(1, Node.num_cpus // 2)` lowered to the cores the job's
# affinity allows, so --cpus-per-task=64 should give 32.  Item 18 measured that.
# run_campaign.py reports this off the backend object itself, so it does not depend
# on rhapsody's own log line surviving Dragon's logging setup.
echo "Backend  : $(grep -m1 -oE 'backend [A-Za-z]+: workers=.*' "${CAMPAIGN_LOG}" 2>/dev/null \
    || grep -m1 -oE 'DragonExecutionBackend: [0-9]+ workers.*' "${CAMPAIGN_LOG}" 2>/dev/null \
    || echo '(no execution-backend line in the log — asteer row 63)')"
echo "Log sink : $(grep -m1 -oE 'execution backend\(s\) ready: .*' "${CAMPAIGN_LOG}" 2>/dev/null \
    || echo '(the log stops before the backend is up — asteer row 85)')"

# The campaign's own exit code, after the summary has been printed. `set -e` is
# no help here: the invocation above is deliberately tolerated so the summary
# runs, so the code has to be carried this far by hand.
if [ "${CAMPAIGN_RC}" -ne 0 ]; then
    echo ""
    echo "CAMPAIGN FAILED: run_campaign.py exited ${CAMPAIGN_RC}. The summary above"
    echo "describes a run that did not happen -- read ${CAMPAIGN_LOG} and the .err file."
fi
exit "${CAMPAIGN_RC}"
