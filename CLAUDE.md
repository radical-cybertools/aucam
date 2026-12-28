# CLAUDE.md

Guidance for Claude Code in this repository.

## Read first

- `docs/concepts.md` — what AuCaM does and the **design decisions** behind it
  (the "*Why:*" notes). Don't change one without asking. If a request conflicts
  with the documented design, point out the conflict instead of silently
  diverging.
- `docs/budget.md` — budget and spending behaviour as implemented.
- `CONTRIBUTING.md` — the public API guard, the changelog and releases.

## Rules

- The campaign budget is spending only (resource-hours or any other dimension,
  one ledger: `BudgetAllocator`); there is no campaign-wide "resources in use at
  once" budget. Each workflow, however, gets an allocation at launch: a spending
  limit and resources in use at once (`Allocation`), sized by the scheduling
  policy (`SchedulingPolicy.size()`), passed to the workflow and enforced by
  AuCaM. Using its resources well is the workflow's job, not RHAPSODY's.
- Only the `CampaignController` decides to cancel workflows (plus CM's
  automatic stale-reporter, wall-time and per-workflow spending-limit cancels).
- AuCaM runs one campaign at a time: `outcome = await cm.run(spec)`; the
  caller (a script or an agent) plans the next campaign from the outcome.
- Every workflow is one AsyncFlow block: `WorkflowConfig.workflow`, an async
  function that takes `flow` and submits its work as `@flow` tasks. There is no other kind;
  a program is an executable task inside a wrapper block.
- The caller creates the AsyncFlow engine, with its backends, and owns it:
  `CampaignManager(flow)` never creates or shuts one down.
- Other people's code uses AuCaM: keep the public API (`aucam.__all__`,
  `aucam_client`, `aucam-report`) compatible. Add, don't remove or rename;
  new fields and parameters go last and have defaults. `tests/test_api_snapshot.py`
  catches changes; update it (`python -m tests.api_snapshot --update`) only for
  an intended change. Checkpoints and reports written by earlier versions must
  keep loading (`tests/test_compat.py`).
- Terms: CampaignManager (CM), `run(spec)` → `CampaignOutcome`,
  CampaignBudget, CampaignController, PolicyResult, WorkflowQueue, SchedulingPolicy,
  WorkflowReporter, DataBackend.

## Traps

- Imports are `from aucam import ...`.
- A `WorkflowDependency` target needs `launch_on_start=False`, or it starts
  immediately.
- A workflow must declare `flow`; it gets `reporter` and `context` only if its
  function declares parameters with exactly these names.
- `_on_done` (in `_launch`) is a synchronous done-callback: it cannot await.
- Programs can report only with the Redis or Dragon backend, and only if their
  wrapper passes them `context["cm_env"]`.
- `WorkflowEngine.create()` takes over SIGHUP / SIGTERM / SIGINT: a host's own
  handlers must be set after it.
- A campaign waits for all of its goals: every `Goal`, and `goal_type`/`goal_n`.
  `terminate=True` ends it at once, with `goals_satisfied` if the controller's
  `is_goal_reached()` is true and no `Goal` is unmet, else with
  `controller_terminate`.
- `max_queue_depth` only warns.

## Commands

```bash
pip install -e ".[dev]"      # Python ≥ 3.11; [redis] for Redis + aucam-report
pytest                       # tests needing unreleased radical.asyncflow features skip
pytest -m "not slow"
ruff check . && ruff format --check .   # lint (fix: ruff check --fix .)
python docs/figures/src/architecture.py              # redraw the architecture figure
python campaigns/hpc_campaign/figures/doc_figures.py # redraw the budget/bandit figures (~1 min)
```

## Campaign experiments (`campaigns/*`)

A campaign here is an experiment: it must show, with numbers, that AuCaM
manages a workload better than the workload's own manager does. These rules
come from the impress, rose and impeccable campaigns; following them saves a
long review.

### Design

- **A stage is a workflow, not a task.** AuCaM launches, reports on, sizes and
  cancels *workflows*; tasks live inside a workflow's block, often many per
  workflow. Never write "each stage is a task on AuCaM's engine".
- **Every workflow reports to the controller** (`WorkflowReporter.emit`) and
  polls for CANCEL between tasks. A campaign where AuCaM only starts things
  and waits is not demonstrating anything.
- **State the goal in the workload's own terms, and score on it.** Write the
  `Goal` down (`Goal(metric=..., threshold=...)`) and make the headline table
  report that metric. If the goal is coverage ("one lead per target"), do not
  headline a count ("leads found") — they can point opposite ways, and a
  reader will ask.
- **Build the arms as a ladder, one change per rung**, from the workload's own
  policy to full AuCaM. Then every adjacent pair attributes one capability. A
  rung that bundles two changes measures nothing.
- **Fairness is a property of the generator.** Derive the workload from
  `(run_seed, item_index)` only, never from the arm, so the same item is the
  same problem everywhere and arms can be compared item by item (paired
  McNemar, not two averages). Say so in the README and name the function.
- **Compare like with like.** Never report a metric whose denominator differs
  between arms — "mean time over the seeds that finished" flatters whoever
  gives up soonest. If an arm abandons work, time is not a fair axis; spend is.
- **Do not claim what the setup cannot measure.** On mocked durations, wall
  time is a property of the duration table. Drop the claim rather than
  caveat it.
- **Drop arms that make no difference.** Keep them in the sweep if they keep
  the ladder one-change-per-rung, hide them from every table and figure, and
  record why in a comment next to the `HIDDEN` set.

### README

The README is the experiment's argument, not a changelog or a tour of the
workload.

- **Document the final version only.** No superseded attempts, no "an earlier
  design did X".
- **Never report a bug in the README.** Fix it, in a branch if need be, and
  re-run.
- **Three codebases meet in a campaign** — the workload, AuCaM, and the glue
  in this directory. Put a small table near the top saying which owns which
  names, and watch for collisions (a `pool` arm and a pool of units; `rose`
  the framework and `cfg.rose` the config section).
- **Borrow only the workload detail the experiment needs.** Stage costs and
  what makes an item hard, yes; its internal stop rules and payload shapes, no.
- **Define every term on first use, and prefer the plain word.** SE, paired,
  discordant pairs — spell them out. Avoid private metaphors ("rungs",
  "serve"); say arm, target, budget.
- **Attach a noun to every number.** "39 targets of the 40" beats "39 of 40";
  a paragraph with six bare numerals is unreadable.
- **One idea per paragraph, and state the frame before the numbers.** Open
  with what the goal is, not with a concession to be walked back.
- **Lead with what holds, then the caveat** — in the results and in Limits.
- **Limits must say what could go wrong and what bounds it**, and must not
  speculate about runs nobody has done. "It runs on a mock, here is what is
  mocked" is honest; "a real campaign would do worse" is not.
- **Say each fact once**, in the place where it does work. Three paragraphs
  repeating that a fixed share cannot move is two too many.
- **Headings are claims, and must match the table.** Check the arithmetic in
  them: "wins the most targets" on an arm that is not top is a contradiction
  a reader will find.
- **Embed the figures in the body**, each after the prose it supports.

### Figures (`plot_results.py`)

- **Plot the goal metric.** If the headline bars differ by 33 against 39 of
  40 they look identical; plot the all-or-nothing count (4 campaigns against
  9) and what is *missing* (7 targets against 1) instead.
- **One panel per facet only if the metric moves with it.** Leads and spend
  barely move with CPU capacity, so a panel per CPU count drew the same bars
  three times.
- **No time axis** where an arm that abandons work stops sooner.
- **Build curves from recorded events, not polled samples.** A `timeline`
  appended per controller tick is sampled in *time*; reading a
  leads-against-spend curve off it makes concurrency look like efficiency.
  The spend recorded when each result landed is exact.
- **Put the ladder on the x axis and keep colour for one binary**, the
  workload's manager against AuCaM. Seven identity hues and a seven-row
  legend hide the result.
- **Validate any categorical palette** with the dataviz skill's
  `validate_palette.js`; a single-hue ramp is sequential and will fail those
  checks by design.
- **Write a CSV beside every figure**, and **look at the rendered PNG** before
  shipping it — the validator checks colour, not collisions.
- **Hide an arm everywhere or nowhere**: tables, figures and prose must show
  the same set.

## Campaigns on Delta (NCSA)

`campaigns/ddsim_aucam/README.md` and `campaigns/hpc_campaign/README.md` have the
steps.

**Delta-specific VE requirements** (already handled by `delta_env_setup.sh`):

- `python3 -m venv --copies` — Dragon cannot execute symlinked binaries on
  Lustre; `--copies` makes `${VE}/bin/python` a real binary.
- mpi4py must be built from source against Cray MPICH (PyPI wheel links
  against `libmpi.so.12`; Cray provides `libmpi_gnu.so.12`):
  `MPICC=${MPICH_DIR}/bin/mpicc pip install --no-binary mpi4py mpi4py`
- `LD_LIBRARY_PATH="${MPICH_DIR}/lib:..."` — Cray MPICH sets `MPICH_DIR` but
  does not add its lib to `LD_LIBRARY_PATH`; sourcing `delta_env_setup.sh`
  does this.
- `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` —
  prevent thread exhaustion when many sim tasks run concurrently.

## Dragon on Delta (NCSA)

- Cold page faults on Lustre can freeze the event loop: use
  `asyncio.to_thread()` for blocking file I/O inside workflows.
- `dragon -m` fails on Delta (FQDN vs short node name). Multi-node launch:
  ```bash
  (cd $NET_DIR && dragon-network-config --output-to-yaml --no-stdout)
  dragon -w ssh --network-config $NET_DIR/slurm.yaml -t tcp run_campaign.py ...
  ```
- Python `logging` goes to stderr (`.err`), `print()` to stdout (`.out`); CM
  budget and spending logs are INFO → `.err`. `hpc_campaign` sends its logging
  to stdout, so there they are in `.out`.
- Dragon re-hooks the root logger during `asyncio.run()`, removing any
  handlers added before `_make_backend()`. Fix: call `_reconfigure_logging()`
  after `_make_backend()` to re-add `StreamHandler(sys.stdout)` and
  `FileHandler`. See `campaigns/hpc_campaign/run_campaign.py` for the pattern.
  `impress_campaign` writes AuCaM's log to its own file instead (`--aucam-log`);
  `ddsim_aucam`, `rose_campaign` and `impeccable_campaign` do neither.
- Stop `TelemetryManager` before `WorkflowEngine.shutdown()`, or its
  background thread hangs the process. See `run_campaign.py` `try/finally`.
