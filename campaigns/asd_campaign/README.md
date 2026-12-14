# ASD campaign

Autoagent-Steered Diffusion, end to end under AuCaM: **six workflow types, one engine, one
budget, one controller**. An IMPRESS-A design campaign is the primary worker; two IMPRESS-A
labelling campaigns turn its designs into measured physics; three resident ROME workflows train
the surrogates the design chain consumes; and the controller promotes a version only through the
registry.

> **The queue, the open rows and the plan docs for this campaign are in the sibling
> `autoagent_steered_diffusion` checkout**, at `plans/BACKLOG.md` — `#start-here` for what to do
> next, `#on-delta` for what a session on the cluster can do that a laptop cannot. Five repos on
> four branches take part; this one's is `asd_campaign`. `delta_env_setup.sh`'s header lists all
> five and the branch each must be on, because a fresh clone lands on the default and three of
> them keep this work elsewhere.

```
          +-------- AuCaM: one engine, one budget, one controller+reasoner ---------+
          |                                                                        |
          |  design  (N lineages in flight)                                        |
          |    liganchor_propose -> rfd3_anchored_design -> ... -> preorg_score     |
          |      ^ anchor_spec                                      | asks stream_B|
          |      |                                                  v             |
          |  md_label  ---+                                 +---- surrogate_b      |
          |  abfe_label --+--> asteer.labels queue -------->|  resident: one       |
          |                   one record, three             |  rome.Manager + its  |
          |                   per-model Consumed sets       |  stream,             |
          |                   (CON-7)                       |  auto_train=False    |
          |                                                 +---- surrogate_a      |
          |  the reasoner, each policy cycle:               +---- surrogate_c      |
          |    * parameterize the next design launch                               |
          |    * has a surrogate drifted -> ask ITS workflow for a round            |
          |    * promotion gate -> registry pointer -> model.<id> sticky message    |
          +------------------------------------------------------------------------+
```

**Why the trainers are workflows here and not a service beside the campaign.** CON-1: AuCaM
creates the single `WorkflowEngine` and no child constructs one. ROME agrees from its own side —
*"ROME is not a workflow engine; it owns the loop and the host owns the body. Here the body is
AuCam's campaign, and the engine is injected"* — and `build_surrogates` **refuses `flow=None`**,
because three engines over one allocation is three schedulers competing for the same nodes with
no policy between them. **D3 settled the count by measurement** on 2026-11-19 (jobs `24155998`,
`24156746`): three resident streams plus vLLM fit with **28 task slots to spare**, so ROME's
training is *three workflow types, not one with a model argument*. D3 said five because there was
one label campaign then; `md_label` and `abfe_label` now have their own specs, costs and
consumers, so it is six.

**`auto_train=False` on every surrogate, and that is the reasoner's seam.** Left at ROME's
default the polling loop fires a round the moment a corpus crosses `min_samples`, which makes
"do the surrogates need updating" a sample count. The controller asks instead, with a
`WorkflowMessage(to="surrogate_<id>", name="train")`.

**Only Model B can train today, and the structure says so without pretending otherwise.**
`abfe_label` is unimplemented (it needs an ATM/alchemical engine, item 20 at M3), `dg_abfe` is
the only source of `dg_corrected`, and both A and C train on `dg_corrected` — so A's and C's
workflows come up, own their streams, and stay idle, while their `build` raises a named refusal
rather than serving a guess. `streams.RESIDENT_FROM` has said `{B: "M2", A: "M4", C: "M4"}` all
along. Backlog 132.

Every launch is the controller's decision. The design and label workflows are relaunched per
lineage and per design; the three surrogate workflows are launched once and stay resident.

## Why there is no trial

~~A candidate is proved the only honest way: run `trial_n` designs with it, label them, and
compare their mean with what the current model has been scoring.~~ Struck 2026-12-02, and **by
CON-6 rather than by preference.** `streams.load_promoted` serves the version the pointer names
and refuses to serve the newest published instead — *"a published version is a trainer's claim;
only the controller promotes, and serving the newest would put an unvalidated model's scores
into the design tree"*. So an unpromoted candidate cannot reach a design at all, and a trial of
one cannot exist.

What replaced it is better evidence, not less: `asteer.promotion.decide` reads the candidate's
`ModelManifest` — held-out NLL, calibration, leave-one-group-out r², the group count, the
featuriser, the property it was trained on — and returns one of **three** outcomes. CON-13's
middle one is the point: `INSUFFICIENT_EVIDENCE` is not a failure, is not counted against the
trainer, and leaves the version published and unpromoted to be judged again when the corpus is
larger. On a laptop that judgement costs nothing and happens before a GPU is spent; the trial
cost `trial_n` designs and a label each.

It also was not measuring what it claimed on the shipped chain: `delta-small-molecule.yaml`
declares no surrogate stage, and `workflows.apply_model` is still a stub — so "design with the
candidate" was designing without it.

## How promotion works

One `PromotionDecision` applied to `asteer.registry`. The pointer at
`models/<model_id>/promoted` is the only thing that means promoted, and the promoted manifest
records `promoting_decision_id`, so a pointer is never a directory name with no account of why.

The announcement is one `WorkflowMessage(..., sticky=True)` named `model.<model_id>` — per
model, because stickiness is per name — carrying `{model_id, version}` and **never a path**.
`apply_model` resolves it through the registry, so a design reads the version the pointer names
rather than one a message asserted, and it **raises** on a promotion payload that smuggles a
path.

## Files

| File | What it is |
|---|---|
| `run_campaign.py` | Entry point: builds the AuCaM `CampaignSpec` and runs it |
| `controller.py` | `AsdController` — design, label, and an empty `judge_promotion` hook |
| `steering.py` | `SteeringController` — the awaiting seam, the outer-loop observation, and the promotion handler. The only class that moves a pointer |
| `workflows.py` | The blocks: the design campaign, the two label campaigns, `write_label_records`, and `make_surrogate_block` — one resident `rome.Manager` plus its stream per model (E2). ~~`make_train_block` is still here and wired into nothing~~: the LigandMPNN round it drove is retired by D1, which says this project trains the three surrogates and nothing else |
| `records.py` | `records.jsonl`: the campaign's own provenance of labelled designs. ~~+ `records.consumed`: the label → train handoff~~ — only the retired train block wrote that file, and the three ROME corpora keep their own `Consumed` sets per model now (CON-7) |
| `campaign_configs/campaign.yaml` | Budgets, limits, the composite's scale, and the `promotion` block |
| `campaign_configs/campaign_smoke.yaml` | The same flow with nothing real: mock chain, no GPU |
| `delta_env_setup.sh` | Builds the VE on Delta (AuCaM + IMPRESS + ROME); run once |
| `delta_sbatch.sh` | The Slurm job |

Tested from the repo root, all without a GPU, ROME or IMPRESS:
`tests/test_asd_campaign.py` (the real controller over stub design and label blocks),
`tests/test_steering_seam.py` (the seam, the observation, and a real `CampaignManager` run that
ends with a moved registry pointer), `tests/test_promotion_handler.py` (the three outcomes over
a real registry — nothing mocks the gate) and `tests/test_label_store.py` (the label write, read
back through ROME's own `LabelCorpus`).

## Running it

Laptop — IMPRESS's mock chain for both halves, no GPU and no Dragon. `--label-spec` is the mock
chain again and `score_key` is `progress`, because the mock chain reports none of the measured
quantities the real label specs do:

```bash
python run_campaign.py \
    --design-spec $WORK_DIR/IMPRESS/agent/campaigns/mock-small-molecule-binding.yaml \
    --label-spec  $WORK_DIR/IMPRESS/agent/campaigns/mock-small-molecule-binding.yaml \
    --config campaign_configs/campaign_smoke.yaml --label-store _asd/labels
```

~~`--train-impl fake` writes the same shape of checkpoint as ROME's `DummyTrainer` without
importing ROME.~~ Gone with the training round. `--label-store` is the `asteer.labels` queue the
surrogates read; it defaults to `$ASD_LABEL_ROOT`, and **without it the labels reach no trainer
and the campaign says so in its log**.

Delta — the real chain:

```bash
export WORK_DIR=<your_work_dir>
bash campaigns/asd_campaign/delta_env_setup.sh          # once: AuCaM + IMPRESS + ROME

export SBATCH_ACCOUNT=<project>-delta-gpu
export ASD_DESIGN_SPEC=$WORK_DIR/IMPRESS/agent/campaigns/asd-smb-delta.yaml
export ASD_LABEL_SPEC=$WORK_DIR/IMPRESS/agent/campaigns/asd-labels-md.yaml
# Optional. Both default under $ASD_ROOT, which carries $SLURM_JOB_ID; name them
# and the next job starts from the labels and manifests this one produced.
export ASD_LABEL_ROOT=$WORK_DIR/asd-runs/labels
export ASD_REGISTRY_ROOT=$WORK_DIR/asd-runs/registry
mkdir -p $WORK_DIR/campaign_manager/campaigns/asd_campaign/logs
sbatch campaigns/asd_campaign/delta_sbatch.sh
```

**Both spec lines were wrong until 2026-12-03** (asteer item 144), and neither raised.
`delta-label.yaml` has never existed on any branch (asteer item 35) — the label campaign is
`asd-labels-md.yaml`. And `delta-small-molecule.yaml` is the **control arm**: it has no anchor
edge and no surrogate client, so it declares no `preorg_score` stage and **Model B is never
consulted**. A campaign launched from it would design, label, train and promote correctly and
still answer nothing about the loop, because the loop's last edge was not in the run.

`ASD_LABEL_ROOT` and `ASD_REGISTRY_ROOT` are the two directories that make this campaign and
`run_asd_surrogates_rome.py` one system: the first is the `asteer.labels` queue this side writes
and that side reads; the second is where ROME publishes its `ModelManifest`s and where this
campaign's gate looks for a candidate. `delta_sbatch.sh` exports both and passes
`--label-store`. With them unset the campaign logs its refusal for the store, promotes inside a
registry nobody publishes into for the other, and runs to the wall either way.

The job runs under `dragon -s` (ROME needs the Dragon runtime) and cleans up
after itself whether it finishes or not. Everything it writes goes to
`$WORK_DIR/asd-runs/$SLURM_JOB_ID` — runs, corpus, checkpoints and AuCaM's own
checkpoint — on the shared filesystem, because the corpus is the handoff between
workflows and the checkpoints are read by later launches. Export `CORPUS` to
point at a directory you keep, and the next job starts from the records this one
produced. `ENGINE=concurrent TRAIN_IMPL=fake CONFIG=campaign_configs/campaign_smoke.yaml`
runs the same control flow on a CPU partition.

ROME is installed with `--no-deps`: ~~the DummyTrainer needs only numpy, asyncflow and
Dragon~~, while ROME's declared dependencies pull torch, transformers, trl and peft. **The
surrogate workflows need them** — Model B is a torch MLP ensemble and Model C a GP — so
`ROME_FULL=1` is not optional once they run.

## One engine (CON-1)

`run_campaign.py` builds AuCaM's engine over `impress_backends(design_spec)` —
IMPRESS-A's own `compute` and `local` routes — and AuCaM passes that engine to
every workflow as `flow`. So the designs and the labels submit to one engine: their tasks sit
inside AuCaM's block for their workflow, are cancelled with it, and are visible to its
accounting.

**And the three surrogate workflows submit to it too**, which is the whole of why they are
workflows. `build_surrogates` refuses `flow=None` — *"three engines over one allocation is
three schedulers competing for the same nodes with no policy between them"* — so the engine
AuCaM injects is the only one, and it is also where asyncflow's `ResourcePolicy` attaches.
~~Where the surrogate service's engine comes from is the open question (backlog 129)~~ — struck
2026-12-02 with the option that raised it: there is no service, so there is no second engine
and nothing for `delta_sbatch.sh` to decide.

## What is real and what is standing in

| Piece | State |
|---|---|
| Controller, promotion, registry, message plumbing | Real, tested, and exercised end to end: a `CampaignManager` run leaves `models/pocket_preorg/promoted` naming a version whose manifest records the decision id |
| The promotion gate | Real and pure — `asteer.promotion.decide`, fourteen rules, three outcomes. Its first test replays Model B's only real training run (job `24414064`, `logo_r2` **-0.19**) and decides `INSUFFICIENT_EVIDENCE` |
| `design` | A real IMPRESS-A campaign, one per launch, its own `campaign_id` and run directory |
| `label` | A real IMPRESS-A campaign, and `asd-labels-md.yaml` / `asd-labels-abfe.yaml` now exist. The score is the declared composite `induced_fit_risk` |
| The labels a trainer reads | Real: one `LabelRecord` per measured metric into the `asteer.labels` queue, read back through ROME's own `LabelCorpus` in a test |
| **The publisher** | **Three workflows of this campaign** (option 3, 2026-12-02). `run_asd_surrogates_rome.py` keeps its standalone `main` as the Phase II entry point its docstring describes; the campaign builds one `rome.Manager` per model over AuCaM's engine. ~~Not started by anything — backlog 129~~: retired with the option that created it |
| Promotion changing the science | **Not wired.** `apply_model()` resolves the version through the registry and leaves the chain alone; it is the one place the real weights parameter goes, once there is a LigandMPNN trainer |
| The supersession | **Not wired, and not for want of code.** `asteer.labels_workflow.MeasurementBridge` writes the record *and* supersedes the prediction on the design tree — it needs the plane that owns that tree, and this campaign runs designs and labels as separate IMPRESS campaigns in separate tasks |
| Corpus | Two stores: `records.jsonl` for the campaign and the `asteer.labels` queue for the trainers (asteer backlog 130) |

## Known gaps, in the order they will bite

1. **Only Model B can train** (asteer backlog 132). `abfe_label` refuses — it needs an
   ATM/alchemical engine, item 20 at M3 — and `dg_abfe` is the only source of `dg_corrected`,
   which is what *both* A and C regress on. So the live loop is B alone, and A's and C's
   workflows own their streams and stay idle. ~~Nothing starts the surrogate service (backlog
   129)~~: retired — AuCaM launches them.
2. **A LigandMPNN trainer.** `delta-small-molecule.yaml` designs sequences with LigandMPNN;
   ROME ships a trainer for `dauparas/ProteinMPNN` (`examples/impress_r/mpnn.py`), which is the
   thing to model it on. Then `apply_model()` sets the weights parameter and the loop closes
   for real. Note that the three surrogates are a *different* question: they are scorers, and
   B and C already have trainers.
3. ~~**`goal_promotions` is the only internal end**, and it ends this campaign at its first
   promotion — cycle 1 whenever a version is already published.~~ **DECIDED AND FIXED
   2026-12-08** (asteer backlog 131, the user's decision): **the allocation ends this campaign
   and nothing else does.** `goal_promotions` is `int | None` and both production configs
   declare `null`; `campaign_smoke.yaml` keeps `1`, so the knob has a shipped caller. The
   paragraph above was right about what the campaign is for — its other product is the corpus
   the surrogates train on, and a run that stops at its first promotion stops producing that
   too. **`null` and not `0`**: `is_goal_reached` is `>=`, so zero reads *already reached*.
   What still ends it from the inside is `_scorer_is_gone` (backlog 175), which is a different
   claim and is untouched.
4. **The effect-size rule cannot fire** while `PromotionBars.min_effect_size` is `None` and
   nothing has measured the noise floor it is waiting for. The handler refuses rather than
   promoting blind (`effect_floor_undeclared`), which makes the missing measurement visible
   instead of harmless. asteer backlog 128.
5. **The corpus should be a `DDict`.** ROME is built for one ("records from any node are
   synchronized automatically"), and a file only works while every workflow shares a
   filesystem. The seam is `records.py` — three functions.
6. **Two seams belong in IMPRESS.** `workflows.py` imports three private helpers from
   `impress_a.integrations.aucam` because `make_impress_worker()` cannot yet take a per-launch
   spec patch (each design needs its own `campaign_id`) or extra report fields (the controller
   needs to know which directory a design wrote). Both are small additions to that adapter.

## Two traps already paid for

**`learn` is off for both types.** AuCaM sizes a workflow type from the cost of its first few
runs; a design that then costs slightly more is cancelled at its own limit, and a cancelled
design is a label nobody gets. ~~in a trial that throws away the comparison the promotion
depends on~~ — the reason is simpler now that there is no trial, and it has not weakened. Turn
it on per type once the real cost on Delta is known.

**`budget_floor` is unset on purpose.** AuCaM *drops* a request whose sized limit
would fall below the floor (`unfit_dropped`) rather than raising it to the floor.
Set above the learned cost, it makes every launch silently disappear — which is
exactly what happened the first time this campaign ran.
