# ASD campaign

Autoagent-Steered Diffusion, end to end under AuCaM: IMPRESS-A designs, IMPRESS-A labels each
design into the `asteer.labels` queue, and the **controller promotes a version a trainer
published, through the registry or not at all**.

**It does not train.** ~~ROME fine-tunes on the labels, and the controller promotes the new
model only once it has been shown to design better.~~ Struck 2026-12-02 (asteer backlog 127,
option 2 by the user's decision): training belongs to
`ROME/examples/impress/small_molecule_binding/run_asd_surrogates_rome.py`, a resident service
with three `rome.Manager`s over one engine, which consumes this campaign's labels and publishes
**unpromoted** versions through `asteer.registry`. This campaign produces the corpus and makes
the promotion decision; those are different programs because they are different shapes — one is
a campaign with a budget, the other a service with a poll interval and a stop file.

> **The queue, the open rows and the plan docs for this campaign are in the sibling
> `autoagent_steered_diffusion` checkout**, at `plans/BACKLOG.md` — `#start-here` for what to do
> next, `#on-delta` for what a session on the cluster can do that a laptop cannot. Five repos on
> four branches take part; this one's is `asd_campaign`. `delta_env_setup.sh`'s header lists all
> five and the branch each must be on, because a fresh clone lands on the default and three of
> them keep this work elsewhere.

```
          ┌──────────────── AuCaM: one engine, one budget, one controller ─────────────┐
          │                                                                            │
 collect  │  design ─▶ label ─┬─▶ records.jsonl        (design_in_flight at a time)     │
          │                   │                                                        │
          │                   └─▶ asteer.labels queue ──────┐                          │
          │                                                 ╎                          │
          │   every cycle: judge_promotion()                ╎   another process:        │
          │     asteer.promotion.decide(manifest)           ╎   three rome.Managers     │
          │       ├─ promote ─▶ registry.promote(decision)   ╎   consume the queue and  │
          │       ├─ hold                                   ╎   publish UNPROMOTED     │
          │       └─ insufficient_evidence                  ╎   versions ──────────────╎─▶ registry
          │                   │                                                        │
 promoted │   WorkflowMessage(to="design", name="model.<id>", sticky=True)              │
          │   payload {model_id, version} — never a path                               │
          └────────────────────────────────────────────────────────────────────────────┘
```

Every launch is the controller's decision. **One phase**: designs are kept at
`design_in_flight`, each finished design is labelled, and the registry is re-read every cycle —
publication happens in another process and nothing notifies this one, so the registry *is* the
channel.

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
| `workflows.py` | Two blocks (two IMPRESS-A campaigns) plus `write_label_records`. `make_train_block` is still here and is wired into nothing: it is how a test drives a ROME round |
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
export ASD_DESIGN_SPEC=$WORK_DIR/IMPRESS/agent/campaigns/delta-small-molecule.yaml
export ASD_LABEL_SPEC=$WORK_DIR/IMPRESS/agent/campaigns/delta-label.yaml
mkdir -p $WORK_DIR/campaign_manager/campaigns/asd_campaign/logs
sbatch campaigns/asd_campaign/delta_sbatch.sh
```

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
surrogate service needs them** — Model B is an MLP ensemble and Model C a GP — so
`ROME_FULL=1` is not optional once that service runs, which is part of asteer backlog 129.

## One engine (CON-1)

`run_campaign.py` builds AuCaM's engine over `impress_backends(design_spec)` —
IMPRESS-A's own `compute` and `local` routes — and AuCaM passes that engine to
every workflow as `flow`. So the designs and the labels submit to one engine: their tasks sit
inside AuCaM's block for their workflow, are cancelled with it, and are visible to its
accounting.

~~and ROME's training round~~ — struck 2026-12-02: there is no training round here, and **where
the surrogate service's engine comes from is the open question** (asteer backlog 129).
`build_surrogates` refuses `flow=None` for this exact reason — *"three engines over one
allocation is three schedulers competing for the same nodes with no policy between them"* — so
a co-resident service sharing this engine is what CON-1 wants, and a second job sharing only
the filesystem is what a laptop can reason about. `delta_sbatch.sh` decides, which makes it
HPC-only.

## What is real and what is standing in

| Piece | State |
|---|---|
| Controller, promotion, registry, message plumbing | Real, tested, and exercised end to end: a `CampaignManager` run leaves `models/pocket_preorg/promoted` naming a version whose manifest records the decision id |
| The promotion gate | Real and pure — `asteer.promotion.decide`, fourteen rules, three outcomes. Its first test replays Model B's only real training run (job `24414064`, `logo_r2` **-0.19**) and decides `INSUFFICIENT_EVIDENCE` |
| `design` | A real IMPRESS-A campaign, one per launch, its own `campaign_id` and run directory |
| `label` | A real IMPRESS-A campaign, and `asd-labels-md.yaml` / `asd-labels-abfe.yaml` now exist. The score is the declared composite `induced_fit_risk` |
| The labels a trainer reads | Real: one `LabelRecord` per measured metric into the `asteer.labels` queue, read back through ROME's own `LabelCorpus` in a test |
| **The publisher** | **Not started by anything.** `run_asd_surrogates_rome.py` exists and is built to be resident; `delta_sbatch.sh` launches `run_campaign.py` and only that. So the handler finds `no_published_version` every cycle — asteer backlog 129, and the only joint left open |
| Promotion changing the science | **Not wired.** `apply_model()` resolves the version through the registry and leaves the chain alone; it is the one place the real weights parameter goes, once there is a LigandMPNN trainer |
| The supersession | **Not wired, and not for want of code.** `asteer.labels_workflow.MeasurementBridge` writes the record *and* supersedes the prediction on the design tree — it needs the plane that owns that tree, and this campaign runs designs and labels as separate IMPRESS campaigns in separate tasks |
| Corpus | Two stores: `records.jsonl` for the campaign and the `asteer.labels` queue for the trainers (asteer backlog 130) |

## Known gaps, in the order they will bite

1. **Nothing starts the surrogate service** (asteer backlog 129, `HPC ONLY`). Until it runs,
   nothing is published, so nothing is promoted. Everything else in the loop is laptop-complete.
2. **A LigandMPNN trainer.** `delta-small-molecule.yaml` designs sequences with LigandMPNN;
   ROME ships a trainer for `dauparas/ProteinMPNN` (`examples/impress_r/mpnn.py`), which is the
   thing to model it on. Then `apply_model()` sets the weights parameter and the loop closes
   for real. Note that the three surrogates are a *different* question: they are scorers, and
   B and C already have trainers.
3. **`goal_promotions` is the only internal end**, and it ends this campaign at its first
   promotion — cycle 1 whenever a version is already published. That is wrong about what the
   campaign is for, since its other product is the corpus the surrogates train on. asteer
   backlog 131, `needs decision`.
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
