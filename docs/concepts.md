# Concepts

| Term | Meaning |
|---|---|
| **Campaign** | One effort toward a goal, e.g. "run folding simulations until 50 high-confidence structures are found". It has workflow types, decision logic and a budget. |
| **Workflow** | One unit of work AuCaM launches and cancels: a simulation, an analysis, a bench experiment. A Python function, or a program in any language. |
| **Controller** | The campaign's decision logic: what to launch, what to stop, when the goal is reached. |
| **Policy cycle** | The controller's periodic step: observe, decide, act. It runs every `policy_interval_s` and whenever a workflow finishes. |
| **Scheduling policy** | Chooses which queued request starts next, and how much it gets. |
| **Budget** | The campaign's capacity (CPUs and GPUs at once) and its spending limits (CPU-hours, GPU-hours, LLM tokens, …). |
| **Outcome** | What `run()` returns: why the campaign ended, counts, spending and the controller's summary. |

A workflow is any code that runs and, if it wants to be steered, reports a
score. That is the only contract, so one controller, scheduler and budget can
run simulations, learners and design pipelines alike. A workflow can even be
another AuCaM campaign.

## How the parts fit together

![AuCaM architecture](figures/aucam-architecture.png)

- **Campaign manager** — runs one campaign at a time and returns its outcome.
  *Why:* the caller decides what to run next from each outcome.
- **Controller** — built-in rules cover launching, cancelling and goals without
  code; [replace or extend them](controller.md) with your own logic, an ADR
  policy or a language model. *Why:* what counts as a poor result depends on
  the science. On its own, AuCaM cancels a workflow only when it stops
  reporting, runs too long, or goes past its limits.
- **Queue and scheduler** — a request starts when a slot, its CPUs / GPUs and
  its share of the budget are all free. *Why:* work held in AuCaM's queue can
  still be re-ranked, re-sized or dropped; work handed to the backend can only
  be cancelled. See [Scheduling](scheduling.md).
- **Budget ledger** — what the campaign may spend, what it has spent, and what
  running workflows are held at. See [Budgets](budget.md).
- **Data backend** — how workflows report to AuCaM: in-process for local runs,
  Redis or Dragon for multi-node runs. See [Workflows](workflows.md).
- **Execution** — every workflow runs as one AsyncFlow block on a RHAPSODY
  backend, so both kinds are launched, cancelled and charged the same way.

## One policy cycle

1. Three simulations are running. A cycle starts, because `policy_interval_s`
   has passed or a workflow has just finished.
2. AuCaM collects each simulation's latest report, the queue and the budget, and
   passes them to the controller.
3. The controller cancels a simulation scoring 0.1, below its 0.4 threshold, and
   requests a new one.
4. Once the cancelled simulation has ended and its spending is recorded, the
   scheduler starts the new one in its place.
