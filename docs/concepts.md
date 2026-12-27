# Concepts

| Term | Meaning |
|---|---|
| **Campaign** | One effort toward a goal, e.g. "run folding simulations until 50 high-confidence structures are found". It has workflow types, decision logic and a budget. |
| **Workflow** | One unit of work AuCaM launches and cancels: a simulation, an analysis, a bench experiment. A Python function that submits its work as AsyncFlow tasks, which can be programs in any language. |
| **Controller** | The campaign's decision logic: what to launch, what to stop, when the goal is reached. |
| **Policy cycle** | The controller's periodic step: observe, decide, act. It runs every `policy_interval_s` and whenever a workflow finishes. |
| **Scheduling policy** | Chooses which queued request starts next, and how much it gets. |
| **Budget** | The campaign's spending limits (CPU-hours, GPU-hours, LLM tokens, …) and how much work it may have in flight. |
| **Outcome** | What `run()` returns: why the campaign ended, counts, spending and the controller's summary. |

A workflow is any code that runs and, if it wants to be steered, reports a
score. That is the only contract, so one controller, scheduler and budget can
run simulations, learners and design pipelines alike. A workflow can even be
another AuCaM campaign.

## How the parts fit together

AuCaM sits between the driver that decides what to test and the engine that runs
it. Everything in the middle row below is replaceable.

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
- **Budget ledger** — what the campaign may spend, what it has spent, and what is
  set aside for the workflows now running. See [Budgets](budget.md).
- **Data backend** — how workflows report to AuCaM: in-process for local runs,
  Redis or Dragon for multi-node runs. See [Workflows](workflows.md).
- **Execution** — AuCaM runs each workflow as one unit of work on the engine (a
  block, on AsyncFlow), and the workflow submits its own work as tasks on it.
  *Why:* all work can then be launched, cancelled, followed and charged in the
  same way. A program needs a short
  [wrapper](workflows.md#running-a-program).
- **Engine** — created by you, with its RHAPSODY backends, and passed to AuCaM.
  *Why:* you know the machine; AuCaM checks that the engine has the
  [backends](running.md#the-engine-and-its-backends) the workflows name.
