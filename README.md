# AuCaM — Autonomous Campaign Manager

Runs scientific campaigns on HPC and in self-driving labs: one goal, one budget,
every decision made from live results.

## Install

```bash
pip install aucam    # Python 3.11 or newer
```

## The problem

Agentic tools now decide a great deal for themselves. An agentic design system
picks its own next experiment, composes a workflow for it, runs it and updates
its candidates. An active-learning toolkit decides what to simulate next and
stops when its model is good enough.

What none of them does is run the *campaign* those runs belong to. A campaign is
many runs at once, each on its own problem, sharing one allocation toward one
goal. Across those runs, something must keep deciding:

1. Where should the next resources go?
2. When is a result good enough to stop working on it?
3. When do we stop spending on a direction that is not paying off?
4. What should the next campaign try?

Today every project answers these by hand, in a script that is written once and
thrown away. AuCaM is that layer: written once, reused by every campaign,
whatever the science.

## What AuCaM provides

One capability per decision, none of it written per project:

| | |
|---|---|
| **Resources where they are needed most** | The allocation is directed run after run, instead of a split fixed at the start. What "needed most" means is the campaign's to define: progress so far, priority, or whichever arm is being starved. |
| **Steering from live results** | Runs report how they are doing while they run, so one can be ended as soon as it is good enough — and cancelled as soon as it clearly will not be. |
| **One budget, early stops** | Every run's cost counts against one campaign limit, in whatever units the campaign spends: node-hours, GPU-hours, robot time, tokens. |
| **Goal in, outcome out** | The caller states the goal and the limits once, and gets back what was found and what it cost. |

## Three loops

AuCaM owns the middle one.

- **Run loop** — inside a single workflow: an agentic designer, an active
  learner, a simulation that iterates. It decides what that one run does next.
- **Campaign loop** — AuCaM: launch, cancel, size, stop, across the runs of one
  campaign, from their live reports and the budget left.
- **Discovery loop** — above AuCaM: a researcher, a script, an optimizer or a
  hypothesis-generation agent that reads one campaign's outcome and proposes the
  next.

![AuCaM as the middle layer of the agent stack](docs/figures/aucam-agents-schematic.png)

*The same three loops as a stack: reasoning models hand down a goal and a
budget, AuCaM runs the campaign inside them, and domain agents and plain
workflows execute. Each layer reports back up — live scores to AuCaM, the
outcome to whatever proposes the next campaign.*

Who makes the campaign's decisions is pluggable: a plain rule, an optimizer, or
a frontier model steering from inside. A decision here commits hours of compute,
and there is one per policy cycle rather than one per task, so the best model is
affordable at this layer long before it is at the bottom.

## It is a framework, not a workflow engine

A *workflow* in AuCaM is any code that runs and, if it wants to be steered,
reports a score. That is the only contract. Simulations, ML learners, agentic
design pipelines and robotic experiments all satisfy it, which is why the same
controller, scheduler and budget run all of them.

The contract is about what AuCaM can do to a workflow — start it, hear from it,
steer it, stop it — not about what the workflow is. Those four hold for a robotic
experiment as readily as for a simulation — and for another campaign too.

### Campaigns of campaigns

A workflow can itself be an AuCaM campaign. Running a set of hypotheses is the
same problem one level up: each hypothesis is a campaign, each campaign reports
what it found and what it cost, and something must decide which hypotheses
deserve more of the allocation, which are good enough, which to abandon, and
what to try next.

Those are the same four decisions, so they are served by the same mechanisms —
the same budget ledger, the same scheduler and policies, the same goals, rules
and dependencies — applied to campaigns instead of runs. The layer does not
change; only what it is managing does.

The mechanisms are deliberately abstract:

- **Cost** is a dict of named resources, so a campaign of campaigns charges
  campaigns to the same ledger that a campaign of simulations charges runs.
- **A report** is a score and a bag of metrics; what they mean is the campaign's
  business.
- **A goal** reads metrics across everything running, including work that has
  not finished, and ends the campaign when it is satisfied.
- **A policy** sees what has been reported and what is left to spend, and says
  what runs next and how much it gets.

Define those four for your concept and AuCaM manages it, whether the thing being
managed is a simulation, a protein design run, a bench experiment, or another
campaign.
