# AuCaM — Autonomous Campaign Manager

**AuCaM** runs scientific campaigns on HPC and in self-driving labs: one goal,
one budget, every decision made from live results.

A campaign is many runs at once, sharing one allocation toward one goal. Someone
has to keep deciding which run starts next, when a result is good enough, and
when to stop spending on something that does not work. AuCaM makes these
decisions, for any campaign.

- **Resources where they are needed most** — a scheduling policy directs the
  allocation run after run, instead of a split fixed at the start.
- **Steering from live results** — a run ends as soon as it is good enough, and is
  cancelled as soon as it is clear that it will not be.
- **One budget** — every run counts against one campaign limit, in whatever
  units the campaign spends: CPU-hours, GPU-hours, robot time, tokens.
- **Goal in, outcome out** — state the goal and the limits once; get back what
  was found and what it cost.

## Where AuCaM fits

A scientific study has three loops, one inside the other. AuCaM runs the middle
one:

- **Run loop** — inside one workflow: a simulation, an active learner or an
  agentic designer decides what that run does next.
- **Campaign loop** — AuCaM launches, cancels, sizes and stops the runs of one
  campaign, from their live reports and the budget left.
- **Discovery loop** — a researcher, a script or an agent reads the campaign's
  outcome and proposes the next one.

![AuCaM as the middle layer of the agent stack](figures/aucam-agents-schematic.png)

AuCaM builds on two other RADICAL-Cybertools:
[AsyncFlow](https://radical-cybertools.github.io/radical.asyncflow/) runs each
workflow, and [RHAPSODY](https://radical-cybertools.github.io/rhapsody/) places
its tasks on the allocation.

## Next

- [Installation](installation.md) and [Quick start](quickstart.md)
- [Concepts](concepts.md) — how the parts fit together, and why
- [Science campaigns](campaigns.md) — what AuCaM adds in three examples
- [Migrating from 0.2.0](migration.md) — if you have a campaign on the previous release
