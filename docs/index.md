# AuCaM

**Autonomous Campaign Manager**

AuCaM runs a scientific campaign on HPC: many workflows at once, sharing one
allocation and one budget, toward one goal. You describe the workflows, the
decision logic and the limits. AuCaM launches, watches and steers the workflows
from their live results, and returns what was found and what it cost.

## What it does

- **Directs resources**: a scheduling policy decides which workflow type runs
  next, and how much each workflow gets.
- **Steers running workflows**: workflows report scores while they run. A
  controller ends those that are good enough and cancels those that will not be.
- **Keeps one budget**: every workflow's spending counts against one campaign
  limit, in the units the campaign uses, such as node-hours or tokens.
- **Ends on a goal**: the campaign stops when its goal is met or its budget is
  spent.

A workflow is any code that runs and, to be steered, reports a score: a Python
function or a command-line program in any language.

![AuCaM as the middle layer of the agent stack](figures/aucam-agents-schematic.png)

## Where to go next

- [Installation](getting-started/installation.md)
- [Quick start](getting-started/quick-start.md): a small campaign on a laptop
- [Demo campaign](demo-campaign-guide.md): one file that uses every part of the API
- [Campaign developer guide](campaign-developer-guide.md): write your own campaign
- [Architecture overview](architecture-overview.md): how the parts fit together

AuCaM builds on [AsyncFlow](https://radical-cybertools.github.io/radical.asyncflow/)
and [RHAPSODY](https://radical-cybertools.github.io/rhapsody/).
