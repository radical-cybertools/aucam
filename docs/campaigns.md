# Science campaigns

Three example campaigns. Each compares the same work with and without AuCaM
deciding where the resources go. The scientific tools are replaced by stand-ins,
so the results show how the budget is used, not new science.

![Three campaigns with and without AuCaM: IMPECCABLE 9 against 4 campaigns, IMPRESS 85 against 57 designs, ROSE 240 against 493 seconds](figures/science_campaigns.png)

## Drug discovery with IMPECCABLE

**Goal:** confirm a promising compound (a *lead*) for each of 4 target proteins.
Each target is screened in four stages, and the last one is by far the most
expensive.

**Without AuCaM**, every target gets a fixed quarter of the budget. What an easy
target saves cannot help a difficult one.

**With AuCaM**, all targets share one budget. The controller spends it on the
compound most likely to be confirmed, and stops work on a target once it has its
lead.

**Result:** 9 of 10 campaigns found a lead for every target, against 4 of 10,
for about the same spending.

[Details and how to run it](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/impeccable_campaign)

## Protein design with IMPRESS

**Goal:** get as many good protein designs as possible from a fixed budget.
There are three types of design run: one nearly always succeeds, one sometimes
does, and one never does. Nobody knows in advance which is which.

**Without AuCaM's scheduler**, the budget is split evenly between the types.

**With it**, AuCaM learns which type pays off and launches it more often.

**Result:** 85 good designs on average instead of 57, for the same budget.

[Details and how to run it](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/impress_campaign)

## Active learning with ROSE

**Goal:** train six surrogate models to the required accuracy as fast as
possible, on 12 CPUs. Each model can be trained with six strategies, and nobody
knows in advance which will work, so 36 learners share the CPUs.

**Without AuCaM**, each learner keeps the CPUs it starts with.

**With AuCaM**, CPUs move to the learners that make progress, and learners that
look unable to reach the required accuracy are stopped early.

**Result:** all six models were ready in about half the time (240 s instead of
493 s), with 45 % fewer CPU-hours.

[Details and how to run it](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/rose_campaign)
