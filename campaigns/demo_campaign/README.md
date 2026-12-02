# Demo campaign

One self-contained file, `run_campaign.py`, that uses every AuCaM feature a
campaign normally needs: two simulation types and an analysis triggered by
their results, a goal, a spending limit, cancellation, and a scheduling
policy that learns which type to prefer. Nothing to configure — no YAML, no
cluster.

```bash
cd campaigns/demo_campaign
python run_campaign.py
```

It is documented in full, section by section, in the [demo campaign
guide](../../docs/demo-campaign-guide.md): the flags that make a workflow
overspend, overuse its CPUs or misreport (so you can watch AuCaM react), what
the log lines mean, and what the campaign's own controller and policies do.

The run leaves `demo_summary.txt` beside it — the summary AuCaM also logs
(`--summary PATH`, or `--summary ""` to write nothing).

For the same campaign set up the way a cluster run is — YAML configuration,
Dragon, telemetry, a command-line workflow and a SLURM script — see
[`../hpc_campaign/`](../hpc_campaign/README.md).
