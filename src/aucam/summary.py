"""The end-of-campaign summary, as text.

A campaign's last word is a log line, and a log line can be lost: under
Dragon the IMPRESS path reconfigures root logging, so those records never
reach the job log and the exit reason is gone for the whole run.  This
renders the same facts as a block of text, which ``CampaignSpec.summary_path``
writes to a file at the end of a run.

``format_campaign_summary`` takes the ``CampaignOutcome`` that
``CampaignManager.run`` returns, so a campaign can also render it itself --
to print it, to append its own sections, or to keep it next to its results.
"""

from __future__ import annotations

from .types import CampaignOutcome

WIDTH = 72


def _section(lines: list[str], title: str, rows: list[str]) -> None:
    if rows:
        lines.append("")
        lines.append(f"  {title}")
        lines.extend(rows)


def _goal(goal: object) -> str:
    """One goal in a line: ``quality: sim_score >= 0.99 (maximize, 1 run)``."""
    if isinstance(goal, dict):
        get = goal.get
    else:

        def get(key, default=None):
            return getattr(goal, key, default)

    name = get("name", "?")
    metric = get("metric", "?")
    threshold = get("threshold")
    direction = get("direction", "")
    count = get("count", 1) or 1
    sign = "<=" if direction == "minimize" else ">="
    shown = (
        f"{name}: {metric} {sign} {threshold:g}" if threshold is not None else f"{name}: {metric}"
    )
    extra = [direction] if direction else []
    if count > 1:
        extra.append(f"{count} runs")
    types = get("workflows")
    if types:
        extra.append("from " + ", ".join(types))
    return shown + (f"  ({', '.join(extra)})" if extra else "")


def _summary_rows(summary: dict, indent: str = "    ") -> list[str]:
    """A controller's summary as rows, one level of nesting unfolded.

    A controller that groups its numbers -- ``{"impress": {"n": 3, ...}}`` --
    would otherwise get one row holding a dict's repr, which is the one place
    in this block a reader cannot scan.
    """
    if not isinstance(summary, dict):  # get_summary() is user code
        return [f"{indent}{line}" for line in str(summary).splitlines()]
    rows = []
    for key, value in sorted(summary.items(), key=lambda kv: str(kv[0])):
        if isinstance(value, dict) and value:
            rows.append(f"{indent}{key}:")
            rows.extend(_summary_rows(value, indent + "  "))
        else:
            rows.append(f"{indent}{str(key):<20}: {value}")
    return rows


# Reasons shown per workflow type: a controller that puts a score into each one
# gives as many reasons as it stopped workflows.
MAX_REASONS = 5


def _reason_rows(stop_reasons: dict[str, dict[str, int]]) -> list[str]:
    """The controller's reasons, the most frequent first."""
    rows = []
    for wf_type, reasons in sorted(stop_reasons.items()):
        ranked = sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))
        rows += [
            f"    {wf_type:<20}: " + " ".join(why.split()) + (f"  (x{n})" if n > 1 else "")
            for why, n in ranked[:MAX_REASONS]
        ]
        left = sum(n for _, n in ranked[MAX_REASONS:])
        if left:
            rows.append(f"    {wf_type:<20}: {left} more, for other reasons")
    return rows


def format_campaign_summary(outcome: CampaignOutcome) -> str:
    """The campaign's outcome as a block of text, ending in a newline."""
    run = {
        t: outcome.completed.get(t, 0) + outcome.cancelled.get(t, 0) + outcome.failed.get(t, 0)
        for t in set(outcome.completed) | set(outcome.cancelled) | set(outcome.failed)
    }
    n_run = sum(run.values())
    n_ok = sum(outcome.completed.values())
    # Completions the controller ended with FINISH: without this a quality-led
    # campaign looks as though nothing was steered at all.
    n_finished = sum(outcome.finished.values())
    n_cancel = sum(outcome.cancelled.values())
    n_fail = sum(outcome.failed.values())

    lines = [
        "=" * WIDTH,
        f"  CAMPAIGN SUMMARY  {outcome.campaign_name}",
        "=" * WIDTH,
        f"  exit             : {outcome.exit_reason}",
        f"  goal reached     : {outcome.goal_reached}",
        f"  elapsed          : {outcome.elapsed_s:.1f}s",
        "",
        f"  workflows run    : {n_run}",
        f"    completed      : {n_ok}" + (f"  ({n_finished} finished early)" if n_finished else ""),
        f"    cancelled      : {n_cancel}"
        + (f"  (cancel rate {100 * n_cancel / n_run:.0f}%)" if n_run else ""),
        f"    failed         : {n_fail}",
        f"    at its limit   : {outcome.budget_cancels} budget",
        f"    unfit dropped  : {outcome.unfit_dropped}",
        f"  controller errors: {outcome.controller_errors}",
    ]

    # Per type, when there is more than one: which kind of work went wrong.
    if len(run) > 1:
        _section(
            lines,
            "by workflow type:",
            [
                f"    {t:<20}: {outcome.completed.get(t, 0)} ok"
                + (
                    f" ({outcome.finished.get(t, 0)} finished early)"
                    if outcome.finished.get(t)
                    else ""
                )
                + f", {outcome.cancelled.get(t, 0)} cancelled,"
                f" {outcome.failed.get(t, 0)} failed"
                for t in sorted(run)
            ],
        )

    _section(
        lines, "spent:", [f"    {k:<20}: {v:.6f}" for k, v in sorted((outcome.spent or {}).items())]
    )
    _section(
        lines,
        "not charged (missing from spent):",
        [
            f"    {t:<20}: {', '.join(keys)}"
            for t, keys in sorted((outcome.uncharged or {}).items())
        ],
    )
    _section(lines, "goals:", [f"    {_goal(g)}" for g in (outcome.goals or [])])
    _section(
        lines,
        "model usage:",
        [f"    {k:<20}: {v}" for k, v in sorted((outcome.model_usage or {}).items())],
    )

    _section(lines, "stopped by the controller:", _reason_rows(outcome.stop_reasons or {}))

    # The problems a user would otherwise find only by reading the job log:
    # a type that was set aside, a workflow misreporting, a goal that can never
    # be reached, why runs failed.
    set_aside = [f"    {t:<20}: {why}" for t, why in sorted((outcome.quarantined or {}).items())]
    if outcome.quarantine_dropped:
        set_aside.append(f"    {'requests dropped':<20}: {outcome.quarantine_dropped}")
    _section(lines, "set aside (not launched again):", set_aside)
    _section(
        lines,
        "could never run:",
        [f"    {t:<20}: {why}" for t, why in sorted((outcome.stranded or {}).items())],
    )
    _section(
        lines,
        "failures:",
        [f"    {t:<20}: {e}" for t, e in sorted((outcome.failure_examples or {}).items())],
    )
    _section(
        lines,
        "goals without data:",
        [f"    {m:<20}: {why}" for m, why in sorted((outcome.goals_without_data or {}).items())],
    )
    _section(
        lines,
        "report issues (values dropped or replaced):",
        [
            f"    {t:<20}: " + ", ".join(f"{k} x{v}" for k, v in sorted(fields.items()))
            for t, fields in sorted((outcome.report_issues or {}).items())
        ],
    )
    _section(lines, "controller summary:", _summary_rows(outcome.summary or {}))

    lines.append("=" * WIDTH)
    return "\n".join(lines) + "\n"
