"""``aucam-report`` — report to CM from any program (shell, C++, Fortran, ...).

    aucam-report emit [--score VALUE] [--metric KEY=VALUE]... [--metrics JSON]
                      [--iteration N]
    aucam-report signal                 # prints PAUSE, RESUME or CANCEL, or nothing
    aucam-report wait-resume [--interval SECONDS]
    aucam-report done [--rc N]          # last: finished with exit code N

Values are parsed as JSON when possible (``0.8``, ``true``, ``{"a": 1}``) and
kept as strings otherwise.  Settings come from the CM_* environment variables
that CM exports to the program.  Exit status: 0 on success, 2 when the
environment is not a CM workflow or a value is invalid, 1 on backend errors.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from . import Reporter, ReporterConfigError


def _value(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


#: argparse decides whether a lone "-1.2" is a value or an option with its own
#: pattern, which covers -12 and -1.2 but not -1.2e+02: that is read as an
#: option and the command fails with "expected one argument".  Ours also accepts
#: scientific notation, so a score may be written with or without "=".
_NEGATIVE_NUMBER = re.compile(r"^-\d+$|^-\d*\.\d+$|^-\d*\.?\d+[eE][-+]?\d+$")


def _accept_negative_numbers(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Let the parser read a negative number in any notation as a value."""
    parser._negative_number_matcher = _NEGATIVE_NUMBER  # noqa: SLF001
    return parser


def _metric(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    key, val = text.split("=", 1)
    return key, _value(val)


def _parser() -> argparse.ArgumentParser:
    p = _accept_negative_numbers(
        argparse.ArgumentParser(
            prog="aucam-report", description="Report to AuCaM from a workflow's program."
        )
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    e = _accept_negative_numbers(sub.add_parser("emit", help="send a report (score and metrics)"))
    e.add_argument("--score", type=_value, default=None, help="score (JSON or text)")
    e.add_argument(
        "--metric",
        type=_metric,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="one metric; repeatable",
    )
    e.add_argument(
        "--metrics",
        type=json.loads,
        default=None,
        help="metrics as a JSON object (merged with --metric)",
    )
    e.add_argument("--iteration", type=int, default=0)
    sub.add_parser("signal", help="print a pending PAUSE/RESUME/CANCEL signal, if any")
    w = sub.add_parser("wait-resume", help="block until RESUME or CANCEL arrives; print which")
    w.add_argument("--interval", type=float, default=1.0)
    d = sub.add_parser("done", help="send the final report: finished with exit code --rc")
    d.add_argument("--rc", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        rep = Reporter()
        if args.cmd == "emit":
            metrics = {} if args.metrics is None else args.metrics
            if not isinstance(metrics, dict):
                raise TypeError("--metrics must be a JSON object")
            metrics = {**metrics, **dict(args.metric)}
            rep.emit(score=args.score, metrics=metrics, iteration=args.iteration)
        elif args.cmd == "done":
            rep.done(args.rc)
        elif args.cmd == "signal":
            sig = rep.poll_signal()
            if sig:
                print(sig)
        else:
            print(rep.wait_for_resume(args.interval))
    except (ReporterConfigError, TypeError) as exc:
        print(f"aucam-report: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # backend unreachable, missing client library, ...
        print(f"aucam-report: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
