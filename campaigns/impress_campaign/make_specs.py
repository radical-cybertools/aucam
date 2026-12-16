#!/usr/bin/env python3
"""Write the experiments' six IMPRESS specs from IMPRESS's own mock spec.

The experiments need three workflow types that differ in how hard the target
is -- tractable, borderline, refractory -- and, for experiment 2, three more
that keep improving a design instead of stopping at the first one that clears
every bar.

They are not kept in this repository.  IMPRESS owns the spec format, its
thresholds and its chain, and a copy here would go stale the moment IMPRESS
changed any of them.  So each arm is derived from
`mock-small-molecule-binding.yaml` in the IMPRESS checkout, as a textual edit
of three lines, which keeps that file's own comments in every arm:

    campaign_id                            the arm's name, for provenance
    params.mock_rfd3_design.difficulty     how hard the target is
    target_front / max_cycles              (quality arms) keep improving

`difficulty` is the one knob in the mock spec with no counterpart on the real
tools, and the base spec says what its values mean: 0.25 "passes everything";
around 0.5 "the backbone misses its 0.5 acceptance threshold while staying
over the 0.3 integrity floor -- a weak design, trust untouched"; above ~0.75
it goes under that floor, "an integrity failure" that demotes the pattern.
The three arms are those three regimes, which is what gives the scheduler
something to learn: one type that pays, one that sometimes does, one that
rarely does.

    python make_specs.py                 # into ./specs, from $IMPRESS_DIR
    python make_specs.py --from <spec>   # from another base spec
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

# arm -> (difficulty, what it is).  The middle one is a calibration, not a
# reading of the base spec: at the 0.5 that spec calls "a weak design" the arm
# never cleared a bar at all (0 of 34 runs on 2026-12-03), which makes it
# indistinguishable from refractory and leaves the scheduler only one live arm
# to find.  What the experiment wants is an arm that pays *sometimes*, so the
# default sits between "passes everything" (0.25) and that, and --borderline
# moves it: see "Calibrating the arms" in README.md.
ARMS = {
    "tractable": (0.25, "clears every bar on its first cycle"),
    "borderline": (0.5, "sometimes clears: the arm the scheduler has to weigh"),
    "refractory": (0.8, "under the integrity floor: the pattern is demoted"),
}

#: The borderline arm's second knob, and the reason it has one.  `difficulty`
#: turned out to be close to a step: 0.4 cleared every bar, 0.45 and 0.5 cleared
#: none, over 29 runs each (2026-12-03).  The base spec names the knob that
#: works against it -- `diffusion_steps`, 20 to 200, moves `ss_fraction` by 0.30
#: and "can pull a chain back over its bars after difficulty has pushed it
#: under" -- so this arm is a hard target whose chain is given more sampling to
#: compensate, which is also what a scientist would do.  The two together make
#: the arm marginal by construction rather than by bisection.  None leaves the
#: base spec's value (50); --borderline-steps moves it.
BORDERLINE_STEPS = 110
# Experiment 2 asks for N good designs, so a run must be allowed to keep
# improving: the controller, not the spec, decides when it has had enough.
QUALITY_TARGET_FRONT = 8
QUALITY_MAX_CYCLES = 40


def _base_spec(given: str | None) -> Path:
    if given:
        path = Path(given)
    elif impress_dir := os.environ.get("IMPRESS_DIR"):
        path = Path(impress_dir) / "agent" / "campaigns" / "mock-small-molecule-binding.yaml"
    else:
        try:
            import impress_a  # noqa: PLC0415 - only to locate an editable checkout
        except ModuleNotFoundError:
            raise SystemExit(
                "no base spec: set IMPRESS_DIR to your IMPRESS checkout, or pass --from"
            ) from None
        path = (
            Path(impress_a.__file__).resolve().parents[2]
            / "campaigns"
            / "mock-small-molecule-binding.yaml"
        )
    if not path.is_file():
        raise SystemExit(f"no base spec at {path} (pass --from)")
    return path


def _set_scalar(text: str, key: str, value: object, where: str) -> str:
    """Replace one `key: value` line, and refuse if it is not there exactly once."""
    pattern = re.compile(rf"^(?P<indent>\s*){re.escape(key)}:[ \t]*\S.*$", re.M)
    found = pattern.findall(text)
    if len(found) != 1:
        raise SystemExit(
            f"{where}: expected one '{key}:' line, found {len(found)}. "
            "The base spec has changed shape; update make_specs.py."
        )
    return pattern.sub(lambda m: f"{m.group('indent')}{key}: {value}", text, count=1)


def _write_arm(
    base: str,
    base_path: Path,
    out: Path,
    name: str,
    difficulty: float,
    quality: bool,
    steps: int | None = None,
):
    text = _set_scalar(base, "campaign_id", name, name)
    text = _set_scalar(text, "difficulty", difficulty, name)
    if steps is not None:
        text = _set_scalar(text, "diffusion_steps", steps, name)
    if quality:
        text = _set_scalar(text, "target_front", QUALITY_TARGET_FRONT, name)
        text = _set_scalar(text, "max_cycles", QUALITY_MAX_CYCLES, name)
    header = (
        f"# GENERATED by campaigns/impress_campaign/make_specs.py -- do not edit.\n"
        f"# From: {base_path}\n"
        f"# Arm:  {name} (difficulty {difficulty}: {ARMS[name.split('-')[-1]][1]})\n"
        + (
            f"# Experiment 2: target_front {QUALITY_TARGET_FRONT} and max_cycles "
            f"{QUALITY_MAX_CYCLES}, so a run keeps improving its design until the\n"
            f"#               campaign's controller stops it.\n"
            if quality
            else ""
        )
        + "#\n"
    )
    path = out / f"{name}.yaml"
    path.write_text(header + text)
    return path


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--from", dest="base", default=None, help="base spec (default: $IMPRESS_DIR)")
    p.add_argument("--out", default="specs", help="where to write the arms")
    for arm, (difficulty, what) in ARMS.items():
        p.add_argument(
            f"--{arm}",
            type=float,
            default=difficulty,
            metavar="DIFFICULTY",
            help=f"{what} (default {difficulty})",
        )
    p.add_argument(
        "--borderline-steps",
        type=int,
        default=BORDERLINE_STEPS,
        metavar="N",
        help=f"diffusion_steps for the borderline arm, which works against its "
        f"difficulty (default {BORDERLINE_STEPS}; the base spec's own value is 50)",
    )
    args = p.parse_args()
    for arm in ARMS:
        ARMS[arm] = (getattr(args, arm), ARMS[arm][1])

    base_path = _base_spec(args.base)
    base = base_path.read_text()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for arm, (difficulty, _) in ARMS.items():
        steps = args.borderline_steps if arm == "borderline" else None
        for prefix, quality in (("mock-binding", False), ("mock-quality", True)):
            path = _write_arm(base, base_path, out, f"{prefix}-{arm}", difficulty, quality, steps)
            print(f"wrote {path}")
    print(f"\nRun the experiments with --specs-dir {out} (the scripts do).")


if __name__ == "__main__":
    main()
