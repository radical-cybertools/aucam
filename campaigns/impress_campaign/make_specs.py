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
#: MEASURED at IMPRESS_A_MOCK_SPREAD=6, target_front 3, stagnation_limit 4,
#: 8 seeds per arm -- how often a run of each type clears every bounded
#: objective. These rates are the point of the three arms, and a value that
#: silently produces a campaign with nothing to show is one where `marginal`
#: clears 8/8: then the only decision left is to avoid the obvious dead end,
#: which a bandit solves in three pulls.
#:
#:   high_yield  0.25   8/8   always pays
#:   marginal    0.65   2/4   pays SOMETIMES, at 2x the cost per design -- the arm that has to be weighed
#:   dead_end    0.75   0/8   never pays
#:
#: The spread matters more than the difficulty. At spread 3 the transition is a
#: cliff (0.52 clears 4/6, 0.55 clears 0/6); at spread 6 the band is wide enough
#: for an arm to sit inside it.
ARMS = {
    "high": (0.25, "always pays: clears its bars and stops, about 4 cycles"),
    "marginal": (0.65, "pays about 3 times in 5: the type the scheduler must weigh"),
    "dead": (0.75, "never pays; IMPRESS stops each run on its own stagnation"),
}

#: Three numbers decide whether these specs measure anything, and all three
#: were wrong before.
#:
#: `target_front` must be FINITE. At 99 no run can ever satisfy it, so every
#: run -- succeeding or not -- burns `max_cycles`, every type costs the same,
#: and a scheduler has nothing to tell apart. At 3 a run that is going to
#: succeed stops at about 4 cycles.
#:
#: `stagnation_limit` stays at IMPRESS's own default. It is the framework's
#: version of pruning: at 4, a dead_end run is stopped after 4 cycles without
#: front movement, costing about what a success costs. Raising it would make
#: dead ends expensive and flatter AuCaM's prune rung for free, which is why
#: it is left alone.
#:
#: `max_cycles` only bounds a run the other two have not already stopped.
TARGET_FRONT = 3
MAX_CYCLES = 12
STAGNATION_LIMIT = 4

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
    base: str, base_path: Path, out: Path, arm: str, difficulty: float, steps: int | None = None
) -> Path:
    """One arm's spec: the base spec with four lines changed.

    A textual edit rather than a YAML round-trip, so the base spec's own
    comments -- which say what every threshold and knob means -- survive into
    each arm.
    """
    name = f"mock-yield-{arm}"
    text = _set_scalar(base, "campaign_id", name, arm)
    text = _set_scalar(text, "difficulty", difficulty, arm)
    if steps is not None:
        text = _set_scalar(text, "diffusion_steps", steps, arm)
    text = _set_scalar(text, "target_front", TARGET_FRONT, arm)
    text = _set_scalar(text, "max_cycles", MAX_CYCLES, arm)
    text = _set_scalar(text, "stagnation_limit", STAGNATION_LIMIT, arm)
    header = (
        f"# GENERATED by campaigns/impress_campaign/make_specs.py -- do not edit.\n"
        f"# From: {base_path.name}, in the IMPRESS checkout\n"
        f"# Arm:  {arm} (difficulty {difficulty}: {ARMS[arm][1]})\n"
        f"#\n"
        f"# target_front {TARGET_FRONT} is finite ON PURPOSE: at 99 no run can satisfy\n"
        f"# it, so every run burns max_cycles, every type costs the same, and there is\n"
        f"# nothing for a scheduler to tell apart. stagnation_limit {STAGNATION_LIMIT} is\n"
        f"# IMPRESS's own default and is left alone -- it is the framework's own pruning,\n"
        f"# and raising it would make dead ends expensive and flatter AuCaM for free.\n"
        f"#\n"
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
        "--marginal-steps",
        type=int,
        default=BORDERLINE_STEPS,
        metavar="N",
        help=f"diffusion_steps for the marginal arm, which works against its "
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
        steps = args.marginal_steps if arm == "marginal" else None
        print(f"wrote {_write_arm(base, base_path, out, arm, difficulty, steps)}")
    print(f"\nRun the experiments with --specs-dir {out} (the scripts do).")


if __name__ == "__main__":
    main()
