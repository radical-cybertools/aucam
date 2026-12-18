#!/usr/bin/env python3
"""Find a borderline arm: one that pays SOMETIMES.

The ladder's upper rungs have nothing to do unless some runs fail.  `prune` can
only earn its keep by cancelling a run that is not paying, and the bandit can
only learn if the types differ.  With every arm clearing every bar there is no
decision to make, which is what the first sweep showed.

`difficulty` is close to a step: make_specs.py records 0.4 clearing every bar
and 0.45 clearing none, over 29 runs each.  `diffusion_steps` is the knob that
works against it -- the base spec says 20..200 moves `ss_fraction` by 0.30 and
"can pull a chain back over its bars after difficulty has pushed it under" --
so a marginal arm is a hard target given more sampling to compensate.

This runs the chain directly, without AuCaM, and reports how often it clears:

    python calibrate.py --specs-dir /path/to/IMPRESS/agent/campaigns
    python calibrate.py --difficulty 0.42 0.45 0.48 --steps 50 120 --trials 20

Aim for a cell near 50%.  Put the winning pair in make_specs.py's ARMS, and
record the measured rate in the README the way ROSE records `random` 19/40 --
as setup, not as a finding.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import tempfile

import yaml


def pass_rate(
    base_spec: pathlib.Path, difficulty: float, steps: int, trials: int, toolkits: str | None
) -> tuple[int, int]:
    """How many of `trials` runs cleared every bounded objective."""
    spec = yaml.safe_load(base_spec.read_text())
    params = spec.setdefault("params", {})
    params.setdefault("mock_rfd3_design", {})["difficulty"] = difficulty
    params["mock_rfd3_design"]["diffusion_steps"] = steps

    cleared = 0
    with tempfile.TemporaryDirectory() as tmp:
        for trial in range(trials):
            for offset, tool in enumerate(sorted(params)):
                if isinstance(params[tool], dict):
                    params[tool]["seed"] = (trial * 1000 + offset * 17) % 2147483647
            path = pathlib.Path(tmp) / f"arm-{trial}.yaml"
            path.write_text(yaml.safe_dump(spec, sort_keys=False))
            env = {"IMPRESS_A_RUN_ROOT": tempfile.mkdtemp(dir=tmp)}
            if toolkits:
                env["IMPRESS_A_TOOLKITS"] = toolkits
            proc = subprocess.run(
                ["impress-a", "run", str(path), "--model", "D"],
                capture_output=True,
                text=True,
                env={**__import__("os").environ, **env},
            )
            # A cleared run prints its front; "front: 0" is a run that found
            # nothing meeting every bar.
            out = proc.stdout + proc.stderr
            for line in out.splitlines():
                if "front:" in line:
                    try:
                        if int(line.split("front:")[1].split()[0]) > 0:
                            cleared += 1
                    except (IndexError, ValueError):
                        pass
                    break
    return cleared, trials


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--specs-dir", required=True)
    ap.add_argument("--base", default="mock-yield-marginal.yaml")
    ap.add_argument("--difficulty", type=float, nargs="+", default=[0.40, 0.42, 0.45, 0.48, 0.50])
    ap.add_argument("--steps", type=int, nargs="+", default=[50])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument(
        "--toolkits", default=None, help="IMPRESS_A_TOOLKITS, if a non-editable install needs it"
    )
    ap.add_argument("--out", default=None, help="write the grid as JSON")
    args = ap.parse_args()

    base = pathlib.Path(args.specs_dir) / args.base
    if not base.is_file():
        raise SystemExit(f"no such spec: {base}")

    grid = []
    print(f"{'difficulty':>11}{'steps':>8}{'clears':>10}{'rate':>8}")
    for steps in args.steps:
        for difficulty in args.difficulty:
            got, n = pass_rate(base, difficulty, steps, args.trials, args.toolkits)
            rate = got / n if n else 0.0
            flag = "  <-- marginal" if 0.3 <= rate <= 0.7 else ""
            print(f"{difficulty:>11.2f}{steps:>8}{f'{got}/{n}':>10}{rate:>7.0%}{flag}")
            grid.append(
                {
                    "difficulty": difficulty,
                    "diffusion_steps": steps,
                    "cleared": got,
                    "trials": n,
                    "rate": rate,
                }
            )
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(grid, indent=1))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
