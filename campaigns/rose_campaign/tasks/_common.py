"""Shared bits for the ROSE task scripts.

Every script takes --workdir and reads and writes only inside it.  ROSE's own
examples chain through pickles in the current directory, which is fine for one
learner but not for a campaign running many at once: AuCaM gives each workflow
(and each parallel learner within one) its own directory so their state cannot
collide.
"""

from __future__ import annotations

import argparse
import pickle
import zlib
from pathlib import Path

import numpy as np

SIM_OUT = "sim_output.pkl"
TRAIN_OUT = "train_output.pkl"
ACL_OUT = "acl_output.pkl"


def parse_args(**extra: tuple) -> argparse.Namespace:
    """--workdir plus any (flag, type, default) triples a script needs."""
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", default=".", help="directory holding this learner's state")
    for flag, (kind, default) in extra.items():
        p.add_argument(f"--{flag}", type=kind, default=default)
    args = p.parse_args()
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    return args


def rng(seed: int | None, workdir: str, *salt: int):
    """A random generator: fresh entropy when seed is None, otherwise
    reproducible and still different for every learner directory (and every
    `salt`, e.g. how many points are labelled so far)."""
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng([seed, zlib.crc32(str(Path(workdir).resolve()).encode()), *salt])


def load(workdir: str, name: str):
    with open(Path(workdir) / name, "rb") as f:
        return pickle.load(f)


def save(workdir: str, name: str, obj) -> Path:
    path = Path(workdir) / name
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return path
