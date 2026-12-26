"""Shared knowledge of the campaigns under campaigns/, for the acceptance tests.

The unit suite can be green while a whole campaign is dead: it imports none of
them.  That has happened twice -- a stray `return` that stopped every type with
a budget_floor from launching, and a bad edit that left two campaigns unable to
compile.  These helpers let a test build and run the real thing.

Each campaign is reached through its own `run_campaign.py`, so this module holds
the few differences between them: how to build a spec, and what the CLI needs.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CAMPAIGNS = ROOT / "campaigns"


@dataclass(frozen=True)
class Campaign:
    name: str
    #: keyword arguments build_spec() needs besides `name`
    wants_ccfg: bool = True
    #: default config file, relative to the campaign directory
    config: str = "campaign_configs/campaign.yaml"
    #: arguments for a short end-to-end run
    run_args: tuple[str, ...] = ()
    #: it needs a science package this checkout does not carry
    external: str | None = None
    #: importable modules its own code needs before a spec can be built.  Not
    #: the same as `external`: these are ordinary dependencies, declared in the
    #: dev extra so CI covers the campaign, and named here so a leaner install
    #: skips it rather than failing.
    needs: tuple[str, ...] = ()
    #: it has no build_spec() of the usual shape
    no_build_spec: bool = False
    #: policy names its own scheduler.make_policy() accepts.  Most campaigns
    #: default to AuCaM's bandit in their spec, so a policy they wrote is
    #: reached only through this factory -- and so is tested only through it.
    policies: tuple[str, ...] = ()
    #: extra keyword arguments make_policy() needs
    policy_kwargs: dict = field(default_factory=dict)
    #: its workflow type names, for a campaign whose spec cannot be built here.
    #: A policy that treats its own types specially is only exercised when the
    #: requests carry the names it looks for.
    type_names: tuple[str, ...] = ()
    notes: str = ""


ALL: tuple[Campaign, ...] = (
    Campaign(
        "demo_campaign",
        wants_ccfg=False,
        config="",
        run_args=("--goal-analyses", "3"),
        policies=("bandit", "science", "fifo", "bandit_tight", "custom", "learn"),
    ),
    Campaign("hpc_campaign", run_args=("--goal-analyses", "3"), policies=("bandit", "fifo")),
    Campaign("ddsim_aucam", run_args=("--goal-n", "3")),
    Campaign("rose_campaign", run_args=("--seed", "1"), needs=("numpy",)),
    Campaign(
        "impeccable_campaign",
        external="IMPECCABLE_DIR (workflow-mini-apps)",
        policies=("impeccable", "fifo"),
        policy_kwargs={"capacity_cpus": 8.0},
        type_names=("ml1", "dock", "cg", "fg"),
    ),
    Campaign("impress_campaign", no_build_spec=True, external="the impress_a package"),
)

RUNNABLE = tuple(c for c in ALL if c.external is None)


def directory(c: Campaign) -> Path:
    return CAMPAIGNS / c.name


@contextlib.contextmanager
def campaign_context(c: Campaign):
    """Run a block with one campaign's directory importable and current.

    Every campaign carries its own `config`, `controller` and `workflows`
    modules, so they shadow each other in one process.  The modules a campaign
    imports stay in place for the whole block -- a dataclass resolves its own
    fields through `sys.modules[cls.__module__]`, so removing them before
    build_spec() runs breaks the build -- and are removed on the way out, which
    leaves the next campaign a clean slate.
    """
    d = directory(c)
    before = set(sys.modules)
    cwd = Path.cwd()
    sys.path.insert(0, str(d))
    try:
        os.chdir(d)
        yield d
    finally:
        os.chdir(cwd)
        if str(d) in sys.path:
            sys.path.remove(str(d))
        # Only this campaign's own modules. Dropping third-party packages too
        # would re-import them on the next campaign, and a C extension such as
        # numpy raises "cannot load module more than once per process".
        for name in set(sys.modules) - before:
            mod = sys.modules.get(name)
            path = getattr(mod, "__file__", None) or ""
            if path.startswith(str(d)):
                sys.modules.pop(name, None)


def _exec(c: Campaign, filename: str):
    """Import one of a campaign's files. Call inside campaign_context."""
    spec = importlib.util.spec_from_file_location(
        f"{c.name}__{filename[:-3]}", directory(c) / filename
    )
    module = importlib.util.module_from_spec(spec)
    # Register before executing: a dataclass resolves its own field types
    # through sys.modules[cls.__module__], so a module that is not there yet
    # fails with a bare AttributeError from inside dataclasses.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def built_spec(c: Campaign):
    """The campaign's CampaignSpec, while its own modules are still importable.

    Anything that calls back into the campaign's code -- a controller's
    decide(), a policy's size() -- has to run inside this block, because
    campaign_context() removes those modules on the way out.
    """
    with campaign_context(c):
        module = _exec(c, "run_campaign.py")
        if not c.wants_ccfg:
            yield module.build_spec(name=c.name)
            return
        ccfg = _exec(c, "config.py").load_campaign(str(directory(c) / c.config))
        try:
            spec = module.build_spec(name=c.name, ccfg=ccfg)
        except TypeError:
            spec = module.build_spec(c.name, ccfg)
        yield spec


def build_spec(c: Campaign):
    """The campaign's own CampaignSpec, built from its default config."""
    with built_spec(c) as spec:
        return spec


SUMMARY = re.compile(r"SUMMARY\s+[—-]\s+(.*)$", re.M)
PAIR = re.compile(r"(\w+)=([^\s]+(?:\s*\{[^}]*\})?)")


def parse_summary(text: str) -> dict[str, str]:
    """The one SUMMARY line every campaign prints, as a mapping.

    It is written by _CampaignInstance, so it reads the same whatever the
    science is -- which is what makes one comparison work across campaigns.
    """
    found = SUMMARY.findall(text)
    if not found:
        return {}
    return {k: v for k, v in PAIR.findall(found[-1])}


@dataclass
class Run:
    campaign: str
    returncode: int
    summary: dict[str, str] = field(default_factory=dict)
    log: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and bool(self.summary)

    def signature(self) -> dict[str, str]:
        """The part of the outcome that must not drift between two commits.

        Discrete counts and reasons only: spending is derived from wall time and
        differs between two runs of the same code, so comparing it would report
        noise as a regression.
        """
        keys = (
            "exit",
            "run",
            "ok",
            "cancelled",
            "failed",
            "stale",
            "walltime",
            "budget",
            "policy",
            "controller_errors",
            "cycle_errors",
            "hook_errors",
            "finish_errors",
            "unknown_dropped",
        )
        return {k: self.summary[k] for k in keys if k in self.summary}


def run(c: Campaign, *, root: Path = ROOT, extra: tuple[str, ...] = (), timeout: int = 900) -> Run:
    """Run one campaign to completion in `root`, and read its summary."""
    d = root / "campaigns" / c.name
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "AUCAM_LOG_LEVEL": "INFO"}
    proc = subprocess.run(
        [sys.executable, "run_campaign.py", *c.run_args, *extra],
        cwd=d,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = proc.stdout + proc.stderr
    return Run(c.name, proc.returncode, parse_summary(out), out)
