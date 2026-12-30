"""Find tests where a learned limit replaces a declared "no limit".

A test that gives a workflow type a very large ``spending_limit`` means "no
limit", but unless it also passes ``learn=False`` the limit becomes the measured
cost of the type's first runs plus ``size_margin``.  A run that a loaded machine
made slower than that is then cancelled for exceeding its own limit, and the test
fails for a reason that has nothing to do with what it checks.

This is not collected as a test.  It is a plugin to run by hand after adding
tests, and it reports rather than asserts:

    python -m pytest tests -p tests.learned_limit_exposure \\
        -m "not slow and not integration and not gpu" -q

Two tests are expected in the report, because learning is what they are about:
``test_limits_above_zero.py::test_a_type_that_learned_a_cost_of_zero_keeps_its_limit``
and ``test_smarter_sizing.py::test_campaign_learns_resource_size_from_reports``.
Anything else wants ``learn=False`` on the type.

It replaces ``SchedulingPolicy.size`` while it runs, so
``test_api_snapshot.py`` fails under it.  That failure is this plugin, not the
public API.
"""

from __future__ import annotations

import collections

_HITS: dict[str, set[str]] = collections.defaultdict(set)
_CURRENT = {"test": "?"}

#: A limit at least this large is a stand-in for "no limit" rather than a budget.
NO_LIMIT = 100.0


def pytest_runtest_setup(item) -> None:
    _CURRENT["test"] = item.nodeid


def pytest_configure(config) -> None:
    from aucam.scheduler import SchedulingPolicy

    original = SchedulingPolicy.size

    def size(self, request, ctx):
        try:
            start = (ctx.start.spending_limit if ctx.start else {}) or {}
            requested = (ctx.requested.spending_limit if ctx.requested else {}) or {}
            for key, learned in (ctx.learned_cost or {}).items():
                declared = start.get(key)
                if declared is None or float(declared) < NO_LIMIT:
                    continue  # a real limit, not a stand-in for "no limit"
                if key in requested:
                    continue  # the controller named the amount itself
                if learned * (1 + self.size_margin) < float(declared):
                    _HITS[_CURRENT["test"]].add(f"{request.workflow_type}.{key}")
        except Exception:  # an observation must never fail a run
            pass
        return original(self, request, ctx)

    SchedulingPolicy.size = size


def pytest_sessionfinish(session, exitstatus) -> None:
    if not _HITS:
        print("\nno test had a learned limit replace a declared 'no limit'")
        return
    print(f"\n{len(_HITS)} test(s) where a learned limit replaced a declared 'no limit':")
    for test, keys in sorted(_HITS.items()):
        print(f"  {test}  {sorted(keys)}")
