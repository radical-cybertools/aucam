"""The public API of AuCaM as data, and a check that it has not changed.

What other people's code depends on: every name in ``src.aucam.__all__`` and
the public names of ``src.aucam_client`` — classes (their fields, public
methods and constructor parameters), functions (their parameters), enums
(their members) — and the ``aucam-report`` command (subcommands and options).

``tests/test_api_snapshot.py`` compares it with ``tests/data/api_snapshot.json``.
After an intended change (a new option, a new field), update the file::

    python -m tests.api_snapshot --update

and say in the commit message what changed for users.  Removing or renaming
anything, or adding a required parameter, breaks callers: avoid it, or note it
in the release notes.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import inspect
import json
import sys
from pathlib import Path
from typing import Any

SNAPSHOT = Path(__file__).parent / "data" / "api_snapshot.json"


def _default(value: Any) -> str | None:
    if value is inspect.Parameter.empty:
        return None
    if callable(value) and not isinstance(value, (type, enum.Enum)):
        return "<callable>"  # a repr with a memory address would never match
    if isinstance(value, (set, frozenset)):
        return repr(sorted(value, key=repr))
    return repr(value)


def _annotation(ann: Any) -> str | None:
    """An annotation as text that reads the same on every Python version."""
    if ann is inspect.Parameter.empty:
        return None
    if isinstance(ann, type):
        return (
            ann.__qualname__
            if ann.__module__ == "builtins"
            else f"{ann.__module__}.{ann.__qualname__}"
        )
    return str(ann)


def _params(fn: Any) -> list[dict] | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    out = []
    for p in sig.parameters.values():
        out.append(
            {
                "name": p.name,
                "kind": p.kind.name,
                "annotation": _annotation(p.annotation),
                "default": _default(p.default),
            }
        )
    return out


def _field_default(f: dataclasses.Field) -> str:
    if f.default is not dataclasses.MISSING:
        return _default(f.default) or "None"
    if f.default_factory is not dataclasses.MISSING:
        return "<factory>"
    return "<required>"


def _class(cls: type) -> dict:
    d: dict[str, Any] = {"kind": "class", "bases": [b.__name__ for b in cls.__bases__]}
    if issubclass(cls, enum.Enum):
        d["members"] = {m.name: _default(m.value) for m in cls}
        return d
    if dataclasses.is_dataclass(cls):
        d["fields"] = {f.name: _field_default(f) for f in dataclasses.fields(cls)}
        # Order matters: dataclasses can be built positionally.
        d["field_order"] = [f.name for f in dataclasses.fields(cls) if f.init]
    model_fields = getattr(cls, "model_fields", None)
    if isinstance(model_fields, dict):
        d["fields"] = {
            k: "<required>" if v.is_required() else (_default(v.default) or "None")
            for k, v in model_fields.items()
        }
        d["field_order"] = list(model_fields)
    if "__init__" in vars(cls) and not dataclasses.is_dataclass(cls):
        d["init"] = _params(cls.__init__)
    methods = {}
    for name, attr in sorted(vars(cls).items()):
        if name.startswith("_"):
            continue
        if isinstance(attr, property):
            methods[name] = "property"
        elif isinstance(attr, (staticmethod, classmethod)):
            methods[name] = {"kind": type(attr).__name__, "params": _params(attr.__func__)}
        elif inspect.isfunction(attr):
            methods[name] = {"kind": "method", "params": _params(attr)}
    d["methods"] = methods
    return d


def _cli() -> dict:
    from src.aucam_client import cli  # noqa: PLC0415

    parser = cli._parser()
    out: dict[str, list[str]] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                out[name] = sorted(
                    opt
                    for a in sub._actions
                    for opt in a.option_strings
                    if opt not in ("-h", "--help")
                )
    return out


def snapshot() -> dict:
    import src.aucam as aucam  # noqa: PLC0415
    import src.aucam_client as client  # noqa: PLC0415

    api: dict[str, Any] = {}
    for prefix, mod in (("aucam", aucam), ("aucam_client", client)):
        names = getattr(mod, "__all__", None) or [n for n in vars(mod) if not n.startswith("_")]
        for name in sorted(names):
            obj = getattr(mod, name)
            if inspect.ismodule(obj) or getattr(obj, "__module__", "").startswith("__future__"):
                continue
            if inspect.isclass(obj):
                api[f"{prefix}.{name}"] = _class(obj)
            elif callable(obj):
                api[f"{prefix}.{name}"] = {"kind": "function", "params": _params(obj)}
            else:
                api[f"{prefix}.{name}"] = {"kind": "value", "type": type(obj).__name__}
    api["aucam-report"] = {"kind": "cli", "subcommands": _cli()}
    return api


def differences(old: dict, new: dict, path: str = "") -> list[str]:
    """Human-readable differences between two snapshots."""
    out = []
    for key in sorted(set(old) | set(new), key=str):
        where = f"{path}.{key}" if path else str(key)
        if key not in new:
            out.append(f"REMOVED  {where}")
        elif key not in old:
            out.append(f"ADDED    {where}")
        elif isinstance(old[key], dict) and isinstance(new[key], dict):
            out += differences(old[key], new[key], where)
        elif (
            key == "field_order" and old[key] != new[key] and new[key][: len(old[key])] == old[key]
        ):
            out.append(f"ADDED    {where}: appended {new[key][len(old[key]) :]} (compatible)")
        elif old[key] != new[key]:
            out.append(f"CHANGED  {where}: {old[key]!r} -> {new[key]!r}")
    return out


if __name__ == "__main__":
    if "--update" not in sys.argv:
        sys.exit("usage: python -m tests.api_snapshot --update")
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {SNAPSHOT}")
