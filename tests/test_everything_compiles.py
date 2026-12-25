"""Every shipped Python file compiles.

`ruff` and `ast.parse` both accept `await` in a non-async function: the rule is
enforced when CPython *compiles*, not when it parses.  So a bad edit can leave a
file that lints clean, parses clean, and raises SyntaxError the moment anything
imports it.

That happened: a helper inserted before `def main(` matched inside
`async def main(` instead, which made the helper a coroutine and stripped the
`async` from main.  Two campaigns stopped importing, the suite stayed green, and
nothing noticed until the campaigns were run by hand.

campaigns/ is not importable in CI (it needs engines and science packages), so
compiling is the strongest check available for it -- and it is enough for this
whole class of mistake.
"""

from __future__ import annotations

import py_compile
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKIP = ("asyncflow.session", "__pycache__", ".venv", "build")


def _python_files(*roots: str) -> list[Path]:
    out: list[Path] = []
    for r in roots:
        base = ROOT / r
        if base.exists():
            out += [p for p in base.rglob("*.py") if not any(s in str(p) for s in SKIP)]
    return sorted(out)


FILES = _python_files("src", "campaigns", "examples", "tests")


def test_there_are_files_to_check():
    """A glob that silently matches nothing would make this suite vacuous."""
    assert len(FILES) > 50, f"only found {len(FILES)} files to compile"


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_file_compiles(path: Path):
    with tempfile.NamedTemporaryFile(suffix=".pyc") as out:
        try:
            py_compile.compile(str(path), cfile=out.name, doraise=True)
        except py_compile.PyCompileError as exc:
            pytest.fail(f"{path.relative_to(ROOT)} does not compile:\n{exc}")
