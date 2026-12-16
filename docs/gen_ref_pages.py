"""Generate the API reference pages and their navigation from the docstrings."""

from pathlib import Path

import mkdocs_gen_files

nav = mkdocs_gen_files.Nav()
src = Path(__file__).parent.parent / "src"

for path in sorted([*(src / "aucam").glob("*.py"), src / "aucam_client" / "__init__.py"]):
    if path.parent.name == "aucam" and path.name.startswith("_"):
        continue  # private modules, and __init__, which only re-exports names

    parts = path.relative_to(src).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    ident = ".".join(parts)
    doc_path = "/".join(parts) + ".md"
    nav[parts] = doc_path

    with mkdocs_gen_files.open(f"api/{doc_path}", "w") as page:
        page.write(f"# {ident}\n\n::: {ident}\n")
    mkdocs_gen_files.set_edit_path(f"api/{doc_path}", path)

with mkdocs_gen_files.open("api/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
