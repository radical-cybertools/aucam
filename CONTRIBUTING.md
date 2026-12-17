# Contributing

## The public API, and the changelog

`tests/test_api_snapshot.py` fails on any change to what AuCaM promises its
users: `aucam.__all__`, `aucam_client`, the `aucam-report` options,
and the fields of the public dataclasses. That is its job — it is not a test
to work around.

When a change is intended:

1. Run `python -m tests.api_snapshot --update`.
2. **Add the change to `CHANGELOG.md` in the same commit.**
3. Say in the commit message what changed for users.

The snapshot distinguishes `ADDED ... (compatible)` from `CHANGED` and
`REMOVED`. A new field must go **last** in a dataclass, with a default, or
the snapshot reports `CHANGED field_order` and every caller passing
positional arguments breaks.

**If `tests/data/api_snapshot.json` changes, `CHANGELOG.md` changes.** No
exceptions: a silent change to the public API is the one thing the guard
exists to prevent.

## What earns a changelog entry

Anything a user of AuCaM would need to know: public names, behaviour they
would notice, config fields, defaults, exit reasons, new warnings they will
see in a campaign's log or summary.

Not: internal refactors, tests, CI, docs. Splitting a 3,000-line module is a
line under `### Internal` at most.

Write the entry under `## [Unreleased]`, in the subsection it belongs to, and
describe the **final behaviour** — not the path taken to it. If a later
commit changes something already listed under `Unreleased`, rewrite that
bullet rather than appending to it: a user upgrading never saw the
intermediate state.

## Cutting a release

Versions follow [Semantic Versioning](https://semver.org/): new features raise
the minor version, fixes alone raise the patch version. Before 1.0.0, a minor
version may also contain breaking changes; the changelog lists them.

`devel` is the development branch and `main` holds the releases. A release is
prepared on a branch `release/<version>`, created from `devel`.

1. Set the version in `pyproject.toml`. In `CHANGELOG.md`, rename
   `## [Unreleased]` to `## [<version>] <date>` and add a fresh, empty
   `## [Unreleased]` above it.
2. Collapse entries that describe something introduced *and then changed*
   within that release into their final form.
3. Merge the `Changed — ...` subsections into `Added` / `Changed` / `Fixed` /
   `Removed`.
4. Run the checks that CI cannot (below) before tagging.
5. Open a pull request from the release branch into `main` and merge it. This
   also publishes the documentation site.
6. Tag the merge commit and publish the tag as a GitHub release, with that changelog
   section as the release notes:

   ```bash
   git tag -a v<version> -m "AuCaM v<version>"
   git push origin v<version>
   ```

7. Build from a clean checkout of the tag and upload to PyPI:

   ```bash
   python -m build && twine check dist/* && twine upload dist/*
   ```

8. Merge the release back into `devel` through a temporary branch. Never use
   `main` itself as the source of a pull request: GitHub deletes the source
   branch after the merge.

PyPI accepts no dependency given as a URL, even inside an extra (the upload
fails with `Can't have direct dependency`, and `twine check` does not catch
it). That is why radical.adr, which is not on PyPI, has no extra.

A changelog records what changed between releases. `git log` has the
development history; the changelog does not need to repeat it.

## Checks

```bash
pip install ".[dev,docs]"
pre-commit install           # once per clone: run the checks on each commit
pre-commit run --all-files   # ruff, typos, secrets, workflow files
mkdocs build --strict        # the documentation site
pytest -m "not integration and not gpu and not slow" -q
pytest -m "slow and not integration and not gpu" -q
```

CI runs all of the above.

### Before a release: the checks CI does not run

The Redis campaign tests need a `redis-server` binary, because RHAPSODY
starts its own server; `fakeredis` cannot stand in. Installing a server in
CI was judged out of scope for this project, so run them by hand:

```bash
# with redis-server on PATH
AUCAM_REDIS_TESTS=1 pytest -m slow -q        # expect 12 passed
```

They cover the Redis report path — JSON-only decoding, the shared
connection, and a workflow finishing while its report is read — which
nothing else exercises: the Delta campaigns (DDSim, IMPRESS) run over
Dragon, not Redis.

## Campaigns

A campaign under `campaigns/` is self-contained: its code, its config, and
its figures. The figures a campaign's README shows live in that campaign's
own `figures/` directory and are committed there, not under `docs/figures/`,
so a reader has everything in one place and a plot script's default output
path is the same place the README reads from.

Commit the figures the README actually shows. A sweep usually draws more
than that, and the rest stay untracked where `git status` can see them —
which is the point: a figure is committed because a page refers to it, not
because a run happened to produce it.

## Notes

- `docs/known-gaps.md` is committed: what is not implemented yet, and
  problems to raise with the AsyncFlow / RHAPSODY teams.
- Problems in AuCaM's own code that are not public yet are tracked in a file
  the maintainers keep in their working copy only (`docs/internal-issues.md`,
  excluded in `.git/info/exclude` rather than `.gitignore`). It is not part
  of the repository, so nothing a contributor needs lives there: anything
  that affects the code you can see is in `known-gaps.md`, the changelog, or
  an issue.
