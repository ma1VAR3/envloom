# Contributing to envloom

Thanks for your interest! envloom is pre-alpha, and the specification in [`docs/`](docs/README.md) drives the
work. Please read it before proposing large changes.

## Development setup

Requirements: Python ≥ 3.11, [uv](https://docs.astral.sh/uv/), Git. Docker is needed only for tests marked
`docker`.

```bash
git clone https://github.com/ma1VAR3/envloom.git
cd envloom
uv sync                         # creates .venv with runtime + dev dependencies
uv run pre-commit install       # format/lint/type hooks on commit
```

## Everyday commands

```bash
uv run ruff format .            # format
uv run ruff check . --fix       # lint
uv run mypy                     # type-check (strict)
uv run pytest                   # fast tests (default markers exclude docker/network/llm/slow)
uv run pytest -m docker         # tests that need Docker
uv build                        # build sdist + wheel
```

## Workflow

1. Open or pick an issue. Larger changes start with a short design note in the issue that references spec
   sections.
2. Branch from `main`: `<type>/<short-description>` (e.g. `feat/onboarding-flaky-detection`).
3. Make small, focused commits using [Conventional Commits](https://www.conventionalcommits.org/).
4. Open a pull request using the template. CI must be green. Squash-merge.
5. User-visible changes get a line in `CHANGELOG.md` under **Unreleased**.

Full conventions (style, naming, tests, docs, commit and branch hygiene) are in [AGENTS.md](AGENTS.md). They
apply to human contributors too.

## Changing the design

The decision log in [`docs/00-vision-and-decisions.md`](docs/00-vision-and-decisions.md) is authoritative. To
change a decision, update its entry (decision, reasoning, consequences) in the same PR as the code, and update any
spec sections that cite it.

## Releasing (maintainers)

Versions come from Git tags (hatch-vcs). Releases are published to PyPI by GitHub Actions with
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/); no API tokens are stored anywhere.

One-time setup:
1. On PyPI, add a **pending trusted publisher** for project `envloom`: owner `ma1VAR3`, repository `envloom`,
   workflow `release.yml`, environment `pypi`. Optionally do the same on TestPyPI with environment `testpypi`.
2. In the GitHub repository settings, create environments `pypi` and `testpypi`. Requiring a reviewer on
   `pypi` is recommended.

Each release:
1. Move **Unreleased** entries in `CHANGELOG.md` under a new version heading. Merge to `main`.
2. Tag and push: `git tag -a v0.1.0 -m "v0.1.0" && git push origin v0.1.0`.
3. The `Release` workflow builds, checks, publishes to PyPI and creates a GitHub release.
4. To rehearse, run the `Release` workflow manually (`workflow_dispatch`), which publishes to TestPyPI.

## Code of conduct

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Security issues: see [SECURITY.md](SECURITY.md).
