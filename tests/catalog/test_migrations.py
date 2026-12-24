"""The shipped catalog migrations form one linear chain with unique, file-named revision IDs.

Parallel branches each adding a migration would otherwise collide on a revision ID or create two
heads, which only shows up when a catalog is migrated.
"""

import re
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory

import envloom.catalog

MIGRATIONS = Path(envloom.catalog.__file__).resolve().parent / "migrations"


def _scripts() -> ScriptDirectory:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS))
    return ScriptDirectory.from_config(cfg)


def test_migrations_are_one_linear_chain() -> None:
    scripts = _scripts()
    assert len(scripts.get_heads()) == 1
    chain = list(scripts.walk_revisions("base", "heads"))
    assert all(isinstance(s.down_revision, str | None) for s in chain), "no merge revisions"
    ids = [s.revision for s in reversed(chain)]
    assert ids == [f"{i:04d}" for i in range(1, len(ids) + 1)]


def test_revision_ids_match_file_names() -> None:
    files = sorted((MIGRATIONS / "versions").glob("v[0-9]*.py"))
    revisions = {s.revision: Path(s.path).name for s in _scripts().walk_revisions()}
    assert len(files) == len(revisions)
    for path in files:
        match = re.match(r"v(\d{4})_", path.name)
        assert match is not None, path.name
        assert revisions[match.group(1)] == path.name
