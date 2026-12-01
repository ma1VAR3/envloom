"""The committed JSON Schemas in ``schemas/`` must match the models."""

import json
from pathlib import Path

from envloom.schemas import export_json_schemas, json_schemas

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMITTED = REPO_ROOT / "schemas"


def test_committed_schemas_are_up_to_date(tmp_path: Path) -> None:
    written = export_json_schemas(tmp_path)
    expected = {p.name: p.read_text() for p in written}
    actual = {p.name: p.read_text() for p in sorted(COMMITTED.glob("*.schema.json"))}
    assert actual == expected, "schemas/ is stale: run `uv run envloom schemas export schemas`"


def test_every_schema_is_valid_json_object() -> None:
    for name, schema in json_schemas().items():
        assert isinstance(json.loads(json.dumps(schema)), dict), name
