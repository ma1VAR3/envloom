"""Persisted and API data models (``docs/02-concepts-and-data-model.md``).

All models are immutable pydantic records that reject unknown fields. JSON Schemas for them are
generated into the repository's top-level ``schemas/`` directory by :func:`export_json_schemas`
(``envloom schemas export``); a test keeps the committed files in sync.
"""

import json
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from envloom.schemas.assets import CoverageMap, DocPassage, FunctionIndex, FunctionRecord
from envloom.schemas.events import EVENT_ADAPTER, Event
from envloom.schemas.export import ExportSpec
from envloom.schemas.packet import DifficultyEstimate, Lockfile, ManifestEntry, PacketInfo
from envloom.schemas.profile import TargetProfile
from envloom.schemas.repo import RepoProfile
from envloom.schemas.rollout import RolloutResult, RolloutUnit
from envloom.schemas.session import SessionRecord, SessionStatus
from envloom.schemas.task import GateResult, Task
from envloom.schemas.trajectory import Trajectory, is_trajectory_key, trajectory_key
from envloom.schemas.unit import Unit
from envloom.schemas.variant import VariantOrigin, VariantSpec
from envloom.schemas.verifier import VerifierOutput

__all__ = [
    "EVENT_ADAPTER",
    "CoverageMap",
    "DifficultyEstimate",
    "DocPassage",
    "Event",
    "ExportSpec",
    "FunctionIndex",
    "FunctionRecord",
    "GateResult",
    "Lockfile",
    "ManifestEntry",
    "PacketInfo",
    "RepoProfile",
    "RolloutResult",
    "RolloutUnit",
    "SessionRecord",
    "SessionStatus",
    "TargetProfile",
    "Task",
    "Trajectory",
    "Unit",
    "VariantOrigin",
    "VariantSpec",
    "VerifierOutput",
    "export_json_schemas",
    "is_trajectory_key",
    "json_schemas",
    "trajectory_key",
]

_MODELS: dict[str, type[BaseModel]] = {
    "repo_profile": RepoProfile,
    "unit": Unit,
    "variant_spec": VariantSpec,
    "task": Task,
    "target_profile": TargetProfile,
    "rollout_result": RolloutResult,
    "session_record": SessionRecord,
    "session_status": SessionStatus,
    "verifier_output": VerifierOutput,
    "manifest_entry": ManifestEntry,
    "lockfile": Lockfile,
    "packet_info": PacketInfo,
    "export_spec": ExportSpec,
    "function_index": FunctionIndex,
    "coverage_map": CoverageMap,
    "doc_passage": DocPassage,
    "trajectory": Trajectory,
}


def json_schemas() -> dict[str, dict[str, object]]:
    """Return the JSON Schema of every public persisted model, keyed by file stem."""
    out: dict[str, dict[str, object]] = {
        name: model.model_json_schema() for name, model in sorted(_MODELS.items())
    }
    adapter: TypeAdapter[Event] = EVENT_ADAPTER
    out["event"] = adapter.json_schema()
    return dict(sorted(out.items()))


def export_json_schemas(out_dir: Path) -> list[Path]:
    """Write ``<name>.schema.json`` for every model into ``out_dir``; returns the written paths.

    Output is deterministic (sorted keys, trailing newline) so it can be committed and diffed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, schema in json_schemas().items():
        path = out_dir / f"{name}.schema.json"
        path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written.append(path)
    return written
