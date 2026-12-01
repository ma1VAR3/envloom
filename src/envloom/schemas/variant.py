"""Variant spec: a point in the task space (``docs/02`` §4.3)."""

from collections.abc import Iterable, Mapping
from typing import Self

from pydantic import Field, model_validator

from envloom.ids import make_variant_id
from envloom.schemas._base import Knobs, KnobValue, Record, VersionedRecord

__all__ = ["VariantOrigin", "VariantSpec"]


class VariantOrigin(Record):
    """Why a variant spec was created. Not part of the variant's identity."""

    reason: str
    session_id: str | None = None
    proposal_seq: int | None = None
    export: str | None = None


class VariantSpec(VersionedRecord):
    """``(repo, family, unit set, knob values)``: cheap to create; materialized lazily into a task.

    The ``variant_id`` is a content hash of everything except ``origin`` and is verified on
    validation. Create specs with :meth:`create` rather than computing the ID by hand.
    """

    variant_id: str = Field(pattern=r"^vs-[0-9a-f]{16}$")
    repo_id: str
    repo_asset_version: str
    family: str
    family_version: str
    unit_ids: tuple[str, ...]
    knobs: Knobs = Field(default_factory=dict)
    origin: VariantOrigin | None = None

    @model_validator(mode="after")
    def _check_identity(self) -> Self:
        if list(self.unit_ids) != sorted(set(self.unit_ids)):
            raise ValueError("unit_ids must be sorted and unique; use VariantSpec.create()")
        expected = make_variant_id(
            self.repo_asset_version, self.family, self.family_version, self.unit_ids, self.knobs
        )
        if self.variant_id != expected:
            raise ValueError(f"variant_id {self.variant_id} does not match content ({expected})")
        return self

    @classmethod
    def create(
        cls,
        *,
        repo_id: str,
        repo_asset_version: str,
        family: str,
        family_version: str,
        unit_ids: Iterable[str],
        knobs: Mapping[str, KnobValue] | None = None,
        origin: VariantOrigin | None = None,
    ) -> Self:
        """Build a spec with a correctly derived, order-independent ``variant_id``."""
        units = tuple(sorted(set(unit_ids)))
        knob_dict = dict(knobs or {})
        return cls(
            variant_id=make_variant_id(
                repo_asset_version, family, family_version, units, knob_dict
            ),
            repo_id=repo_id,
            repo_asset_version=repo_asset_version,
            family=family,
            family_version=family_version,
            unit_ids=units,
            knobs=knob_dict,
            origin=origin,
        )
