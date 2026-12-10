"""Asset pool reports per (repo, family) (``docs/11`` §5, ``docs/05``).

The report is family-agnostic: it reads the :class:`Unit` envelope. A few optional evidence keys
that families document (``naturalized``, ``equivalence.passed``, ``grounding.verified``; see
``docs/05`` §1.3) are summarized when present and reported as ``None`` when no unit carries them.
"""

import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Literal

from pydantic import AwareDatetime, Field, JsonValue

from envloom.catalog.base import Catalog
from envloom.reports._markdown import Cell, count_table, fmt_float, fmt_pct, kv_table, table
from envloom.reports.base import Report
from envloom.schemas._base import Record
from envloom.schemas.unit import Unit

__all__ = [
    "AssetPoolReport",
    "CategoricalFeature",
    "NumericFeature",
    "asset_pool_report",
    "asset_pool_report_from_catalog",
    "asset_pool_reports",
]

#: Feature names describing identity rather than the unit; excluded from distributions.
_IDENTITY_FEATURES = frozenset({"repo_id"})


class NumericFeature(Record):
    """Summary of a numeric feature over validated units."""

    n: int = Field(ge=0)
    min: float
    median: float
    mean: float
    max: float


class CategoricalFeature(Record):
    """Value counts of a categorical (string or boolean) feature over validated units."""

    counts: dict[str, int]


class AssetPoolReport(Report):
    """Summary of the unit pool of one family on one repository."""

    report_type: Literal["assets"] = "assets"
    repo_id: str
    family: str
    family_versions: list[str]
    units_total: int = Field(ge=0)
    by_status: dict[str, int]
    validated: int = Field(ge=0)
    validated_rate: float | None
    """Validated / (validated + rejected); ``None`` before any unit was decided."""
    rejection_reasons: dict[str, int]
    by_kind: dict[str, int]
    by_source: dict[str, int]
    by_observability: dict[str, int]
    by_operator: dict[str, int]
    """Validated units by ``features.op`` (or ``evidence.op``); ``(none)`` if neither is set."""
    distinct_exclusivity_keys: int = Field(ge=0)
    """Upper bound on units per variant: at most one unit per exclusivity key."""
    naturalization_rate: float | None
    equivalence_failures: int | None
    grounded_rate: float | None
    review_states: dict[str, int]
    llm_calls: int = Field(ge=0)
    numeric_features: dict[str, NumericFeature]
    categorical_features: dict[str, CategoricalFeature]

    def to_markdown(self) -> str:
        """Render the report as Markdown."""
        out = [f"# Asset pool: `{self.family}` on `{self.repo_id}`\n\n"]
        out.append(
            kv_table(
                [
                    ("Family versions", ", ".join(self.family_versions) or None),
                    ("Units (all statuses)", self.units_total),
                    ("Validated", self.validated),
                    ("Validated / decided", fmt_pct(self.validated_rate)),
                    ("Distinct exclusivity keys", self.distinct_exclusivity_keys),
                    ("Naturalization rate", fmt_pct(self.naturalization_rate)),
                    ("Equivalence failures", self.equivalence_failures),
                    ("Grounded (validated)", fmt_pct(self.grounded_rate)),
                    ("LLM calls recorded", self.llm_calls),
                ]
            )
        )
        sections: list[tuple[str, str, dict[str, int]]] = [
            ("Units by status", "Status", self.by_status),
            ("Rejections by reason", "Reason", self.rejection_reasons),
            ("Validated units by kind", "Kind", self.by_kind),
            ("Validated units by source", "Source", self.by_source),
            ("Validated units by observability", "Observability", self.by_observability),
            ("Validated units by operator", "Operator", self.by_operator),
            ("Review states", "State", self.review_states),
        ]
        for heading, col, counts in sections:
            out.append(f"\n## {heading}\n\n")
            out.append(count_table(col, counts))
        out.append("\n## Numeric features (validated units)\n\n")
        rows: list[list[Cell]] = [
            [name, f.n, fmt_float(f.min), fmt_float(f.median), fmt_float(f.mean), fmt_float(f.max)]
            for name, f in sorted(self.numeric_features.items())
        ]
        out.append(table(["Feature", "n", "Min", "Median", "Mean", "Max"], rows))
        out.append("\n## Categorical features (validated units)\n\n")
        cat_rows: list[list[Cell]] = [
            [
                name,
                ", ".join(
                    f"{k}: {v}" for k, v in sorted(f.counts.items(), key=lambda kv: (-kv[1], kv[0]))
                ),
            ]
            for name, f in sorted(self.categorical_features.items())
        ]
        out.append(table(["Feature", "Counts"], cat_rows))
        out.append(self._footer())
        return "".join(out)


def _sorted_counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _get(obj: JsonValue, *path: str) -> JsonValue:
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def _operator(unit: Unit) -> str:
    op = unit.features.get("op")
    if op is None:
        ev = unit.evidence.get("op")
        op = ev if isinstance(ev, str) else None
    return str(op) if op is not None else "(none)"


def _rate(flags: Sequence[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def asset_pool_report(
    units: Sequence[Unit],
    *,
    repo_id: str,
    family: str,
    generated_at: AwareDatetime | None = None,
) -> AssetPoolReport:
    """Build the asset pool report of ``family`` on ``repo_id``.

    Units of other repos or families in ``units`` are ignored, so callers may pass a superset.
    """
    pool = sorted(
        (u for u in units if u.repo_id == repo_id and u.family == family), key=lambda u: u.unit_id
    )
    validated = [u for u in pool if u.status == "validated"]
    rejected = [u for u in pool if u.status == "rejected"]
    decided = len(validated) + len(rejected)

    keys: set[str] = set()
    for u in validated:
        keys.update(u.exclusivity_keys or [u.unit_id])

    naturalized = [
        bool(n) for u in validated if isinstance(n := u.evidence.get("naturalized"), bool)
    ]
    equivalence = [
        p for u in pool if isinstance(p := _get(u.evidence.get("equivalence"), "passed"), bool)
    ]
    grounded = [
        _get(u.evidence.get("grounding"), "verified") is True
        for u in validated
        if "grounding" in u.evidence
    ]

    numeric: dict[str, list[float]] = {}
    categorical: dict[str, list[str]] = {}
    for u in validated:
        for name, value in u.features.items():
            if name in _IDENTITY_FEATURES:
                continue
            if isinstance(value, (bool, str)):
                categorical.setdefault(name, []).append(
                    str(value).lower() if isinstance(value, bool) else value
                )
            else:
                numeric.setdefault(name, []).append(float(value))

    return AssetPoolReport(
        generated_at=generated_at,
        repo_id=repo_id,
        family=family,
        family_versions=sorted({u.family_version for u in pool}),
        units_total=len(pool),
        by_status=_sorted_counts(u.status for u in pool),
        validated=len(validated),
        validated_rate=len(validated) / decided if decided else None,
        rejection_reasons=_sorted_counts(r for u in rejected for r in u.rejection_reasons),
        by_kind=_sorted_counts(u.kind for u in validated),
        by_source=_sorted_counts(u.source for u in validated),
        by_observability=_sorted_counts(u.observability for u in validated),
        by_operator=_sorted_counts(_operator(u) for u in validated),
        distinct_exclusivity_keys=len(keys),
        naturalization_rate=_rate(naturalized),
        equivalence_failures=sum(not p for p in equivalence) if equivalence else None,
        grounded_rate=_rate(grounded),
        review_states=_sorted_counts(u.review.state for u in pool),
        llm_calls=sum(len(u.provenance.llm_calls) for u in pool),
        numeric_features={
            name: NumericFeature(
                n=len(vals),
                min=min(vals),
                median=statistics.median(vals),
                mean=statistics.fmean(vals),
                max=max(vals),
            )
            for name, vals in sorted(numeric.items())
        },
        categorical_features={
            name: CategoricalFeature(counts=_sorted_counts(vals))
            for name, vals in sorted(categorical.items())
        },
    )


def asset_pool_report_from_catalog(
    catalog: Catalog, repo_id: str, family: str, *, generated_at: AwareDatetime | None = None
) -> AssetPoolReport:
    """Build the asset pool report from the units recorded in a catalog."""
    units = catalog.list_units(repo_id=repo_id, family=family)
    return asset_pool_report(units, repo_id=repo_id, family=family, generated_at=generated_at)


def asset_pool_reports(
    units: Sequence[Unit], *, generated_at: AwareDatetime | None = None
) -> list[AssetPoolReport]:
    """One report per (repo, family) pool present in ``units``, sorted by repo then family."""
    pools = sorted({(u.repo_id, u.family) for u in units})
    return [
        asset_pool_report(units, repo_id=r, family=f, generated_at=generated_at) for r, f in pools
    ]
