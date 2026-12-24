"""Machine-readable descriptions of goals, families, knobs and config keys (``docs/17`` §6 E-15).

Services that generate forms (or validate user input before calling envloom) need, for every
setting, a title, help text, type, range and default. Everything here is **derived** from the
pydantic models that validate those settings, so it cannot drift from what envloom accepts:

* title: ``Field(title=...)`` or the field name;
* help: ``Field(description=...)``, else the attribute docstring under the field, else the comment
  block directly above it, else (for nested sections) the model's docstring;
* type, choices (``Literal`` values), bounds (``ge``/``gt``/``le``/``lt``), nullability and the
  field's JSON Schema from pydantic;
* default: the field default (or default factory) as JSON.

Families contribute their ``config_model()`` (``families.<name>.*``) and ``knob_schema()``
(with knob directions, ordinal levels and the allowed values from the family config). Goals come
from :data:`envloom.config.models.GOAL_HELP` next to the ``Goal`` type.
"""

import ast
import inspect
import textwrap
import types
from collections.abc import Mapping
from typing import Any, Literal, Union, get_args, get_origin

import annotated_types
from pydantic import BaseModel, Field, JsonValue
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined, to_jsonable_python

from envloom.config.models import GOAL_HELP, EnvloomConfig
from envloom.families.registry import get_family, list_families
from envloom.schemas._base import Record, VersionedRecord

__all__ = [
    "Description",
    "FamilyDescription",
    "FieldDescription",
    "GoalDescription",
    "attribute_docs",
    "describe",
    "describe_family",
    "describe_model",
]

#: Config sections described elsewhere (families) or not meant for forms.
_SKIP_CONFIG = frozenset({"families", "schema_version"})


class FieldDescription(Record):
    """One setting (or a section of settings)."""

    key: str
    """Dotted path, e.g. ``teacher.group_size`` or ``families.bugfix.assets.max_functions``."""
    kind: Literal["field", "section"]
    title: str
    help: str | None = None
    type: str
    """``integer``, ``number``, ``boolean``, ``string``, ``array``, ``object`` or ``section``."""
    nullable: bool = False
    choices: list[JsonValue] | None = None
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: float | None = None
    exclusive_maximum: float | None = None
    default: JsonValue = None
    has_default: bool = True
    value: JsonValue = None
    """Effective value in a workspace (only when describing a workspace's config)."""
    allowed: list[JsonValue] | None = None
    """Knobs only: the values the family config currently allows the teacher to choose."""
    json_schema: dict[str, JsonValue] = Field(default_factory=dict)


class GoalDescription(Record):
    """A user goal (``docs/17`` §4)."""

    name: str
    title: str
    help: str
    default: bool = False


class FamilyDescription(Record):
    """A task family: its knobs and settings."""

    name: str
    version: str
    title: str
    help: str | None = None
    reward_modes: list[str]
    knobs: list[FieldDescription]
    knob_directions: dict[str, str] = Field(default_factory=dict)
    config: list[FieldDescription]


class Description(VersionedRecord):
    """Everything :func:`describe` returns."""

    goals: list[GoalDescription]
    families: list[FamilyDescription]
    config: list[FieldDescription]


# --- documentation extraction -----------------------------------------------------------------


def _comment_above(lines: list[str], lineno: int) -> str | None:
    """The ``#`` comment block directly above line ``lineno`` (1-based), if any."""
    out: list[str] = []
    i = lineno - 2
    while i >= 0 and lines[i].strip().startswith("#"):
        out.append(lines[i].strip().lstrip("#").strip())
        i -= 1
    return " ".join(reversed(out)) or None


def attribute_docs(model: type[BaseModel]) -> dict[str, str]:
    """Help text per field from the model source: attribute docstrings, else comments above.

    Inherited fields use their defining class. Models whose source is unavailable give ``{}``.
    """
    out: dict[str, str] = {}
    for klass in reversed(model.__mro__):
        if not (isinstance(klass, type) and issubclass(klass, BaseModel)) or klass is BaseModel:
            continue
        try:
            source = textwrap.dedent(inspect.getsource(klass))
        except (OSError, TypeError):
            continue
        tree = ast.parse(source)
        if not tree.body or not isinstance(tree.body[0], ast.ClassDef):
            continue
        lines = source.splitlines()
        body = tree.body[0].body
        for i, node in enumerate(body):
            if not (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)):
                continue
            nxt = body[i + 1] if i + 1 < len(body) else None
            if (
                isinstance(nxt, ast.Expr)
                and isinstance(nxt.value, ast.Constant)
                and isinstance(nxt.value.value, str)
            ):
                out[node.target.id] = " ".join(nxt.value.value.split())
            elif (comment := _comment_above(lines, node.lineno)) is not None:
                out[node.target.id] = comment
    return out


def _first_paragraph(doc: str | None) -> str | None:
    if not doc:
        return None
    return inspect.cleandoc(doc).split("\n\n", 1)[0].replace("\n", " ")


# --- type analysis ----------------------------------------------------------------------------


def _strip_optional(annotation: Any) -> tuple[Any, bool]:
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        args = [a for a in get_args(annotation) if a is not type(None)]
        nullable = len(args) < len(get_args(annotation))
        if len(args) == 1:
            return args[0], nullable
        return annotation, nullable
    return annotation, False


def _nested_model(annotation: Any) -> type[BaseModel] | None:
    inner, _ = _strip_optional(annotation)
    if isinstance(inner, type) and issubclass(inner, BaseModel):
        return inner
    return None


def _type_name(annotation: Any) -> str:
    inner, _ = _strip_optional(annotation)
    origin = get_origin(inner)
    if origin is Literal:
        values = get_args(inner)
        kinds = {type(v) for v in values}
        if kinds <= {str}:
            return "string"
        if kinds <= {bool}:
            return "boolean"
        return "integer" if kinds <= {int} else "string"
    if origin in (list, tuple, set, frozenset):
        return "array"
    if origin in (dict, Mapping) or inner in (dict, Mapping):
        return "object"
    if inner is bool:
        return "boolean"
    if inner is int:
        return "integer"
    if inner is float:
        return "number"
    if inner is str:
        return "string"
    if origin is Union or origin is types.UnionType:
        return "/".join(sorted({_type_name(a) for a in get_args(inner)}))
    return "object"


def _choices(annotation: Any) -> list[JsonValue] | None:
    inner, _ = _strip_optional(annotation)
    if get_origin(inner) is Literal:
        return [v for v in get_args(inner) if isinstance(v, str | int | float | bool)]
    return None


def _bounds(info: FieldInfo) -> dict[str, float]:
    out: dict[str, float] = {}
    for meta in info.metadata:
        for attr, key in (
            ("ge", "minimum"),
            ("le", "maximum"),
            ("gt", "exclusive_minimum"),
            ("lt", "exclusive_maximum"),
        ):
            value = getattr(meta, attr, None)
            if isinstance(meta, annotated_types.BaseMetadata) and isinstance(value, int | float):
                out[key] = float(value)
    return out


def _default(info: FieldInfo) -> tuple[JsonValue, bool]:
    if info.default is not PydanticUndefined:
        return to_jsonable_python(info.default), True
    if info.default_factory is not None:
        try:
            value = info.default_factory()  # type: ignore[call-arg]  # zero-arg factories only
        except TypeError:
            return None, False
        return to_jsonable_python(value), True
    return None, False


def describe_model(
    model: type[BaseModel],
    *,
    prefix: str = "",
    values: Mapping[str, Any] | None = None,
    skip: frozenset[str] = frozenset(),
) -> list[FieldDescription]:
    """Describe every field of ``model`` (nested models become sections, recursively).

    Args:
        model: The pydantic model.
        prefix: Dotted prefix of the keys (e.g. ``"families.bugfix."``).
        values: Effective values (a ``model_dump(mode="json")`` of an instance) to include.
        skip: Top-level field names to leave out.
    """
    docs = attribute_docs(model)
    schema = model.model_json_schema()
    props = schema.get("properties", {})
    out: list[FieldDescription] = []
    for name, info in model.model_fields.items():
        if name in skip:
            continue
        key = f"{prefix}{name}"
        title = info.title or name.replace("_", " ").capitalize()
        value = values.get(name) if values is not None else None
        nested = _nested_model(info.annotation)
        if nested is not None:
            out.append(
                FieldDescription(
                    key=key,
                    kind="section",
                    title=title,
                    help=info.description or docs.get(name) or _first_paragraph(nested.__doc__),
                    type="section",
                    nullable=_strip_optional(info.annotation)[1],
                    has_default=True,
                )
            )
            out.extend(
                describe_model(
                    nested,
                    prefix=f"{key}.",
                    values=value if isinstance(value, Mapping) else None,
                )
            )
            continue
        default, has_default = _default(info)
        prop = props.get(name, {})
        out.append(
            FieldDescription(
                key=key,
                kind="field",
                title=title,
                help=info.description or docs.get(name),
                type=_type_name(info.annotation),
                nullable=_strip_optional(info.annotation)[1],
                choices=_choices(info.annotation),
                default=default,
                has_default=has_default,
                value=to_jsonable_python(value) if values is not None else None,
                json_schema=to_jsonable_python(prop),
                **_bounds(info),
            )
        )
    return out


# --- goals, families, config --------------------------------------------------------------------


def _goals(config: EnvloomConfig) -> list[GoalDescription]:
    return [
        GoalDescription(
            name=name,
            title=name.replace("_", " ").capitalize(),
            help=text,
            default=name == config.goal,
        )
        for name, text in GOAL_HELP.items()
    ]


def describe_family(name: str, config: Mapping[str, Any] | None = None) -> FamilyDescription:
    """Describe one installed family: knobs (with directions and allowed values) and settings.

    Args:
        name: Family name.
        config: Raw ``families.<name>`` settings; effective values are included when given.
    """
    plugin = get_family(name)
    cfg_model = plugin.config_model()
    effective = cfg_model.model_validate(dict(config or {})).model_dump(mode="json")
    knobs = describe_model(plugin.knob_schema(), prefix="")
    allowed = effective.get("knobs")
    if isinstance(allowed, Mapping):
        knobs = [
            k.model_copy(update={"allowed": list(allowed[k.key])})
            if isinstance(allowed.get(k.key), list)
            else k
            for k in knobs
        ]
    return FamilyDescription(
        name=name,
        version=str(plugin.version),
        title=name.capitalize(),
        help=_first_paragraph(type(plugin).__doc__),
        reward_modes=[str(m) for m in plugin.reward_modes()],
        knobs=knobs,
        knob_directions={k: str(v) for k, v in sorted(plugin.knob_directions().items())},
        config=describe_model(
            cfg_model,
            prefix=f"families.{name}.",
            values=effective if config is not None else None,
        ),
    )


def describe(
    config: EnvloomConfig | None = None, *, families: list[str] | None = None
) -> Description:
    """Describe goals, installed families (knobs and settings) and every config key.

    Args:
        config: A workspace's effective config: its values are included and its goal marked
            as the default. Without it, the built-in defaults are described.
        families: Only these families (default: every installed one).
    """
    effective = config or EnvloomConfig()
    names = families if families is not None else list_families()
    fams = []
    for name in sorted(names):
        raw = effective.families.get(name) if config is not None else None
        fams.append(describe_family(name, raw))
    return Description(
        goals=_goals(effective),
        families=fams,
        config=describe_model(
            EnvloomConfig,
            values=effective.model_dump(mode="json") if config is not None else None,
            skip=_SKIP_CONFIG,
        ),
    )
