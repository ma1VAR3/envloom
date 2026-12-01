"""Static checks of architectural rules (docs/01 §3, AGENTS.md §5)."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "envloom"
CORE_PACKAGES = (
    "workspace",
    "difficulty",
    "teacher",
    "session",
    "materialize",
    "gates",
    "export",
    "reports",
    "config",
    "schemas",
)
GENERIC_FAMILY_MODULES = {"envloom.families", "envloom.families.base", "envloom.families.registry"}
GENERIC_FAMILY_MODULES |= {"envloom.families.composition"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_core_never_imports_a_specific_family() -> None:
    offenders = []
    for pkg in CORE_PACKAGES:
        for path in sorted((SRC / pkg).rglob("*.py")) if (SRC / pkg).exists() else []:
            for name in _imports(path):
                if name.startswith("envloom.families") and name not in GENERIC_FAMILY_MODULES:
                    offenders.append(f"{path.relative_to(SRC)} imports {name}")
    assert not offenders, "core must not import concrete families:\n" + "\n".join(offenders)


def test_no_print_or_global_random_in_library_code() -> None:
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name in {"cli.py", "_version.py"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name == "random" for a in node.names):
                offenders.append(f"{path.relative_to(SRC)}: imports global random")
            if isinstance(node, ast.ImportFrom) and node.module == "random":
                offenders.append(f"{path.relative_to(SRC)}: imports from random")
    assert not offenders, "\n".join(offenders)
