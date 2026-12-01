"""Static discovery of a Python project's layout and metadata (no repository code is executed).

Used by the environment build (dependencies, Python version), renaming (import packages) and the
indices (which files are library code and which are tests).
"""

import configparser
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["ProjectLayout", "discover_layout", "is_test_path"]

#: Top-level directory names that never hold the library itself.
_NON_LIBRARY_DIRS = frozenset(
    {
        "tests",
        "test",
        "testing",
        "docs",
        "doc",
        "examples",
        "example",
        "benchmarks",
        "bench",
        "scripts",
        "tools",
        "build",
        "dist",
        "site",
        "ci",
        "requirements",
        "changelog.d",
        "changes",
    }
)
_NON_LIBRARY_MODULES = frozenset(
    {"setup", "conftest", "noxfile", "tasks", "fabfile", "manage", "run_tests", "runtests"}
)
_TEST_EXTRA_NAMES = ("test", "tests", "testing", "dev")
_REQ_PATTERNS = (
    "requirements-test*.txt",
    "requirements_test*.txt",
    "test-requirements*.txt",
    "test_requirements*.txt",
    "requirements-dev*.txt",
    "dev-requirements*.txt",
    "requirements/test*.txt",
    "requirements/tests*.txt",
    "requirements/dev*.txt",
    "requirements/testing*.txt",
    "tests/requirements*.txt",
)


@dataclass(slots=True)
class ProjectLayout:
    """What envloom needs to know about a project's structure."""

    dist_name: str
    """Distribution name from packaging metadata (falls back to the primary package)."""
    import_root: str
    """Directory holding the import packages, relative to the repo root (``"src"`` or ``"."``)."""
    packages: list[str]
    """Top-level import packages (directories with ``__init__.py``), sorted."""
    modules: list[str] = field(default_factory=list)
    """Top-level single-file modules (without ``.py``), sorted."""
    requires_python: str | None = None
    build_requires: list[str] = field(default_factory=list)
    test_extras: list[str] = field(default_factory=list)
    dependency_groups: list[str] = field(default_factory=list)
    requirement_files: list[str] = field(default_factory=list)
    tox_deps: list[str] = field(default_factory=list)
    has_pyproject: bool = False
    has_setup_py: bool = False

    @property
    def import_names(self) -> list[str]:
        """All top-level importable names of the library."""
        return sorted({*self.packages, *self.modules})

    @property
    def primary(self) -> str:
        """The main import name: the one matching the distribution name, else the first."""
        norm = _normalize(self.dist_name)
        for name in self.import_names:
            if _normalize(name) == norm:
                return name
        for name in self.import_names:
            if norm.endswith(_normalize(name)) or _normalize(name) in norm:
                return name
        return self.import_names[0] if self.import_names else self.dist_name

    def library_files(self, root: Path) -> list[Path]:
        """All ``.py`` files of the library (not tests), sorted by relative path."""
        base = root / self.import_root
        out: list[Path] = []
        for pkg in self.packages:
            out.extend(p for p in (base / pkg).rglob("*.py") if not _excluded(p, root))
        for mod in self.modules:
            out.append(base / f"{mod}.py")
        return sorted(set(out), key=lambda p: p.relative_to(root).as_posix())


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "", name).lower().removeprefix("python")


def _excluded(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    return any(p in {"__pycache__", ".tox", ".venv", "build", "dist"} for p in parts) or any(
        p in {"tests", "test", "testing"} for p in parts[:-1]
    )


def is_test_path(rel: str) -> bool:
    """Whether a repository-relative POSIX path is test code."""
    parts = rel.split("/")
    name = parts[-1]
    return (
        any(p in {"tests", "test", "testing"} for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError):
        return {}


def _find_packages(base: Path) -> tuple[list[str], list[str]]:
    packages, modules = [], []
    if not base.is_dir():
        return [], []
    for child in sorted(base.iterdir()):
        name = child.name
        if name.startswith((".", "_")) or name in _NON_LIBRARY_DIRS:
            continue
        if child.is_dir() and (child / "__init__.py").is_file() and name.isidentifier():
            packages.append(name)
        elif (
            child.is_file()
            and child.suffix == ".py"
            and child.stem.isidentifier()
            and child.stem not in _NON_LIBRARY_MODULES
            and not child.stem.startswith("test")
        ):
            modules.append(child.stem)
    return packages, modules


def discover_layout(root: Path) -> ProjectLayout:
    """Discover a project's layout from static files only."""
    pyproject = _load_toml(root / "pyproject.toml")
    project = pyproject.get("project", {}) if isinstance(pyproject.get("project"), dict) else {}
    setup_cfg = configparser.ConfigParser(interpolation=None)
    if (root / "setup.cfg").is_file():
        try:
            setup_cfg.read(root / "setup.cfg", encoding="utf-8")
        except configparser.Error:
            setup_cfg = configparser.ConfigParser(interpolation=None)

    import_root = "."
    packages, modules = [], []
    src_packages, src_modules = _find_packages(root / "src")
    if src_packages or src_modules:
        import_root, packages, modules = "src", src_packages, src_modules
    else:
        packages, modules = _find_packages(root)
    if packages:
        # A repo with packages rarely means its stray top-level scripts as library modules.
        modules = [m for m in modules if _normalize(m) == _normalize(str(project.get("name", "")))]

    dist_name = str(project.get("name") or "")
    if not dist_name and setup_cfg.has_option("metadata", "name"):
        dist_name = setup_cfg.get("metadata", "name").strip()
    if not dist_name and (root / "setup.py").is_file():
        match = re.search(
            r"\bname\s*=\s*['\"]([^'\"]+)['\"]",
            (root / "setup.py").read_text(encoding="utf-8", errors="replace"),
        )
        dist_name = match.group(1) if match else ""
    if not dist_name:
        dist_name = (packages or modules or [root.name])[0]

    requires_python = project.get("requires-python")
    if not requires_python and setup_cfg.has_option("options", "python_requires"):
        requires_python = setup_cfg.get("options", "python_requires").strip()

    build_requires = [
        str(r) for r in pyproject.get("build-system", {}).get("requires", []) if isinstance(r, str)
    ]
    if not build_requires:
        build_requires = ["setuptools", "wheel"]

    extras: list[str] = []
    opt = project.get("optional-dependencies", {})
    if isinstance(opt, dict):
        extras = [k for k in opt if k.lower() in _TEST_EXTRA_NAMES]
    if not extras and setup_cfg.has_section("options.extras_require"):
        extras = [k for k in setup_cfg["options.extras_require"] if k in _TEST_EXTRA_NAMES]

    groups_table = pyproject.get("dependency-groups", {})
    groups = (
        [g for g in groups_table if g.lower() in _TEST_EXTRA_NAMES]
        if isinstance(groups_table, dict)
        else []
    )

    req_files: list[str] = []
    for pattern in _REQ_PATTERNS:
        for path in sorted(root.glob(pattern)):
            rel = path.relative_to(root).as_posix()
            # ``tests37.txt``-style files pin an old interpreter's dependency set: skip them.
            versioned = re.search(r"\d+\.txt$", path.name) is not None
            if path.is_file() and rel not in req_files and "doc" not in path.name and not versioned:
                req_files.append(rel)

    return ProjectLayout(
        dist_name=dist_name,
        import_root=import_root,
        packages=packages,
        modules=modules,
        requires_python=str(requires_python) if requires_python else None,
        build_requires=build_requires,
        test_extras=sorted(extras),
        dependency_groups=sorted(groups),
        requirement_files=req_files,
        tox_deps=_tox_deps(root),
        has_pyproject=(root / "pyproject.toml").is_file(),
        has_setup_py=(root / "setup.py").is_file(),
    )


_REQ_LINE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?\s*([<>=!~][^;#\s]*)?$")


def _tox_deps(root: Path) -> list[str]:
    """Plain requirement lines of ``[testenv] deps`` in ``tox.ini`` (substitutions skipped)."""
    path = root / "tox.ini"
    if not path.is_file():
        return []
    cfg = configparser.ConfigParser(interpolation=None)
    try:
        cfg.read(path, encoding="utf-8")
    except configparser.Error:
        return []
    if not cfg.has_option("testenv", "deps"):
        return []
    deps = []
    for line in cfg.get("testenv", "deps").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and _REQ_LINE.match(line):
            deps.append(line)
    return deps
