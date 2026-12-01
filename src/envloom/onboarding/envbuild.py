"""Step 3 of onboarding: the repository environment (``docs/03`` §2).

Heuristics produce a Dockerfile that installs the package's dependencies, its test dependencies
and its build backend from pinned base images, so test runs afterwards work **offline**: the
working tree is installed in editable mode inside each (network-less) container with
``--no-build-isolation --no-index``. The package itself is uninstalled from the image so tests
always import the copied working tree, never a stale installed copy.

Candidates go from rich (extras, dependency groups, requirement files, tox deps) to minimal; the
pipeline uses the first one that builds. An optional Tier-1 LLM helper (``docs/10``) may propose
extra requirements when every candidate fails or the suite cannot run; its proposal is accepted
only if the suite then runs (a deterministic check).
"""

import json
import re
from dataclasses import dataclass, replace

from envloom.ids import sha256_hex
from envloom.onboarding.layout import ProjectLayout

__all__ = [
    "BASE_IMAGES",
    "COVERAGE_PIN",
    "PIP_PIN",
    "PYTEST_PIN",
    "EnvCandidate",
    "choose_python",
    "env_candidates",
    "render_dockerfile",
    "render_repo_dockerfile",
]

#: Pinned base images (``docker pull`` on 2026-11-30; refresh deliberately) [DEFAULT].
BASE_IMAGES: dict[str, str] = {
    "3.11": "python:3.11-slim@"
    "sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34",
    "3.12": "python:3.12-slim@"
    "sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159",
    "3.13": "python:3.13-slim@"
    "sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7",
    "3.14": "python:3.14-slim@"
    "sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604",
}
#: Preference order when ``requires-python`` allows several versions.
_PREFERENCE = ("3.12", "3.13", "3.11", "3.14")

PIP_PIN = "pip==25.2"
PYTEST_PIN = "pytest==8.4.1"
COVERAGE_PIN = "coverage==7.17.3"

_SPEC_RE = re.compile(r"^\s*(~=|==|!=|<=|>=|<|>)\s*(\d+)(?:\.(\d+|\*))?")
_REQ_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-\[\],<>=!~ ;\"'()*+]*$")


def _version_ok(version: str, spec: str | None) -> bool:
    if not spec:
        return True
    major, minor = (int(x) for x in version.split("."))
    have = (major, minor)
    for clause in spec.split(","):
        match = _SPEC_RE.match(clause)
        if not match:
            continue
        op, smaj, smin = match.group(1), int(match.group(2)), match.group(3)
        want = (smaj, int(smin) if smin and smin != "*" else 0)
        ok = {
            ">=": have >= want,
            ">": have > want if smin else have[0] > want[0],
            "<": have < want,
            "<=": have <= want if smin else have[0] <= want[0],
            "==": have == want if smin and smin != "*" else have[0] == want[0],
            "!=": not (have == want if smin and smin != "*" else have[0] == want[0]),
            "~=": have >= want and have[0] == want[0],
        }[op]
        if not ok:
            return False
    return True


def choose_python(requires_python: str | None) -> str:
    """Pick the preferred supported Python version allowed by ``requires-python``."""
    for version in _PREFERENCE:
        if _version_ok(version, requires_python):
            return version
    return _PREFERENCE[0]


@dataclass(frozen=True, slots=True)
class EnvCandidate:
    """One way to install a project; rendered into a Dockerfile."""

    label: str
    python: str
    extras: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    requirement_files: tuple[str, ...] = ()
    extra_requirements: tuple[str, ...] = ()
    build_requires: tuple[str, ...] = ()
    dist_name: str = ""
    pretend_version: str = "0.0.0"


def env_candidates(
    layout: ProjectLayout, *, pretend_version: str | None = None
) -> list[EnvCandidate]:
    """Install candidates from richest to most minimal (deduplicated).

    ``full`` (extras, groups, all requirement files, tox deps) → ``test_requirements`` (extras,
    groups, test requirement files) → ``extras`` → ``bare``.
    """
    bare = EnvCandidate(
        label="bare",
        python=choose_python(layout.requires_python),
        build_requires=tuple(_safe(layout.build_requires)),
        dist_name=layout.dist_name,
        pretend_version=pretend_version or "0.0.0",
    )
    extras_only = replace(
        bare,
        label="extras",
        extras=tuple(layout.test_extras),
        groups=tuple(layout.dependency_groups),
    )
    full = replace(
        extras_only,
        label="full",
        requirement_files=tuple(layout.requirement_files),
        extra_requirements=tuple(_safe(layout.tox_deps)),
    )
    test_reqs = replace(
        extras_only,
        label="test_requirements",
        requirement_files=tuple(f for f in layout.requirement_files if "test" in f),
    )
    out: list[EnvCandidate] = []
    seen: set[tuple[object, ...]] = set()
    for cand in (full, test_reqs, extras_only, bare):
        key = (cand.extras, cand.groups, cand.requirement_files, cand.extra_requirements)
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def _safe(requirements: list[str] | tuple[str, ...]) -> list[str]:
    """Requirement strings that are safe to splice into a Dockerfile ``RUN`` line."""
    return [r for r in requirements if _REQ_SAFE.match(r) and "\n" not in r]


def _q(arg: str) -> str:
    """JSON-quote one shell word (Dockerfile ``RUN`` lines are shell; values are pre-validated)."""
    return json.dumps(arg)


def render_dockerfile(cand: EnvCandidate) -> str:
    """Dockerfile text for a candidate. Build context = the fork tree; nothing is copied in."""
    target = "." + (f"[{','.join(cand.extras)}]" if cand.extras else "")
    install = ["python", "-m", "pip", "install", target]
    for group in cand.groups:
        install += ["--group", group]
    for req in cand.requirement_files:
        install += ["-r", req]
    install += list(cand.extra_requirements)
    # ``editables`` backs hatchling's editable builds; ``wheel`` old setuptools ones.
    build_reqs = " ".join(_q(r) for r in (*cand.build_requires, "wheel", "editables"))
    lines = [
        f"FROM {BASE_IMAGES[cand.python]}",
        "ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PIP_ROOT_USER_ACTION=ignore \\",
        "    PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 \\",
        f"    SETUPTOOLS_SCM_PRETEND_VERSION={_q(cand.pretend_version)}",
        f"RUN python -m pip install {_q(PIP_PIN)}",
        f"RUN python -m pip install {build_reqs}",
        "RUN --mount=type=bind,source=.,target=/src,rw cd /src && "
        + " ".join(_q(a) if i >= 4 else a for i, a in enumerate(install)),
        f"RUN python -m pip uninstall -y {_q(cand.dist_name)} || true",
        f'RUN python -c "import pytest" 2>/dev/null || python -m pip install {_q(PYTEST_PIN)}',
        f'RUN python -c "import coverage" 2>/dev/null || python -m pip install {_q(COVERAGE_PIN)}',
        "WORKDIR /work",
        "",
    ]
    return "\n".join(lines)


def render_repo_dockerfile(env_image_tag: str, import_root: str) -> str:
    """Dockerfile of the repo base image (build context = the visible fork tree).

    ``FROM`` the env image (content-addressed tag), the tree at ``/app``, an offline editable
    install, and no bytecode anywhere. ``PYTHONPATH`` also points at the import root so imports work
    even if the build backend cannot do an editable install.
    """
    root = "/app" if import_root in {"", "."} else f"/app/{import_root}"
    return "\n".join(
        [
            f"FROM {env_image_tag}",
            "ENV PYTHONDONTWRITEBYTECODE=1",
            f"ENV PYTHONPATH={root}",
            "WORKDIR /app",
            "COPY . /app",
            "RUN python -m pip install --no-deps --no-build-isolation --no-index --quiet -e /app"
            " || echo 'envloom: editable install failed; relying on PYTHONPATH'",
            "RUN find /app -name __pycache__ -type d -prune -exec rm -rf {} + "
            "&& find /app -name '*.py[co]' -delete",
            "",
        ]
    )


def dockerfile_sha256(text: str) -> str:
    """SHA-256 of a Dockerfile's text."""
    return sha256_hex(text.encode("utf-8"))


def base_image_digest(cand: EnvCandidate) -> str:
    """The ``sha256:…`` digest of a candidate's pinned base image."""
    return BASE_IMAGES[cand.python].split("@", 1)[1]
