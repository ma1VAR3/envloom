"""Step 2 of onboarding: detect the SPDX license (``docs/03`` §2).

Detection is static: license files are matched against characteristic phrases, and packaging
metadata (``project.license``, ``License ::`` classifiers) fills gaps. Permissive licenses pass the
feasibility check; copyleft or unknown licenses lead to ``review`` for public repositories and are
report-only for private ones (``docs/17`` §3).
"""

import re
import tomllib
from pathlib import Path

from envloom.schemas.repo import LicenseInfo

__all__ = ["PERMISSIVE", "detect_license"]

#: SPDX identifiers treated as permissive [DEFAULT].
PERMISSIVE = frozenset(
    {
        "MIT",
        "MIT-0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "Apache-2.0",
        "ISC",
        "PSF-2.0",
        "Python-2.0",
        "Unlicense",
        "0BSD",
        "Zlib",
        "HPND",
    }
)

_FILE_RE = re.compile(r"^(LICEN[CS]E|COPYING|COPYRIGHT|NOTICE)([-._].*)?$", re.IGNORECASE)

# Ordered: more specific signatures first.
_SIGNATURES: list[tuple[str, tuple[str, ...]]] = [
    ("AGPL-3.0", ("GNU AFFERO GENERAL PUBLIC LICENSE",)),
    ("LGPL-3.0", ("GNU LESSER GENERAL PUBLIC LICENSE", "Version 3")),
    ("LGPL-2.1", ("GNU LESSER GENERAL PUBLIC LICENSE", "Version 2.1")),
    ("GPL-3.0", ("GNU GENERAL PUBLIC LICENSE", "Version 3")),
    ("GPL-2.0", ("GNU GENERAL PUBLIC LICENSE", "Version 2")),
    ("MPL-2.0", ("Mozilla Public License", "2.0")),
    ("Apache-2.0", ("Apache License", "Version 2.0")),
    ("Apache-2.0", ("Licensed under the Apache License, Version 2.0",)),
    ("PSF-2.0", ("PYTHON SOFTWARE FOUNDATION LICENSE",)),
    ("ISC", ("Permission to use, copy, modify, and/or distribute this software for any",)),
    ("ISC", ("Permission to use, copy, modify, and distribute this software for any",)),
    ("Unlicense", ("This is free and unencumbered software released into the public domain",)),
    ("MIT", ("Permission is hereby granted, free of charge, to any person obtaining a copy",)),
    (
        "BSD-3-Clause",
        ("Redistribution and use in source and binary forms", "Neither the name"),
    ),
    ("BSD-3-Clause", ("Redistribution and use in source and binary forms", "names of its")),
    ("BSD-2-Clause", ("Redistribution and use in source and binary forms",)),
]

_CLASSIFIERS = {
    "MIT License": "MIT",
    "BSD License": "BSD-3-Clause",
    "Apache Software License": "Apache-2.0",
    "ISC License (ISCL)": "ISC",
    "Python Software Foundation License": "PSF-2.0",
    "Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "GNU General Public License v3 (GPLv3)": "GPL-3.0",
    "GNU General Public License v2 (GPLv2)": "GPL-2.0",
    "GNU Lesser General Public License v3 (LGPLv3)": "LGPL-3.0",
}

_EXPR_SPLIT = re.compile(r"\s+(?:OR|AND|WITH)\s+|[()]")


def _match_text(text: str) -> str | None:
    norm = " ".join(text.split())
    for spdx, phrases in _SIGNATURES:
        if all(" ".join(p.split()).lower() in norm.lower() for p in phrases):
            return spdx
    return None


def _from_metadata(root: Path) -> str | None:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return None
    lic = project.get("license")
    if isinstance(lic, str) and lic.strip():
        return lic.strip()
    if isinstance(lic, dict) and isinstance(lic.get("text"), str):
        found = _match_text(lic["text"])
        if found:
            return found
    for classifier in project.get("classifiers", []):
        if isinstance(classifier, str) and classifier.startswith("License ::"):
            spdx = _CLASSIFIERS.get(classifier.rsplit("::", 1)[-1].strip())
            if spdx:
                return spdx
    return None


def _is_permissive(spdx: str) -> bool:
    """Permissive if every alternative of an ``OR`` expression path we can take is permissive.

    ``A OR B`` is permissive when either side is; ``A AND B`` needs both.
    """
    if " OR " in spdx:
        return any(_is_permissive(part.strip("() ")) for part in spdx.split(" OR "))
    parts = [p.strip() for p in _EXPR_SPLIT.split(spdx) if p.strip()]
    return bool(parts) and all(p in PERMISSIVE for p in parts)


def detect_license(root: Path) -> LicenseInfo:
    """Detect the license of the source tree at ``root``."""
    files = sorted(p.name for p in root.iterdir() if p.is_file() and _FILE_RE.match(p.name))
    detected: list[str] = []
    for name in files:
        try:
            text = (root / name).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        spdx = _match_text(text)
        if spdx and spdx not in detected:
            detected.append(spdx)
    meta = _from_metadata(root)
    notes = ""
    if meta and (not detected or _is_permissive(meta) == all(_is_permissive(d) for d in detected)):
        spdx = meta
        if detected and meta not in detected:
            notes = f"files suggest {', '.join(detected)}"
    elif detected:
        spdx = " AND ".join(detected) if len(detected) > 1 else detected[0]
    else:
        spdx = "NOASSERTION"
        notes = "no license file or metadata found"
    return LicenseInfo(spdx=spdx, files=files, permissive=_is_permissive(spdx), notes=notes)
