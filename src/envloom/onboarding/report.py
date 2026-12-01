"""Onboarding report rendering (``docs/03`` §5)."""

from collections.abc import Mapping
from typing import Any

__all__ = ["render_markdown"]


def render_markdown(details: Mapping[str, Any]) -> str:
    """Render the per-repository onboarding report as Markdown from its JSON details."""
    p = details["profile"]
    feas = p["feasibility"]
    out = [
        f"# Onboarding report: {p['name']} (`{p['repo_id']}`)",
        "",
        f"- Source: `{p['source']['url']}` @ `{p['source']['ref']}`",
        f"- Archive SHA-256: `{p['source']['archive_sha256']}`",
        f"- Visibility: {p['visibility']}; fork namespace: `{p['fork']['namespace']}`",
        f"- License: {p['license']['spdx']} (permissive: {p['license']['permissive']})",
        f"- Python {p['python']['version']}; environment candidate: "
        f"{details['env'].get('candidate')}; image `{details['env'].get('image_tag')}`",
        f"- Tests: {p['tests']['total']} collected, {details['counts']['usable']} usable "
        f"({details['counts']['visible']} visible / {details['counts']['hidden']} hidden), "
        f"{len(p['tests']['flaky'])} flaky, {len(p['tests']['excluded'])} excluded; "
        f"suite runtime {p['tests']['runtime_s']:.1f} s",
        f"- Line coverage: {p['coverage']['line_rate']:.1%}",
        f"- Docs: {p['docs']['passages']} passages from {', '.join(p['docs']['sources']) or '-'}; "
        f"api_doc_coverage {p['docs']['api_doc_coverage']:.2f}",
        f"- Functions: {p['functions']['count']} ({p['functions']['public']} public); "
        f"size {p['size']['loc']} LOC in {p['size']['modules']} modules",
        "",
        f"## Feasibility: **{feas['recommendation']}** (score {feas['score']:.2f})",
        "",
        "| Check | Passed | Value | Threshold | Hard | Note |",
        "|---|---|---|---|---|---|",
    ]
    for c in feas["checks"]:
        out.append(
            f"| {c['name']} | {'yes' if c['passed'] else 'NO'} | {c['value']} | "
            f"{c['threshold']} | {'hard' if c['hard'] else 'soft'} | {c['note']} |"
        )
    out += ["", "## Timings (s)", ""]
    out += [f"- {k}: {v:.1f}" for k, v in sorted(p["timings"].items())]
    if details.get("env_error"):
        out += ["", "## Environment errors", "", "```", str(details["env_error"])[-3000:], "```"]
    if details.get("collection_errors"):
        out += ["", "## Collection errors", ""]
        out += [f"- `{e}`" for e in details["collection_errors"][:50]]
    if details.get("rename_broken"):
        out += ["", "## Tests broken by renaming (excluded)", ""]
        out += [f"- `{t}`" for t in details["rename_broken"][:50]]
    return "\n".join(out) + "\n"
