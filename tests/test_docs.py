"""Checks that the docs keep up with the inputs and stay reachable from the README."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "docs" / "methods.md"

# Snakefile rules that download or extract an external input.
FETCH_RULE = re.compile(r"^rule ((?:fetch|download|discover|provide)_\w+):", re.MULTILINE)
MARKDOWN_LINK = re.compile(r"\]\(([^)#\s]+\.md)(?:#[^)]*)?\)")


def _inputs_table() -> str:
    text = METHODS.read_text(encoding="utf-8")
    section = text.split("\n## Inputs\n", 1)[1].split("\n## ", 1)[0]
    return "\n".join(line for line in section.splitlines() if line.startswith("|"))


def _sources() -> list[str]:
    with (ROOT / "sources.toml").open("rb") as handle:
        return [source["id"] for source in tomllib.load(handle)["source"]]


def _fetch_rules() -> list[str]:
    return FETCH_RULE.findall((ROOT / "Snakefile").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "name",
    [*_sources(), *_fetch_rules()],
)
def test_methods_inputs_table_names_every_source_and_fetch_rule(name: str) -> None:
    assert f"`{name}`" in _inputs_table(), f"docs/methods.md's Inputs table does not name `{name}`"


def test_every_doc_page_is_reachable_from_the_readme() -> None:
    seen: set[Path] = set()
    queue = [ROOT / "README.md"]
    while queue:
        page = queue.pop()
        for target in MARKDOWN_LINK.findall(page.read_text(encoding="utf-8")):
            linked = (page.parent / target).resolve()
            if linked.is_file() and linked not in seen:
                seen.add(linked)
                queue.append(linked)
    unreachable = sorted(str(page.relative_to(ROOT)) for page in (ROOT / "docs").rglob("*.md") if page not in seen)
    assert not unreachable, f"no link path from README.md reaches {unreachable}"
