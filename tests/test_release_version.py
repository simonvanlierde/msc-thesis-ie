import json
import re
import tomllib
from pathlib import Path

import yaml


def test_release_versions_agree() -> None:
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    citation = yaml.safe_load((root / "CITATION.cff").read_text())
    codemeta = json.loads((root / "codemeta.json").read_text())
    changelog = (root / "CHANGELOG.md").read_text()
    release = re.search(r"^## \[(?!Unreleased\])([^\]]+)\]", changelog, re.MULTILINE)

    version = project["project"]["version"]
    assert citation.get("version") == version, "Update the software version in CITATION.cff"
    assert codemeta.get("version") == version, "Update the software version in codemeta.json"
    assert release is not None, "Add a version heading to CHANGELOG.md"
    assert release[1] == version, "Update the latest version heading in CHANGELOG.md"
