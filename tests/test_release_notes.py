"""The release workflow's notes come from .github/scripts/release-notes.sh."""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "release-notes.sh"

HEAD = "# Changelog\n\n## [Unreleased]\n\n- Next.\n\n"


@pytest.mark.parametrize(
    ("changelog", "expected"),
    [
        pytest.param(
            HEAD + "## [1.2.0] - 2027-01-01\n\n### Fixed\n\n- A fix.\n",
            "### Fixed\n\n- A fix.",
            id="section",
        ),
        pytest.param(HEAD + "## [1.2.0]\n\n- A fix.\n\n## Older history\n\n- Old.\n", "- A fix.", id="ends-at-any-h2"),
        pytest.param(
            HEAD + "## [1.2.0]\n\n- A fix.\n\n[Unreleased]: https://example.org/u\n[1.2.0]: https://example.org/1\n",
            "- A fix.",
            id="drops-trailing-links",
        ),
        pytest.param(HEAD + "## [1.2.0]\n\n### Added\n\n## [1.1.0]\n\n- Old.\n", None, id="headings-only"),
        pytest.param(HEAD + "## [1.2.0]\n\n\n## [1.1.0]\n\n- Old.\n", None, id="empty"),
        pytest.param(HEAD + "## [1.2.0-rc1]\n\n- Candidate.\n", None, id="missing"),
    ],
)
def test_release_notes(tmp_path: Path, changelog: str, expected: str | None) -> None:
    path = tmp_path / "CHANGELOG.md"
    path.write_text(changelog)
    result = subprocess.run(  # noqa: S603
        [str(SCRIPT), "v1.2.0", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if expected is None:
        assert result.returncode == 1, result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == expected
