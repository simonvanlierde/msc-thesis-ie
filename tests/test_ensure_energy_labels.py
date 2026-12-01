"""Tests for the EP-Online energy-label provider."""

import io
import zipfile
from typing import TYPE_CHECKING, Self

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from scripts.gis import ensure_energy_labels

CSV = "Pand_bagverblijfsobjectid;Pand_energieklasse\n0518010000000001;A\n"


class _Response:
    def __init__(self, zip_path: Path) -> None:
        self.raw = io.BytesIO(zip_path.read_bytes())

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, str]:
        return {"downloadUrl": "https://example.org/x.zip"}


def test_truncated_extract_leaves_no_final_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zip_path = tmp_path / "src.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("labels.csv", CSV)

    class _Session:
        def get(self, *_: object, **__: object) -> _Response:
            return _Response(zip_path)

    real_copy = ensure_energy_labels.shutil.copyfileobj

    def short_copy(source: object, target: object) -> None:
        if getattr(source, "name", "") == "labels.csv":  # the zip member, not the download
            target.write(b"x")  # ty: ignore[missing-attribute]
            return
        real_copy(source, target)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(ensure_energy_labels, "retrying_session", _Session)
    monkeypatch.setattr(ensure_energy_labels, "_load_api_key", lambda: "key")
    monkeypatch.setattr(ensure_energy_labels.shutil, "copyfileobj", short_copy)
    labels = tmp_path / "out" / "labels.csv"
    with pytest.raises(SystemExit, match="Truncated"):
        ensure_energy_labels._download_export(labels)  # noqa: SLF001
    assert list(labels.parent.iterdir()) == []
