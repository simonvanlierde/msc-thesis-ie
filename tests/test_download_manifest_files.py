"""Tests for the manifest tile downloader."""

import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Self

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterable

from scripts.gis import download_manifest_files

TILE = b"tile bytes"


class _Response:
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int) -> Iterable[bytes]:  # noqa: ARG002 - mirrors requests
        return [TILE]


class _Session:
    def get(self, url: str, **_: object) -> _Response:  # noqa: ARG002 - mirrors requests
        return _Response()


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int) -> Path:
    manifest = tmp_path / "manifest.json"
    tile = {"bladnr": "30dn2", "download_link": "https://example.org/a/30DN2.zip", "download_size_bytes": size}
    manifest.write_text(json.dumps({"tiles": [tile]}))
    local = tmp_path / "local.json"
    monkeypatch.setattr(download_manifest_files, "retrying_session", _Session)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download",
            "--manifest",
            str(manifest),
            "--output-dir",
            str(tmp_path / "tiles"),
            "--local-manifest",
            str(local),
        ],
    )
    download_manifest_files.main()
    return local


def test_local_manifest_records_each_tile_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = _run(tmp_path, monkeypatch, size=len(TILE))

    (tile,) = json.loads(local.read_text())["tiles"]
    assert tile["sha256"] == hashlib.sha256(TILE).hexdigest()
    assert Path(tile["local_path"]).read_bytes() == TILE


def test_size_mismatch_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="Downloaded size mismatch"):
        _run(tmp_path, monkeypatch, size=len(TILE) + 1)


def test_failed_stream_leaves_no_final_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Broken(_Response):
        def iter_content(self, chunk_size: int) -> Iterable[bytes]:  # noqa: ARG002 - mirrors requests
            yield TILE
            msg = "connection dropped"
            raise ConnectionError(msg)

    class _BrokenSession:
        def get(self, url: str, **_: object) -> _Response:  # noqa: ARG002 - mirrors requests
            return _Broken()

    monkeypatch.setattr(download_manifest_files, "retrying_session", _BrokenSession)
    output = tmp_path / "tiles" / "30DN2.zip"
    with pytest.raises(ConnectionError):
        download_manifest_files._download("https://example.org/a/30DN2.zip", output, len(TILE))  # noqa: SLF001
    assert list(output.parent.iterdir()) == []
