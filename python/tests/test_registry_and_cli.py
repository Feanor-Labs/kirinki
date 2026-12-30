"""Unit tests for Kirinki model registry and CLI."""
from __future__ import annotations

import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from kirinki import (
    CORE12_LANGUAGES,
    MODELS,
    download_coreml_bundle,
    download_portable_bundle,
    get_model_spec,
)
from kirinki.cli import main as cli_main


def test_registry_specs_and_aliases() -> None:
    assert len(CORE12_LANGUAGES) == 12
    assert set(MODELS) == {"110m", "global"}
    assert get_model_spec("kirinki-110m").key == "110m"
    assert get_model_spec("kirinki-global").key == "global"
    assert len(MODELS["110m"].coreml_zip_sha256) == 64
    assert len(MODELS["global"].coreml_zip_sha256) == 64

    # Kirinki-110M v2 Core ML & portable .kbin archive metadata (verified against manifest.json)
    m110 = MODELS["110m"]
    assert m110.coreml_zip_path == "coreml/kirinki-110m-v2-f88fb40a6f1ae65e.zip"
    assert m110.coreml_zip_bytes == 77_461_600
    assert m110.coreml_zip_sha256 == "f88fb40a6f1ae65eb5055b1cb0bf6b2566b343563fee6aa478f9ee2fc66bd355"
    assert m110.uncompressed_mb == 83.76
    assert m110.portable_zip_path == "portable/kirinki-110m-v2-719d142a0191ac46.zip"
    assert m110.portable_zip_bytes == 75_768_395
    assert m110.portable_zip_sha256 == "719d142a0191ac46a5f030460d5048e6e45138eb095f869c747cef5504ac2074"
    assert m110.portable_kbin_filename == "kirinki-110m-v2.kbin"
    assert m110.portable_kbin_bytes == 82_320_960
    assert m110.portable_kbin_sha256 == "2fb22bebc06c4b0a3a999cd9a12eb2ca34da75677db4b004b38954c83963554f"

    mglob = MODELS["global"]
    assert mglob.portable_zip_path == "portable/kirinki-global-v1.zip"
    assert mglob.portable_zip_bytes == 133_233_274
    assert mglob.portable_zip_sha256 == "ac0e9efac7337aac28cd6973a9b3bb8741a36a7e578417e9153ed451063d39e9"
    assert mglob.portable_kbin_filename == "kirinki-global-v1.kbin"
    assert mglob.portable_kbin_bytes == 138_551_104
    assert mglob.portable_kbin_sha256 == "d306e155b15787e1377e360eee16c978c4688ed9dd666cf6cd9229a87d32049e"


def test_download_coreml_bundle_fetches_config_json(tmp_path: Path) -> None:
    fake_zip = tmp_path / "bundle.zip"
    with zipfile.ZipFile(fake_zip, "w") as zf:
        zf.writestr("Dummy.mlmodelc/metadata.json", "{}")
    fake_cfg = tmp_path / "config.json"
    fake_cfg.write_text('{"model_type": "test"}\n', encoding="utf-8")

    requested: list[tuple[str, str]] = []

    def fake_hf_hub_download(*, repo_id: str, filename: str, cache_dir: str) -> str:
        requested.append((repo_id, filename))
        return str(fake_cfg if filename == "config.json" else fake_zip)

    with patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_hub_download):
        bundle_dir = download_coreml_bundle("110m", cache_dir=tmp_path / "cache", verify_sha256=False)

    assert (bundle_dir / "Dummy.mlmodelc" / "metadata.json").is_file()
    assert requested == [
        ("FeanorLabs/Kirinki-110M", "coreml/kirinki-110m-v2-f88fb40a6f1ae65e.zip"),
        ("FeanorLabs/Kirinki-110M", "config.json"),
    ]


def test_download_revision_forwarding(tmp_path: Path) -> None:
    fake_zip = tmp_path / "portable.zip"
    with zipfile.ZipFile(fake_zip, "w") as zf:
        zf.writestr("kirinki-110m-v2.kbin", b"KBIN" + b"\x00" * 124)
    fake_cfg = tmp_path / "config.json"
    fake_cfg.write_text('{"model_type": "test"}\n', encoding="utf-8")

    seen_calls: list[tuple[str, str, str | None]] = []

    def fake_hf_hub_download(*, repo_id: str, filename: str, cache_dir: str, revision: str | None = None) -> str:
        seen_calls.append((repo_id, filename, revision))
        return str(fake_cfg if filename == "config.json" else fake_zip)

    with patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_hub_download):
        kbin = download_portable_bundle("110m", cache_dir=tmp_path / "cache", verify_sha256=False, revision="v2.0")

    assert kbin.name == "kirinki-110m-v2.kbin"
    assert seen_calls == [
        ("FeanorLabs/Kirinki-110M", "portable/kirinki-110m-v2-719d142a0191ac46.zip", "v2.0"),
        ("FeanorLabs/Kirinki-110M", "config.json", "v2.0"),
    ]


def test_cli_models_and_itn_edit(capsys) -> None:
    assert cli_main(["models"]) == 0
    out = capsys.readouterr().out
    assert "Kirinki-Global" in out
    assert "Kirinki-110M" in out

    assert cli_main(["edit", "--itn-only", "Shipping v four point two for four dollars and ninety nine cents."]) == 0
    out2 = capsys.readouterr().out.strip()
    assert out2 == "Shipping v4.2 for $4.99."


def test_download_portable_bundle_caches_and_validates(tmp_path: Path) -> None:
    fake_zip = tmp_path / "portable.zip"
    with zipfile.ZipFile(fake_zip, "w") as zf:
        zf.writestr("kirinki-global-v1.kbin", b"KBIN" + b"\x00" * 124)

    calls: list[tuple[str, str]] = []

    def fake_hf_hub_download(*, repo_id: str, filename: str, cache_dir: str) -> str:
        calls.append((repo_id, filename))
        return str(fake_zip)

    cache_dir = tmp_path / "cache"
    with patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_hub_download):
        kbin_path = download_portable_bundle("global", cache_dir=cache_dir, verify_sha256=False)
        # Second call hits local verified marker without calling hf_hub_download again.
        kbin_path_cached = download_portable_bundle("global", cache_dir=cache_dir, verify_sha256=False)

    assert kbin_path == kbin_path_cached
    assert kbin_path.name == "kirinki-global-v1.kbin"
    assert kbin_path.read_bytes().startswith(b"KBIN")
    assert calls == [
        ("FeanorLabs/Kirinki-Global", "portable/kirinki-global-v1.zip"),
        ("FeanorLabs/Kirinki-Global", "config.json"),
    ]

    # Checksum mismatch raises ValueError when verify_sha256=True.
    with patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_hub_download):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            download_portable_bundle("global", cache_dir=cache_dir, verify_sha256=True, force=True)

    # Zip-Slip path traversal is rejected before extraction.
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.kbin", b"bad")
    with patch("huggingface_hub.hf_hub_download", return_value=str(evil_zip)):
        with pytest.raises(ValueError, match="Unsafe ZIP entry"):
            download_portable_bundle("110m", cache_dir=cache_dir, verify_sha256=False, force=True)
