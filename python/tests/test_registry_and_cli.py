"""Unit tests for Kirinki model registry and CLI."""
from __future__ import annotations

import zipfile
from pathlib import Path
from unittest.mock import patch

from kirinki import CORE12_LANGUAGES, MODELS, download_coreml_bundle, get_model_spec
from kirinki.cli import main as cli_main


def test_registry_specs_and_aliases() -> None:
    assert len(CORE12_LANGUAGES) == 12
    assert set(MODELS) == {"110m", "global"}
    assert get_model_spec("kirinki-110m").key == "110m"
    assert get_model_spec("kirinki-global").key == "global"
    assert len(MODELS["110m"].coreml_zip_sha256) == 64
    assert len(MODELS["global"].coreml_zip_sha256) == 64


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
        ("FeanorLabs/Kirinki-110M", "kirinki-110m-coreml.zip"),
        ("FeanorLabs/Kirinki-110M", "config.json"),
    ]


def test_cli_models_and_itn_edit(capsys) -> None:
    assert cli_main(["models"]) == 0
    out = capsys.readouterr().out
    assert "Kirinki-Global" in out
    assert "Kirinki-110M" in out

    assert cli_main(["edit", "--itn-only", "Shipping v four point two for four dollars and ninety nine cents."]) == 0
    out2 = capsys.readouterr().out.strip()
    assert out2 == "Shipping v4.2 for $4.99."
