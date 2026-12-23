"""Unit tests for Kirinki model registry and CLI."""
from __future__ import annotations

from kirinki import CORE12_LANGUAGES, MODELS, get_model_spec
from kirinki.cli import main as cli_main


def test_registry_specs_and_aliases() -> None:
    assert len(CORE12_LANGUAGES) == 12
    assert set(MODELS) == {"110m", "global"}
    assert get_model_spec("kirinki-110m").key == "110m"
    assert get_model_spec("kirinki-global").key == "global"
    assert len(MODELS["110m"].coreml_zip_sha256) == 64
    assert len(MODELS["global"].coreml_zip_sha256) == 64


def test_cli_models_and_itn_edit(capsys) -> None:
    assert cli_main(["models"]) == 0
    out = capsys.readouterr().out
    assert "Kirinki-Global" in out
    assert "Kirinki-110M" in out

    assert cli_main(["edit", "--itn-only", "Shipping v four point two for four dollars and ninety nine cents."]) == 0
    out2 = capsys.readouterr().out.strip()
    assert out2 == "Shipping v4.2 for $4.99."
