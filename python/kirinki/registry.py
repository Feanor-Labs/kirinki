"""Model registry, Hugging Face bundle downloader, and SHA-256 verification for Kirinki."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Dict, Optional, Tuple
import zipfile

CORE12_LANGUAGES: Tuple[str, ...] = (
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "pl",
    "zh",
    "ja",
    "ko",
    "ar",
    "vi",
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    hf_repo_id: str
    fallback_hf_repo_id: Optional[str]
    license: str
    languages: Tuple[str, ...]
    coreml_zip_path: str
    coreml_zip_bytes: int
    coreml_zip_sha256: str
    uncompressed_mb: float
    summary: str
    requires_kebd_rebuild: bool = False


MODELS: Dict[str, ModelSpec] = {
    "110m": ModelSpec(
        key="110m",
        name="Kirinki-110M + Kirinki-Edit-14M",
        hf_repo_id="FeanorLabs/Kirinki-110M",
        fallback_hf_repo_id=None,
        license="CC BY 4.0 (ASR) + Apache-2.0 (Edit-14M & ITN)",
        languages=("en",),
        coreml_zip_path="kirinki-110m-coreml.zip",
        coreml_zip_bytes=74_147_000,
        coreml_zip_sha256="4e2fbc0dd3acbc2b71c68f467099b5b3ab5d5f74ab2acbb04663eacf9e818ea1",
        uncompressed_mb=79.87,
        summary="74.2 MB English dictation stack (FastConformer-TDT-CTC + 14M word-edit tagger + ITN v2); 507x iPhone 15 Pro RTFx, 27.3 MB peak phys_footprint.",
        requires_kebd_rebuild=False,
    ),
    "global": ModelSpec(
        key="global",
        name="Kirinki-Global",
        hf_repo_id="FeanorLabs/Kirinki-Global",
        fallback_hf_repo_id="mgrev/Kirinki-Global",
        license="Apache-2.0",
        languages=CORE12_LANGUAGES,
        coreml_zip_path="coreml/kirinki-global-v1-badcb260076e723a.zip",
        coreml_zip_bytes=135_108_008,
        coreml_zip_sha256="badcb260076e723a58c4e72f22c154459ff66406c8f55ce33a70bf4373e16b75",
        uncompressed_mb=141.78,
        summary="135.1 MB 12-language (core12) ASR + native <|verbatim|>/<|clean|> disfluency control; 56.3 MiB iOS keyboard footprint, 128x Mac / 104x iPhone 15 Pro RTFx.",
        requires_kebd_rebuild=True,
    ),
}

_ALIASES: Dict[str, str] = {
    "110m": "110m",
    "kirinki-110m": "110m",
    "kirinki-110m-en": "110m",
    "en": "110m",
    "global": "global",
    "kirinki-global": "global",
    "multilingual": "global",
}


def get_model_spec(model: str) -> ModelSpec:
    normalized = model.strip().lower()
    canonical = _ALIASES.get(normalized)
    if canonical is None:
        valid = ", ".join(sorted(MODELS))
        raise ValueError(f"Unknown Kirinki model {model!r}. Expected one of: {valid}")
    return MODELS[canonical]


def default_cache_dir() -> Path:
    env_dir = os.environ.get("KIRINKI_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "kirinki"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_bundle_root(extract_dir: Path) -> Path:
    """Locate the directory directly containing .mlmodelc bundles after ZIP extraction."""
    if any(extract_dir.glob("*.mlmodelc")):
        return extract_dir
    for child in sorted(extract_dir.iterdir()):
        if child.is_dir() and any(child.glob("*.mlmodelc")):
            return child
    return extract_dir


def download_coreml_bundle(
    model: str,
    *,
    cache_dir: Optional[Path] = None,
    verify_sha256: bool = True,
    force: bool = False,
) -> Path:
    """Download, verify, and unpack an official Kirinki Core ML bundle from Hugging Face."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError

    spec = get_model_spec(model)
    root = (Path(cache_dir) if cache_dir is not None else default_cache_dir()) / spec.key
    extract_dir = root / "bundle"
    marker = root / ".verified_sha256"

    if not force and marker.is_file() and marker.read_text(encoding="utf-8").strip() == spec.coreml_zip_sha256:
        bundle_root = _resolve_bundle_root(extract_dir)
        if any(bundle_root.glob("*.mlmodelc")):
            if spec.requires_kebd_rebuild:
                from .global_coreml import reconstruct_kebd_embedding

                reconstruct_kebd_embedding(bundle_root)
            return bundle_root

    root.mkdir(parents=True, exist_ok=True)
    repos = [spec.hf_repo_id] + ([spec.fallback_hf_repo_id] if spec.fallback_hf_repo_id else [])
    zip_local: Optional[Path] = None
    last_err: Optional[Exception] = None
    for repo_id in repos:
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=spec.coreml_zip_path,
                cache_dir=str(root / "hf_cache"),
            )
            try:
                hf_hub_download(
                    repo_id=repo_id,
                    filename="config.json",
                    cache_dir=str(root / "hf_cache"),
                )
            except HfHubHTTPError:
                pass
            zip_local = Path(downloaded)
            break
        except HfHubHTTPError as exc:
            last_err = exc
            continue

    if zip_local is None:
        raise RuntimeError(
            f"Failed to download {spec.coreml_zip_path} from {repos}"
        ) from last_err

    if verify_sha256:
        actual = sha256_file(zip_local)
        if actual != spec.coreml_zip_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {spec.coreml_zip_path}: "
                f"expected {spec.coreml_zip_sha256}, got {actual}"
            )

    if extract_dir.exists():
        import shutil

        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_local, "r") as zf:
        zf.extractall(extract_dir)

    bundle_root = _resolve_bundle_root(extract_dir)
    if spec.requires_kebd_rebuild:
        from .global_coreml import reconstruct_kebd_embedding

        reconstruct_kebd_embedding(bundle_root)

    marker.write_text(spec.coreml_zip_sha256 + "\n", encoding="utf-8")
    return bundle_root
