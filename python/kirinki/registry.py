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
    portable_zip_path: str = ""
    portable_zip_bytes: int = 0
    portable_zip_sha256: str = ""
    portable_kbin_filename: str = ""
    portable_kbin_bytes: int = 0
    portable_kbin_sha256: str = ""


MODELS: Dict[str, ModelSpec] = {
    "110m": ModelSpec(
        key="110m",
        name="Kirinki-110M + Kirinki-Edit-14M",
        hf_repo_id="FeanorLabs/Kirinki-110M",
        fallback_hf_repo_id=None,
        license="CC BY 4.0 (ASR) + Apache-2.0 (Edit-14M & ITN)",
        languages=("en",),
        coreml_zip_path="coreml/kirinki-110m-v2-f88fb40a6f1ae65e.zip",
        coreml_zip_bytes=77_461_600,
        coreml_zip_sha256="f88fb40a6f1ae65eb5055b1cb0bf6b2566b343563fee6aa478f9ee2fc66bd355",
        uncompressed_mb=83.76,
        summary="77.5 MB (73.9 MiB) English dictation stack (Kirinki-110M v2 FastConformer-TDT-CTC + 14M word-edit tagger + ITN v2); 7.84% Open ASR v1.19 7-set WER (HF Jobs H200, 5,530x RTFx), 507x iPhone 15 Pro RTFx (v1 telemetry), 27.3 MB peak phys_footprint.",
        requires_kebd_rebuild=False,
        portable_zip_path="portable/kirinki-110m-v2-719d142a0191ac46.zip",
        portable_zip_bytes=75_768_395,
        portable_zip_sha256="719d142a0191ac46a5f030460d5048e6e45138eb095f869c747cef5504ac2074",
        portable_kbin_filename="kirinki-110m-v2.kbin",
        portable_kbin_bytes=82_320_960,
        portable_kbin_sha256="2fb22bebc06c4b0a3a999cd9a12eb2ca34da75677db4b004b38954c83963554f",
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
        portable_zip_path="portable/kirinki-global-v1.zip",
        portable_zip_bytes=133_233_274,
        portable_zip_sha256="ac0e9efac7337aac28cd6973a9b3bb8741a36a7e578417e9153ed451063d39e9",
        portable_kbin_filename="kirinki-global-v1.kbin",
        portable_kbin_bytes=138_551_104,
        portable_kbin_sha256="d306e155b15787e1377e360eee16c978c4688ed9dd666cf6cd9229a87d32049e",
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
    revision: Optional[str] = None,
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
    dl_kwargs = {"revision": revision} if revision is not None else {}
    zip_local: Optional[Path] = None
    last_err: Optional[Exception] = None
    for repo_id in repos:
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=spec.coreml_zip_path,
                cache_dir=str(root / "hf_cache"),
                **dl_kwargs,
            )
            try:
                hf_hub_download(
                    repo_id=repo_id,
                    filename="config.json",
                    cache_dir=str(root / "hf_cache"),
                    **dl_kwargs,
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


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Extract a ZIP archive into `extract_dir` while rejecting Zip-Slip path traversal."""
    root_resolved = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (extract_dir / member.filename).resolve()
            if root_resolved != target and root_resolved not in target.parents:
                raise ValueError(f"Unsafe ZIP entry outside target directory: {member.filename!r}")
        zf.extractall(extract_dir)


def download_portable_bundle(
    model: str,
    *,
    cache_dir: Optional[Path] = None,
    verify_sha256: bool = True,
    force: bool = False,
    revision: Optional[str] = None,
) -> Path:
    """Download, verify, and unpack a portable `.kbin` v1 bundle from Hugging Face.

    Returns the path to the extracted `.kbin` file (e.g., `kirinki-global-v1.kbin` or
    `kirinki-110m-v2.kbin`) ready for `libkirinki` (`kirinki_cli`, Android JNI, or C++ SDK).
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError

    spec = get_model_spec(model)
    if not spec.portable_zip_path or not spec.portable_kbin_filename:
        raise ValueError(f"Model {spec.key!r} does not define a portable .kbin archive.")

    root = (Path(cache_dir) if cache_dir is not None else default_cache_dir()) / spec.key / "portable"
    extract_dir = root / "bundle"
    kbin_path = extract_dir / spec.portable_kbin_filename
    marker = root / ".verified_portable_sha256"

    if (
        not force
        and marker.is_file()
        and marker.read_text(encoding="utf-8").strip() == spec.portable_zip_sha256
        and kbin_path.is_file()
    ):
        return kbin_path

    root.mkdir(parents=True, exist_ok=True)
    repos = [spec.hf_repo_id] + ([spec.fallback_hf_repo_id] if spec.fallback_hf_repo_id else [])
    dl_kwargs = {"revision": revision} if revision is not None else {}
    zip_local: Optional[Path] = None
    last_err: Optional[Exception] = None
    for repo_id in repos:
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=spec.portable_zip_path,
                cache_dir=str(root / "hf_cache"),
                **dl_kwargs,
            )
            try:
                hf_hub_download(
                    repo_id=repo_id,
                    filename="config.json",
                    cache_dir=str(root / "hf_cache"),
                    **dl_kwargs,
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
            f"Failed to download {spec.portable_zip_path} from {repos}"
        ) from last_err

    if verify_sha256 and spec.portable_zip_sha256:
        actual = sha256_file(zip_local)
        if actual != spec.portable_zip_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {spec.portable_zip_path}: "
                f"expected {spec.portable_zip_sha256}, got {actual}"
            )

    if extract_dir.exists():
        import shutil

        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(zip_local, extract_dir)

    if not kbin_path.is_file():
        candidates = sorted(extract_dir.rglob("*.kbin"))
        if not candidates:
            raise FileNotFoundError(
                f"Extracted archive {spec.portable_zip_path} did not contain {spec.portable_kbin_filename}"
            )
        kbin_path = candidates[0]

    if verify_sha256 and spec.portable_kbin_sha256:
        actual_kbin = sha256_file(kbin_path)
        if actual_kbin != spec.portable_kbin_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {kbin_path.name}: "
                f"expected {spec.portable_kbin_sha256}, got {actual_kbin}"
            )

    marker.write_text(spec.portable_zip_sha256 + "\n", encoding="utf-8")
    return kbin_path
