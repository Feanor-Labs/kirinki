"""Kirinki: Sub-140 MB on-device ASR & disfluency-cleaning SDK by Feanor Labs."""
from __future__ import annotations

from .itn import format_offline_itn
from .registry import (
    CORE12_LANGUAGES,
    MODELS,
    ModelSpec,
    default_cache_dir,
    download_coreml_bundle,
    download_portable_bundle,
    get_model_spec,
)

__version__ = "0.2.0"

__all__ = [
    "CORE12_LANGUAGES",
    "MODELS",
    "ModelSpec",
    "__version__",
    "default_cache_dir",
    "download_coreml_bundle",
    "download_portable_bundle",
    "format_offline_itn",
    "get_model_spec",
]
