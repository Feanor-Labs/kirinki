"""Cross-platform PyTorch / Hugging Face Transformers runner for Kirinki-Global."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional

from .en_110m import load_audio_16k_mono
from .registry import CORE12_LANGUAGES


@dataclass
class GlobalTransformersResult:
    text: str
    language: str
    mode: str
    audio_seconds: float
    total_ms: float

    @property
    def rtfx(self) -> float:
        if self.total_ms <= 0:
            return 0.0
        return self.audio_seconds / (self.total_ms / 1000.0)


class KirinkiGlobalTransformersTranscriber:
    """Run Kirinki-Global (`model.safetensors`, FP16 LUT-centroid-exact) via `transformers >= 5.27.0`."""

    def __init__(
        self,
        model_id: str = "FeanorLabs/Kirinki-Global",
        *,
        device: Optional[str] = None,
        dtype: Optional[object] = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.dtype = dtype if dtype is not None else (torch.float16 if device != "cpu" else torch.float32)

        try:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = (
                AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=self.dtype)
                .to(self.device)
                .eval()
            )
            self.model_id = model_id
        except Exception:
            if model_id == "FeanorLabs/Kirinki-Global":
                fallback = "mgrev/Kirinki-Global"
                self.processor = AutoProcessor.from_pretrained(fallback)
                self.model = (
                    AutoModelForSpeechSeq2Seq.from_pretrained(fallback, dtype=self.dtype)
                    .to(self.device)
                    .eval()
                )
                self.model_id = fallback
            else:
                raise

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: Optional[str] = None,
        mode: str = "verbatim",
        max_new_tokens: int = 256,
    ) -> GlobalTransformersResult:
        import torch

        if language is not None and language not in CORE12_LANGUAGES:
            raise ValueError(
                f"Unsupported language {language!r}. Supported core12 languages: {', '.join(CORE12_LANGUAGES)} (or None for auto_lid)."
            )
        if mode not in ("verbatim", "clean"):
            raise ValueError("mode must be 'verbatim' or 'clean'")

        samples = load_audio_16k_mono(audio_path)
        audio_sec = len(samples) / 16_000.0
        t0 = time.perf_counter()

        inputs = self.processor.apply_transcription_request(
            audio=samples,
            language=language,
            transcript_mode=mode,
            sampling_rate=16_000,
            return_tensors="pt",
        )
        input_features = inputs["input_features"].to(self.device, dtype=self.dtype)
        attention_mask = inputs["attention_mask"].to(self.device)
        decoder_input_ids = inputs["decoder_input_ids"].to(self.device)

        with torch.inference_mode():
            pred_ids = self.model.generate(
                input_features=input_features,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        text = self.processor.decode(
            pred_ids,
            skip_special_tokens=True,
            audio_chunk_index=inputs.get("audio_chunk_index"),
        )
        if isinstance(text, list):
            text = " ".join(str(x) for x in text).strip()
        total_ms = (time.perf_counter() - t0) * 1000.0

        return GlobalTransformersResult(
            text=str(text).strip(),
            language=language or "auto",
            mode=mode,
            audio_seconds=audio_sec,
            total_ms=total_ms,
        )
