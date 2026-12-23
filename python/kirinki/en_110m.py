"""Zero-PyTorch Apple Silicon Core ML runner for Kirinki-110M + Kirinki-Edit-14M + Offline ITN v2."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple
import wave

import numpy as np

from .edit_14m import KirinkiEditCoreML
from .itn import format_offline_itn

SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 15.0
MAX_AUDIO_SAMPLES = int(SAMPLE_RATE * MAX_AUDIO_SECONDS)  # 240,000
CHUNK_OVERLAP_SECONDS = 2.0
CHUNK_STEP_SAMPLES = int(SAMPLE_RATE * (MAX_AUDIO_SECONDS - CHUNK_OVERLAP_SECONDS))  # 208,000
FRAME_DURATION_SECONDS = 0.08  # FastConformer 8x subsampling @ 10 ms mel hop
BLANK_ID = 1024
DECODER_HIDDEN = 640
MAX_SYMBOLS_PER_STEP = 10


@dataclass
class TranscriptionResult:
    text: str
    raw_text: str
    raw_itn_text: str
    audio_seconds: float
    asr_ms: float
    edit_ms: float
    itn_ms: float

    @property
    def total_ms(self) -> float:
        return self.asr_ms + self.edit_ms + self.itn_ms

    @property
    def rtfx(self) -> float:
        if self.asr_ms <= 0:
            return 0.0
        return self.audio_seconds / (self.asr_ms / 1000.0)


def load_audio_16k_mono(audio_path: Path) -> np.ndarray:
    """Load WAV/MP3/M4A/FLAC as float32 16 kHz mono PCM in [-1, 1]."""
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                if wf.getframerate() == SAMPLE_RATE and wf.getnchannels() == 1 and wf.getsampwidth() == 2:
                    raw = wf.readframes(wf.getnframes())
                    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except wave.Error:
            pass

    afconvert = shutil.which("afconvert")
    if afconvert:
        with tempfile.TemporaryDirectory() as td:
            tmp_wav = Path(td) / "mono16k.wav"
            subprocess.run(
                [
                    afconvert,
                    "-f", "WAVE",
                    "-d", f"LEI16@{SAMPLE_RATE}",
                    "-c", "1",
                    str(audio_path),
                    str(tmp_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with wave.open(str(tmp_wav), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
                return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        with tempfile.TemporaryDirectory() as td:
            tmp_wav = Path(td) / "mono16k.wav"
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i", str(audio_path),
                    "-ac", "1",
                    "-ar", str(SAMPLE_RATE),
                    "-sample_fmt", "s16",
                    str(tmp_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with wave.open(str(tmp_wav), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
                return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    raise RuntimeError(
        f"Unsupported audio format or sample rate for {audio_path}. "
        "Provide 16 kHz 16-bit mono PCM WAV, or install afconvert (macOS) / ffmpeg."
    )


def _load_vocab(model_dir: Path) -> List[str]:
    for name in ("parakeet_vocab.json", "vocab.json"):
        vp = model_dir / name
        if vp.exists():
            data = json.loads(vp.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x) for x in data]
            if isinstance(data, dict):
                size = max(int(k) for k in data) + 1
                arr = [""] * size
                for k, v in data.items():
                    arr[int(k)] = str(v)
                return arr
    raise FileNotFoundError(f"parakeet_vocab.json not found in {model_dir}")


def _detokenize(vocab: List[str], token_ids: List[int]) -> str:
    pieces = [vocab[tid] for tid in token_ids if 0 <= tid < len(vocab)]
    text = "".join(pieces).replace("\u2581", " ")
    return " ".join(text.split())


def _load_bundle_config(model_dir: Path) -> Dict[str, object]:
    for candidate in (model_dir / "config.json", model_dir.parent / "config.json"):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
    return {}


class Kirinki110MTranscriber:
    """End-to-end Core ML pipeline: Kirinki-110M ASR + Kirinki-Edit-14M + Offline ITN v2."""

    def __init__(
        self,
        model_dir: Path,
        *,
        compute_units: str = "cpu_and_ne",
        load_edit: bool = True,
        delete_threshold: Optional[float] = None,
    ) -> None:
        import coremltools as ct

        self.model_dir = Path(model_dir)
        self.config = _load_bundle_config(self.model_dir)
        cu_map = {
            "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
            "cpu_only": ct.ComputeUnit.CPU_ONLY,
            "all": ct.ComputeUnit.ALL,
        }
        if compute_units not in cu_map:
            raise ValueError(f"compute_units must be one of {list(cu_map)}")
        cu = cu_map[compute_units]

        if delete_threshold is None:
            edit_cfg = self.config.get("edit")
            if isinstance(edit_cfg, dict) and "default_delete_threshold" in edit_cfg:
                delete_threshold = float(edit_cfg["default_delete_threshold"])

        self.vocab = _load_vocab(self.model_dir)
        self.preprocessor = ct.models.CompiledMLModel(
            str(self.model_dir / "Preprocessor.mlmodelc"), compute_units=cu
        )
        self.decoder = ct.models.CompiledMLModel(
            str(self.model_dir / "Decoder.mlmodelc"), compute_units=cu
        )
        self.joint = ct.models.CompiledMLModel(
            str(self.model_dir / "JointDecision.mlmodelc"), compute_units=cu
        )

        self.editor: Optional[KirinkiEditCoreML] = None
        if load_edit and (self.model_dir / "KirinkiEdit.mlmodelc").exists():
            self.editor = KirinkiEditCoreML(
                self.model_dir,
                compute_units=compute_units,
                delete_threshold=delete_threshold,
            )

    def _decode_chunk(self, chunk: np.ndarray, chunk_start_sec: float) -> List[Tuple[int, float]]:
        n = min(len(chunk), MAX_AUDIO_SAMPLES)
        padded = np.zeros((1, MAX_AUDIO_SAMPLES), dtype=np.float32)
        padded[0, :n] = chunk[:n]
        audio_len = np.array([n], dtype=np.int32)

        pre_out = self.preprocessor.predict({"audio_signal": padded, "audio_length": audio_len})
        enc = np.asarray(pre_out["encoder"], dtype=np.float32)
        enc_len = int(np.asarray(pre_out["encoder_length"]).reshape(-1)[0])
        enc_len = min(enc_len, enc.shape[2])

        h = np.zeros((1, 1, DECODER_HIDDEN), dtype=np.float32)
        c = np.zeros((1, 1, DECODER_HIDDEN), dtype=np.float32)
        dec_out = self.decoder.predict(
            {
                "targets": np.array([[BLANK_ID]], dtype=np.int32),
                "target_length": np.array([1], dtype=np.int32),
                "h_in": h,
                "c_in": c,
            }
        )
        dec_step = np.asarray(dec_out["decoder"], dtype=np.float32)
        h_state = np.zeros((1, 1, DECODER_HIDDEN), dtype=np.float32)
        c_state = np.zeros((1, 1, DECODER_HIDDEN), dtype=np.float32)

        tokens: List[Tuple[int, float]] = []
        t = 0
        emitted_at_t = 0
        while t < enc_len:
            j_out = self.joint.predict(
                {
                    "encoder_step": enc[:, :, t : t + 1],
                    "decoder_step": dec_step,
                }
            )
            tok = int(np.asarray(j_out["token_id"]).reshape(-1)[0])
            dur = int(np.asarray(j_out["duration"]).reshape(-1)[0])
            if tok == BLANK_ID:
                t += max(1, dur)
                emitted_at_t = 0
            else:
                tokens.append((tok, chunk_start_sec + t * FRAME_DURATION_SECONDS))
                dec_out = self.decoder.predict(
                    {
                        "targets": np.array([[tok]], dtype=np.int32),
                        "target_length": np.array([1], dtype=np.int32),
                        "h_in": h_state,
                        "c_in": c_state,
                    }
                )
                dec_step = np.asarray(dec_out["decoder"], dtype=np.float32)
                h_state = np.asarray(dec_out["h_out"], dtype=np.float32)
                c_state = np.asarray(dec_out["c_out"], dtype=np.float32)
                if dur > 0:
                    t += dur
                    emitted_at_t = 0
                else:
                    emitted_at_t += 1
                    if emitted_at_t >= MAX_SYMBOLS_PER_STEP:
                        t += 1
                        emitted_at_t = 0
        return tokens

    def transcribe_samples(
        self,
        samples: np.ndarray,
        *,
        clean: bool = True,
        itn: bool = True,
        delete_threshold: Optional[float] = None,
    ) -> TranscriptionResult:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        audio_sec = len(samples) / float(SAMPLE_RATE)
        if len(samples) == 0:
            return TranscriptionResult("", "", "", 0.0, 0.0, 0.0, 0.0)

        t0 = time.perf_counter()
        if len(samples) <= MAX_AUDIO_SAMPLES:
            all_tokens = [tid for tid, _ in self._decode_chunk(samples, 0.0)]
        else:
            starts: List[int] = []
            pos = 0
            while pos < len(samples):
                starts.append(pos)
                if pos + MAX_AUDIO_SAMPLES >= len(samples):
                    break
                pos += CHUNK_STEP_SAMPLES

            all_tokens = []
            half_overlap = CHUNK_OVERLAP_SECONDS * 0.5
            for idx, start_sample in enumerate(starts):
                end_sample = min(start_sample + MAX_AUDIO_SAMPLES, len(samples))
                chunk_start = start_sample / float(SAMPLE_RATE)
                chunk_end = end_sample / float(SAMPLE_RATE)
                chunk_tokens = self._decode_chunk(samples[start_sample:end_sample], chunk_start)
                lo = (chunk_start + half_overlap) if idx > 0 else -1.0
                hi = (chunk_end - half_overlap) if idx + 1 < len(starts) else float("inf")
                for tid, ts in chunk_tokens:
                    if lo <= ts < hi:
                        all_tokens.append(tid)

        raw_text = _detokenize(self.vocab, all_tokens)
        asr_ms = (time.perf_counter() - t0) * 1000.0

        t_itn = time.perf_counter()
        raw_itn_text = format_offline_itn(raw_text) if itn else raw_text
        itn_ms = (time.perf_counter() - t_itn) * 1000.0

        edit_ms = 0.0
        final_text = raw_itn_text
        if clean and self.editor is not None and raw_text:
            edited, edit_ms = self.editor.edit(
                raw_text,
                apply_itn=itn,
                delete_threshold=delete_threshold,
            )
            final_text = edited

        return TranscriptionResult(
            text=final_text,
            raw_text=raw_text,
            raw_itn_text=raw_itn_text,
            audio_seconds=audio_sec,
            asr_ms=asr_ms,
            edit_ms=edit_ms,
            itn_ms=itn_ms,
        )

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        clean: bool = True,
        itn: bool = True,
        delete_threshold: Optional[float] = None,
    ) -> TranscriptionResult:
        samples = load_audio_16k_mono(audio_path)
        return self.transcribe_samples(
            samples,
            clean=clean,
            itn=itn,
            delete_threshold=delete_threshold,
        )


# Backwards-compatible alias matching standalone HF script
KirinkiCoreMLTranscriber = Kirinki110MTranscriber
