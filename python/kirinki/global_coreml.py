"""Zero-PyTorch Apple Silicon Core ML runner for Kirinki-Global (12 languages + <|verbatim|>/<|clean|>).

Implements:
  - Pure-NumPy exact 16 kHz Slaney 128-mel STFT frontend (matching `ExactCohereFeatureExtractor`)
  - Install-time KEBD v1 tied-embedding reconstruction (`embed_lut3_recipe.json` -> `embed_lut3.bin`)
  - Read-only `MAP_SHARED` `mmap` 3-bit/4-bit `pgc16` embedding lookup (zero dirty Jetsam pages)
  - SentencePiece + `<0xXX>` byte-fallback decoder (`tokenizer.json`)
  - Script-aware CJK char-level & Latin/EU word-level overlap stitcher for long-form audio
  - Both 15 s main-app (`.cpuAndNeuralEngine`) and 5 s resident keyboard (`.cpuOnly`) execution
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct
import time
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .en_110m import load_audio_16k_mono
from .registry import CORE12_LANGUAGES

SAMPLE_RATE = 16_000
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
N_MELS = 128
PREEMPHASIS = 0.97
LOG_ZERO_GUARD = 2.0 ** -24
NORM_EPS = 1e-5

DECODER_START_ID = 13764
EOS_ID = 3
CACHE_LEN = 352
MAX_ENC_FRAMES = 188  # 15 s window (1501 mel frames -> 188 encoder frames after 8x subsampling)

LANG_TOKEN_IDS: Dict[str, int] = {
    "ar": 28,
    "de": 76,
    "el": 77,
    "en": 62,
    "es": 169,
    "fr": 69,
    "it": 97,
    "ja": 98,
    "ko": 110,
    "nl": 60,
    "pl": 148,
    "pt": 149,
    "vi": 194,
    "zh": 50,
    "auto": 21,
}
MODE_TOKEN_IDS: Dict[str, int] = {"verbatim": 221, "clean": 222}

KEBD_MAGIC = 0x4442454B  # "KEBD" little-endian
KEBD_VERSION = 1


def mel_frames_for_seconds(window_s: float) -> int:
    return int(round(window_s * 100.0)) + 1


def enc_frames_for_mel(t_mel: int, subsampling_steps: int = 3) -> int:
    t = t_mel
    for _ in range(subsampling_steps):
        t = (t - 1) // 2 + 1
    return t


def make_prompt_ids(language: Optional[str], mode: str = "verbatim") -> List[int]:
    if mode not in MODE_TOKEN_IDS:
        raise ValueError(f"mode must be 'verbatim' or 'clean', got {mode!r}")
    if language is None or language == "auto":
        lang_id = LANG_TOKEN_IDS["auto"]
    else:
        if language not in LANG_TOKEN_IDS:
            raise ValueError(
                f"Unsupported language {language!r}. Core12 languages: {', '.join(CORE12_LANGUAGES)}"
            )
        lang_id = LANG_TOKEN_IDS[language]
    return [DECODER_START_ID, 7, 4, 5, MODE_TOKEN_IDS[mode], lang_id]


def detect_repeat_loop(token_ids: Sequence[int]) -> bool:
    """Guard against degenerate 4-gram repetition (5 consecutive identical 4-grams)."""
    n = len(token_ids)
    if n < 20:
        return False
    tail = token_ids[n - 4 : n]
    consecutive = 1
    idx = n - 8
    while idx >= 0:
        if list(token_ids[idx : idx + 4]) == list(tail):
            consecutive += 1
            if consecutive >= 5:
                return True
            idx -= 4
        else:
            break
    return False


# ---------------------------------------------------------------------------
# Analytical Slaney 128-Mel Filterbank & Pure-NumPy Feature Frontend
# ---------------------------------------------------------------------------


def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp  # 15.0
    logstep = math.log(6.4) / 27.0
    freqs = np.asarray(freqs, dtype=np.float64)
    return np.where(
        freqs >= min_log_hz,
        min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep,
        freqs / f_sp,
    )


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp  # 15.0
    logstep = math.log(6.4) / 27.0
    mels = np.asarray(mels, dtype=np.float64)
    return np.where(
        mels >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels - min_log_mel)),
        f_sp * mels,
    )


def build_slaney_mel_filterbank(
    num_frequency_bins: int = N_FFT // 2 + 1,
    num_mel_filters: int = N_MELS,
    min_frequency: float = 0.0,
    max_frequency: float = SAMPLE_RATE / 2.0,
    sampling_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Construct exact Slaney-scaled, Slaney-area-normalized mel filterbank [n_mels, n_freq_bins]."""
    fft_freqs = np.linspace(0.0, sampling_rate / 2.0, num_frequency_bins, dtype=np.float64)
    mel_min = float(_hz_to_mel_slaney(np.array([min_frequency]))[0])
    mel_max = float(_hz_to_mel_slaney(np.array([max_frequency]))[0])
    mel_edges = np.linspace(mel_min, mel_max, num_mel_filters + 2, dtype=np.float64)
    hz_edges = _mel_to_hz_slaney(mel_edges)

    f_diff = np.diff(hz_edges)
    slopes = np.expand_dims(hz_edges, 0) - np.expand_dims(fft_freqs, 1)  # [n_bins, n_mels + 2]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))  # [n_bins, n_mels]

    enorm = 2.0 / (hz_edges[2 : num_mel_filters + 2] - hz_edges[:num_mel_filters])
    fb *= enorm[None, :]
    return np.ascontiguousarray(fb.T.astype(np.float32))  # [128, 257]


class SlaneyMelFrontend:
    """Pure-NumPy 16 kHz Slaney 128-mel STFT frontend matching `ExactCohereFeatureExtractor`."""

    def __init__(self) -> None:
        self.mel_filters = build_slaney_mel_filterbank()  # [128, 257]
        # Periodic=False symmetric Hann window of length 400 centered in 512-sample FFT frame
        n = np.arange(WIN_LENGTH, dtype=np.float64)
        hann = (0.5 * (1.0 - np.cos(2.0 * math.pi * n / (WIN_LENGTH - 1)))).astype(np.float32)
        self.padded_window = np.zeros(N_FFT, dtype=np.float32)
        win_pad = (N_FFT - WIN_LENGTH) // 2  # 56
        self.padded_window[win_pad : win_pad + WIN_LENGTH] = hann

    def extract(self, samples: np.ndarray) -> Tuple[np.ndarray, int]:
        """Return (features [T_mel, 128] float32, feat_len int)."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        valid_samples = x.shape[0]
        if valid_samples == 0:
            return np.zeros((1, N_MELS), dtype=np.float32), 0

        preemph = np.empty_like(x)
        preemph[0] = x[0]
        if valid_samples > 1:
            preemph[1:] = x[1:] - PREEMPHASIS * x[:-1]

        pad = N_FFT // 2  # 256
        padded = np.pad(preemph, (pad, pad), mode="constant", constant_values=0.0)
        t_mel = 1 + (padded.shape[0] - N_FFT) // HOP_LENGTH
        feat_len = min(t_mel, valid_samples // HOP_LENGTH)

        # Zero-copy strided frame view: [T_mel, N_FFT]
        stride = padded.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(t_mel, N_FFT),
            strides=(HOP_LENGTH * stride, stride),
        )
        windowed = frames * self.padded_window[None, :]
        spec = np.fft.rfft(windowed, n=N_FFT, axis=1)
        power = (spec.real.astype(np.float32) ** 2) + (spec.imag.astype(np.float32) ** 2)  # [T_mel, 257]

        mel = np.log(power @ self.mel_filters.T + LOG_ZERO_GUARD).astype(np.float32)  # [T_mel, 128]
        out = np.zeros_like(mel)
        if feat_len > 0:
            valid = mel[:feat_len].astype(np.float64)
            mean = valid.sum(axis=0, keepdims=True) / max(feat_len, 1)
            var = ((valid - mean) ** 2).sum(axis=0, keepdims=True) / max(feat_len - 1, 1)
            std = np.sqrt(var)
            out[:feat_len] = ((valid - mean) / (std + NORM_EPS)).astype(np.float32)
        return out, feat_len


# ---------------------------------------------------------------------------
# KEBD v1 Install-Time Tied-Embedding Reconstruction & Read-Only mmap Lookup
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reconstruct_kebd_embedding(
    bundle_dir: Path,
    *,
    dst_path: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Reconstruct `embed_lut3.bin` from `CohereDecoderStep.mlmodelc/weights/weight.bin` via `embed_lut3_recipe.json`."""
    bundle_dir = Path(bundle_dir)
    out_path = Path(dst_path) if dst_path is not None else (bundle_dir / "embed_lut3.bin")
    recipe_path = bundle_dir / "embed_lut3_recipe.json"
    if not recipe_path.is_file():
        if out_path.is_file():
            return out_path
        raise FileNotFoundError(f"Missing embed_lut3_recipe.json in {bundle_dir}")

    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    expected_emb_sha = str(recipe["embedding_sha256"])

    if not force and out_path.is_file() and _sha256_file(out_path) == expected_emb_sha:
        return out_path

    weight_path = bundle_dir / str(recipe["decoder_path"])
    if not weight_path.is_file():
        raise FileNotFoundError(f"Missing decoder weights for KEBD rebuild: {weight_path}")

    actual_dec_sha = _sha256_file(weight_path)
    if actual_dec_sha != str(recipe["decoder_sha256"]):
        raise ValueError(
            f"Decoder weight.bin SHA-256 mismatch: expected {recipe['decoder_sha256']}, got {actual_dec_sha}"
        )

    header_bytes = bytes.fromhex(str(recipe["header_hex"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    h = hashlib.sha256()
    with weight_path.open("rb") as src, tmp_path.open("wb") as dst:
        dst.write(header_bytes)
        h.update(header_bytes)
        for rng in recipe["ranges"]:
            src.seek(int(rng["offset"]))
            rem = int(rng["length"])
            while rem > 0:
                chunk = src.read(min(rem, 1 << 20))
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading {rng['part']} from {weight_path}")
                dst.write(chunk)
                h.update(chunk)
                rem -= len(chunk)

    actual_emb_sha = h.hexdigest()
    if actual_emb_sha != expected_emb_sha:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Reconstructed embed_lut3.bin SHA-256 mismatch: expected {expected_emb_sha}, got {actual_emb_sha}"
        )

    tmp_path.replace(out_path)
    return out_path


class MmapKebdEmbedding:
    """Read-only `mmap` dequantizer for KEBD v1 (`lut3` / `lut4` per-grouped-channel `pgc16`)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh = self.path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        magic, ver, self.vocab, self.dim, self.nbits, self.group_size, self.num_groups, lut_off = struct.unpack_from(
            "<8I", self._mm, 0
        )
        if magic != KEBD_MAGIC or ver != KEBD_VERSION:
            self.close()
            raise ValueError(f"Invalid KEBD header in {self.path}: magic={magic:#x}, ver={ver}")
        if self.nbits not in (3, 4):
            self.close()
            raise ValueError(f"Unsupported KEBD bit-width: {self.nbits}")
        k = 1 << self.nbits
        lut_bytes = self.num_groups * k * 2
        self.lut = np.frombuffer(
            self._mm, dtype=np.float16, count=self.num_groups * k, offset=lut_off
        ).reshape(self.num_groups, k)
        self.idx_off = lut_off + lut_bytes
        self.row_stride = (self.dim // 2) if self.nbits == 4 else (self.dim * 3 // 8)

    def lookup_row(self, token_id: int) -> np.ndarray:
        tok = int(token_id) % self.vocab
        group = tok // self.group_size
        raw = np.frombuffer(
            self._mm,
            dtype=np.uint8,
            count=self.row_stride,
            offset=self.idx_off + tok * self.row_stride,
        )
        if self.nbits == 4:
            ids = np.empty(self.dim, dtype=np.uint8)
            ids[0::2] = raw & 0x0F
            ids[1::2] = raw >> 4
        else:
            b = raw.reshape(-1, 3).astype(np.uint32)
            w = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            ids = np.empty((b.shape[0], 8), dtype=np.uint8)
            for bit_idx in range(8):
                ids[:, bit_idx] = (w >> (3 * bit_idx)) & 7
            ids = ids.reshape(-1)
        return self.lut[group][ids].reshape(1, self.dim)  # float16 [1, 1024]

    def close(self) -> None:
        if getattr(self, "lut", None) is not None:
            self.lut = None  # type: ignore[assignment]
            gc.collect()
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                gc.collect()
                self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None  # type: ignore[assignment]

    def __enter__(self) -> "MmapKebdEmbedding":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Exact Cohere SentencePiece + Byte-Fallback Decoder
# ---------------------------------------------------------------------------


class CohereTokenizerDecoder:
    """Zero-dependency SentencePiece decoder for Kirinki-Global `tokenizer.json`."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        obj = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
        vocab = obj["model"]["vocab"]
        max_id = max(int(v) for v in vocab.values()) if vocab else 16383
        table = [""] * (max_id + 1)
        for piece, idx in vocab.items():
            if 0 <= int(idx) < len(table):
                table[int(idx)] = str(piece)

        specials = set()
        for item in obj.get("added_tokens", []):
            tid = item.get("id")
            if isinstance(tid, int):
                if isinstance(item.get("content"), str) and 0 <= tid < len(table):
                    table[tid] = item["content"]
                if item.get("special") is True:
                    specials.add(tid)

        self.id_to_piece = table
        self.special_ids = specials

    def decode(self, token_ids: Sequence[int]) -> str:
        buf = bytearray()
        for tid in token_ids:
            if tid in self.special_ids or tid < 0 or tid >= len(self.id_to_piece):
                continue
            piece = self.id_to_piece[tid]
            if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                try:
                    buf.append(int(piece[3:5], 16))
                    continue
                except ValueError:
                    pass
            buf.extend(piece.replace("\u2581", " ").encode("utf-8"))
        text = buf.decode("utf-8", errors="replace")
        if text.startswith(" "):
            text = text[1:]
        return text.strip()


# ---------------------------------------------------------------------------
# Script-Aware Overlap Stitcher (CJK Char-Level + Latin/EU Word-Level)
# ---------------------------------------------------------------------------


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0xF900 <= cp <= 0xFAFF
    )


def is_cjk_text(text: str, language_hint: Optional[str] = None) -> bool:
    if language_hint in ("zh", "ja"):
        return True
    total = 0
    cjk = 0
    for ch in text:
        if ch.isspace() or unicodedata.category(ch).startswith("P"):
            continue
        total += 1
        if _is_cjk_char(ch):
            cjk += 1
    return total > 0 and (cjk * 4 >= total)


def _norm_word(word: str) -> str:
    t = word.lower()
    while t and unicodedata.category(t[0])[0] in ("P", "S"):
        t = t[1:]
    while t and unicodedata.category(t[-1])[0] in ("P", "S"):
        t = t[:-1]
    for apo in ("'", "\u2019"):
        pos = t.find(apo)
        if 1 <= pos <= 2 and pos + 1 < len(t):
            t = t[pos + 1 :]
            break
    return t


def _is_cjk_ignore(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch)[0] in ("P", "S")


def merge_overlap_cjk(accumulated: str, next_text: str) -> str:
    a = accumulated.strip()
    b = next_text.strip()
    if not a:
        return b
    if not b:
        return a

    a_norm = [(ch.lower(), idx) for idx, ch in enumerate(a) if not _is_cjk_ignore(ch)]
    b_norm = [(ch.lower(), idx) for idx, ch in enumerate(b) if not _is_cjk_ignore(ch)]
    na, nb = len(a_norm), len(b_norm)
    if na == 0:
        return b
    if nb == 0:
        return a

    best_score = -1
    best_t_drop = 0
    best_h_drop = 0
    best_k = 0
    for t_drop in range(min(3, na) + 1):
        a_avail = na - t_drop
        if a_avail < 2:
            continue
        for h_drop in range(min(3, nb) + 1):
            b_avail = nb - h_drop
            if b_avail < 2:
                continue
            max_k = min(20, a_avail, b_avail)
            for k in range(max_k, 1, -1):
                max_allowed = 1 if k >= 6 else 0
                mismatches = 0
                for j in range(k):
                    if a_norm[a_avail - k + j][0] != b_norm[h_drop + j][0]:
                        mismatches += 1
                        if mismatches > max_allowed:
                            break
                if mismatches <= max_allowed:
                    if k == 2 and (t_drop + h_drop) > 2:
                        continue
                    score = k * 10 - (t_drop + h_drop) * 2 - mismatches * 6
                    if score > best_score:
                        best_score = score
                        best_t_drop = t_drop
                        best_h_drop = h_drop
                        best_k = k
                    break

    if best_score > 0 and best_k >= 2:
        a_end_orig = a_norm[na - best_t_drop - 1][1]
        prefix = a[: a_end_orig + 1]
        b_next_norm_idx = best_h_drop + best_k
        if b_next_norm_idx >= nb:
            return prefix
        b_start_orig = b_norm[b_next_norm_idx][1]
        return prefix + b[b_start_orig:]
    return a + b


def merge_overlap_words(accumulated: str, next_text: str) -> str:
    a = accumulated.strip()
    b = next_text.strip()
    if not a:
        return b
    if not b:
        return a

    a_words = a.split()
    b_words = b.split()
    a_norm = [_norm_word(w) for w in a_words]
    b_norm = [_norm_word(w) for w in b_words]
    na, nb = len(a_words), len(b_words)

    best_score = -1
    best_t_drop = 0
    best_h_drop = 0
    best_k = 0
    for t_drop in range(min(2, na) + 1):
        a_avail = na - t_drop
        if a_avail < 1:
            continue
        for h_drop in range(min(2, nb) + 1):
            b_avail = nb - h_drop
            if b_avail < 1:
                continue
            max_k = min(12, a_avail, b_avail)
            for k in range(max_k, 0, -1):
                if k == 1:
                    if t_drop != 0 or h_drop != 0 or len(a_norm[a_avail - 1]) < 3:
                        continue
                if all(a_norm[a_avail - k + j] and a_norm[a_avail - k + j] == b_norm[h_drop + j] for j in range(k)):
                    score = k * 10 - (t_drop + h_drop) * 2
                    if score > best_score:
                        best_score = score
                        best_t_drop = t_drop
                        best_h_drop = h_drop
                        best_k = k
                    break

    if best_score > 0 and best_k >= 1:
        left = a_words[: na - best_t_drop]
        right_start = best_h_drop + best_k
        right = b_words[right_start:] if right_start < nb else []
        return " ".join(left + right)
    return a + " " + b


def merge_overlap(accumulated: str, next_text: str, language_hint: Optional[str] = None) -> str:
    if is_cjk_text(accumulated + next_text, language_hint=language_hint):
        return merge_overlap_cjk(accumulated, next_text)
    return merge_overlap_words(accumulated, next_text)


def slice_chunks(samples: np.ndarray, window_sec: float, overlap_sec: float) -> List[np.ndarray]:
    win_n = int(round(window_sec * SAMPLE_RATE))
    stride_n = max(1, int(round((window_sec - overlap_sec) * SAMPLE_RATE)))
    if len(samples) <= win_n:
        return [samples]
    chunks: List[np.ndarray] = []
    start = 0
    min_tail = int(0.35 * SAMPLE_RATE)
    while start < len(samples):
        end = min(len(samples), start + win_n)
        chunks.append(samples[start:end])
        if end >= len(samples):
            break
        start += stride_n
        if len(samples) - start < min_tail:
            break
    return chunks


# ---------------------------------------------------------------------------
# Full Core ML Kirinki-Global Transcriber
# ---------------------------------------------------------------------------


@dataclass
class GlobalCoreMLResult:
    text: str
    language: str
    mode: str
    audio_seconds: float
    mel_ms: float
    encoder_ms: float
    decoder_ms: float
    total_ms: float
    num_chunks: int
    token_ids: List[int]

    @property
    def rtfx(self) -> float:
        if self.total_ms <= 0:
            return 0.0
        return self.audio_seconds / (self.total_ms / 1000.0)


class KirinkiGlobalCoreMLTranscriber:
    """Zero-PyTorch Core ML runner for Kirinki-Global (Apple Silicon macOS)."""

    def __init__(
        self,
        bundle_dir: Path,
        *,
        compute_units: str = "cpu_and_ne",
        keyboard_mode: bool = False,
    ) -> None:
        import coremltools as ct

        self.bundle_dir = Path(bundle_dir)
        self.keyboard_mode = bool(keyboard_mode)

        cu_map = {
            "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
            "cpu_only": ct.ComputeUnit.CPU_ONLY,
            "all": ct.ComputeUnit.ALL,
        }
        if compute_units not in cu_map:
            raise ValueError(f"compute_units must be one of {list(cu_map)}")
        cu = ct.ComputeUnit.CPU_ONLY if self.keyboard_mode else cu_map[compute_units]

        embed_bin = reconstruct_kebd_embedding(self.bundle_dir)
        self.embed = MmapKebdEmbedding(embed_bin)
        self.mel = SlaneyMelFrontend()
        self.tokenizer = CohereTokenizerDecoder(self.bundle_dir / "tokenizer.json")
        self.enc1 = ct.models.CompiledMLModel(
            str(self.bundle_dir / "CohereEncoder1.mlmodelc"), compute_units=cu
        )
        self.enc2 = ct.models.CompiledMLModel(
            str(self.bundle_dir / "CohereEncoder2.mlmodelc"), compute_units=cu
        )
        self.dec = ct.models.CompiledMLModel(
            str(self.bundle_dir / "CohereDecoderStep.mlmodelc"), compute_units=cu
        )

    def close(self) -> None:
        if getattr(self, "embed", None) is not None:
            self.embed.close()

    def __enter__(self) -> "KirinkiGlobalCoreMLTranscriber":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _decode_chunk(
        self,
        chunk: np.ndarray,
        *,
        language: Optional[str],
        mode: str,
        force_5s: bool,
    ) -> Tuple[str, List[int], float, float, float]:
        t0 = time.perf_counter()
        feats, feat_len = self.mel.extract(chunk)
        t_mel = feats.shape[0]
        use_5s = force_5s or (t_mel <= 501)
        tm_win = 501 if use_5s else 1501
        te_win = 63 if use_5s else 188

        f_pad = np.zeros((1, tm_win, N_MELS), dtype=np.float32)
        m_pad = np.zeros((1, tm_win), dtype=np.float32)
        t_use = min(t_mel, tm_win)
        f_pad[0, :t_use] = feats[:t_use]
        valid_mel = min(feat_len, tm_win)
        m_pad[0, :valid_mel] = 1.0
        valid_enc = min(enc_frames_for_mel(valid_mel), te_win) if valid_mel > 0 else 0
        emask_win = np.zeros((1, te_win), dtype=np.float32)
        emask_win[0, :valid_enc] = 1.0
        mel_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        h1 = self.enc1.predict({"features": f_pad, "feature_mask": m_pad})["hidden_out"]
        e2 = self.enc2.predict({"hidden_in": h1, "frame_mask": emask_win})
        enc_ms = (time.perf_counter() - t1) * 1000.0

        ck = np.zeros((4, 8, 128, MAX_ENC_FRAMES), dtype=np.float16)
        cv = np.zeros((4, 8, MAX_ENC_FRAMES, 128), dtype=np.float16)
        cmask = np.zeros((1, MAX_ENC_FRAMES), dtype=np.float32)
        ck[:, :, :, :te_win] = e2["cross_keys"]
        cv[:, :, :te_win, :] = e2["cross_values"]
        cmask[0, : min(valid_enc, MAX_ENC_FRAMES)] = 1.0

        sk = np.zeros((4, 4, CACHE_LEN, 128), dtype=np.float16)
        sv = np.zeros((4, 4, CACHE_LEN, 128), dtype=np.float16)

        prompt_ids = make_prompt_ids(language, mode)
        t2 = time.perf_counter()
        pos = 0
        next_tok = EOS_ID
        for tid in prompt_ids:
            emb_row = self.embed.lookup_row(tid)
            res = self.dec.predict(
                {
                    "token_embedding": emb_row,
                    "position": np.array([pos], dtype=np.int32),
                    "self_keys": sk,
                    "self_values": sv,
                    "cross_keys": ck,
                    "cross_values": cv,
                    "cross_mask": cmask,
                }
            )
            sk[:, :, pos : pos + 1, :] = res["new_keys"]
            sv[:, :, pos : pos + 1, :] = res["new_values"]
            pos += 1
            next_tok = int(np.argmax(res["logits"][0]))

        generated: List[int] = []
        while next_tok != EOS_ID and pos < CACHE_LEN:
            generated.append(next_tok)
            if detect_repeat_loop(generated):
                break
            emb_row = self.embed.lookup_row(next_tok)
            res = self.dec.predict(
                {
                    "token_embedding": emb_row,
                    "position": np.array([pos], dtype=np.int32),
                    "self_keys": sk,
                    "self_values": sv,
                    "cross_keys": ck,
                    "cross_values": cv,
                    "cross_mask": cmask,
                }
            )
            sk[:, :, pos : pos + 1, :] = res["new_keys"]
            sv[:, :, pos : pos + 1, :] = res["new_values"]
            pos += 1
            next_tok = int(np.argmax(res["logits"][0]))
        dec_ms = (time.perf_counter() - t2) * 1000.0
        return self.tokenizer.decode(generated), generated, mel_ms, enc_ms, dec_ms

    def transcribe_samples(
        self,
        samples: np.ndarray,
        *,
        language: Optional[str] = None,
        mode: str = "clean",
    ) -> GlobalCoreMLResult:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        audio_sec = len(samples) / float(SAMPLE_RATE)
        if len(samples) == 0:
            return GlobalCoreMLResult("", language or "auto", mode, 0.0, 0.0, 0.0, 0.0, 0.0, 0, [])

        win_s = 5.0 if self.keyboard_mode else 15.0
        ov_s = 1.0 if self.keyboard_mode else 2.0
        chunks = slice_chunks(samples, window_sec=win_s, overlap_sec=ov_s)

        acc = ""
        all_ids: List[int] = []
        mel_ms = 0.0
        enc_ms = 0.0
        dec_ms = 0.0
        for ch in chunks:
            text, tids, m_ms, e_ms, d_ms = self._decode_chunk(
                ch,
                language=language,
                mode=mode,
                force_5s=self.keyboard_mode,
            )
            acc = merge_overlap(acc, text, language_hint=language)
            all_ids.extend(tids)
            mel_ms += m_ms
            enc_ms += e_ms
            dec_ms += d_ms

        return GlobalCoreMLResult(
            text=acc,
            language=language or "auto",
            mode=mode,
            audio_seconds=audio_sec,
            mel_ms=mel_ms,
            encoder_ms=enc_ms,
            decoder_ms=dec_ms,
            total_ms=mel_ms + enc_ms + dec_ms,
            num_chunks=len(chunks),
            token_ids=all_ids,
        )

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: Optional[str] = None,
        mode: str = "clean",
    ) -> GlobalCoreMLResult:
        samples = load_audio_16k_mono(audio_path)
        return self.transcribe_samples(samples, language=language, mode=mode)
