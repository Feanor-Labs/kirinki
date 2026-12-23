"""Zero-PyTorch Apple Silicon Core ML runner for Kirinki-Edit-14M (`KirinkiEdit.mlmodelc`)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .itn import format_offline_itn

PAD_ID = 0
UNK_ID = 100
CLS_ID = 101
SEP_ID = 102
LABEL_DELETE = 0
LABEL_KEEP_IDENTITY = 1
NUM_EDIT_LABELS = 16

_CASE_MODES = ("as_is", "cap", "lower")
_PUNCT_MODES = ("orig", "", ",", ".", "?")
_REPAIR_START_RE = re.compile(
    r"^(?:sorry|actually|wait|no|i\s+mean|well|make\s+that|scratch\s+that|never\s+mind|rather|oops)\b",
    re.IGNORECASE,
)


def _is_bert_punct(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _basic_tokenize_word(word: str) -> List[str]:
    decomposed = unicodedata.normalize("NFD", word.lower())
    tokens: List[str] = []
    buf: List[str] = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat == "Mn":
            continue
        cp = ord(ch)
        if cp == 0 or cp == 0xFFFD or cat.startswith("C") or ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
            continue
        if _is_bert_punct(ch):
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


class WordPieceTokenizer:
    """Minimal BERT/Electra uncased WordPiece tokenizer matching HuggingFace ElectraTokenizerFast."""

    def __init__(self, vocab_path: Path) -> None:
        self.vocab: Dict[str, int] = {}
        with Path(vocab_path).open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                self.vocab[line.rstrip("\r\n")] = idx

    @classmethod
    def from_vocab(cls, vocab: Dict[str, int]) -> "WordPieceTokenizer":
        inst = cls.__new__(cls)
        inst.vocab = dict(vocab)
        return inst

    def _tokenize_subtoken(self, token: str) -> List[int]:
        if not token:
            return []
        if len(token) > 100:
            return [UNK_ID]
        out: List[int] = []
        start = 0
        n = len(token)
        while start < n:
            end = n
            matched: Optional[int] = None
            while start < end:
                sub = token[start:end]
                cand = f"##{sub}" if start > 0 else sub
                if cand in self.vocab:
                    matched = self.vocab[cand]
                    break
                end -= 1
            if matched is None:
                return [UNK_ID]
            out.append(matched)
            start = end
        return out

    def encode_words(self, words: Sequence[str], seq_len: int = 192) -> Tuple[List[int], List[int], List[int]]:
        max_subwords = max(0, seq_len - 2)
        subwords: List[int] = []
        word_first_pos = [-1] * len(words)
        stop = False
        for wid, raw_word in enumerate(words):
            for basic in _basic_tokenize_word(raw_word):
                for pid in self._tokenize_subtoken(basic):
                    if len(subwords) >= max_subwords:
                        stop = True
                        break
                    pos = 1 + len(subwords)
                    if word_first_pos[wid] == -1:
                        word_first_pos[wid] = pos
                    subwords.append(pid)
                if stop:
                    break
            if stop:
                break

        input_ids = [PAD_ID] * seq_len
        attn_mask = [0] * seq_len
        input_ids[0] = CLS_ID
        attn_mask[0] = 1
        for i, pid in enumerate(subwords):
            input_ids[i + 1] = pid
            attn_mask[i + 1] = 1
        sep_pos = 1 + len(subwords)
        input_ids[sep_pos] = SEP_ID
        attn_mask[sep_pos] = 1
        return input_ids, attn_mask, word_first_pos


def decode_label(label: int) -> Tuple[str, str]:
    if label <= LABEL_DELETE or label >= NUM_EDIT_LABELS:
        return "delete", ""
    idx = label - 1
    return _CASE_MODES[idx // 5], _PUNCT_MODES[idx % 5]


def apply_labels(words: Sequence[str], labels: Sequence[int]) -> str:
    out: List[str] = []
    for word, lab in zip(words, labels):
        case_mode, punct_mode = decode_label(int(lab))
        if case_mode == "delete":
            continue
        if word and word[-1] in ",.?!":
            core, orig_punct = word[:-1], word[-1]
        else:
            core, orig_punct = word, ""
        if not core:
            continue
        if case_mode == "cap":
            new_core = core[0].upper() + core[1:]
        elif case_mode == "lower":
            if core == "I" or core.startswith("I'") or (len(core) >= 2 and core.isupper()):
                new_core = core
            else:
                new_core = core[0].lower() + core[1:]
        else:
            new_core = core
        new_punct = orig_punct if punct_mode == "orig" else punct_mode
        out.append(new_core + new_punct)
    return " ".join(out)


def chunk_words(words: Sequence[str], max_chunk_words: int = 110) -> List[List[str]]:
    if len(words) <= max_chunk_words:
        return [list(words)]
    sentences: List[List[str]] = []
    cur: List[str] = []
    for w in words:
        cur.append(w)
        if w and w[-1] in ".?!":
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)

    merged: List[List[str]] = []
    for s in sentences:
        head = " ".join(s[:2]).rstrip(",.?!")
        if merged and _REPAIR_START_RE.match(head) and (len(merged[-1]) + len(s) <= max_chunk_words + 25):
            merged[-1].extend(s)
        else:
            merged.append(list(s))

    chunks: List[List[str]] = []
    buf: List[str] = []
    for s in merged:
        if buf and len(buf) + len(s) > max_chunk_words:
            chunks.append(buf)
            buf = list(s)
        else:
            buf.extend(s)
    if buf:
        chunks.append(buf)

    final_chunks: List[List[str]] = []
    for ch in chunks:
        if len(ch) <= max_chunk_words + 25:
            final_chunks.append(ch)
        else:
            for i in range(0, len(ch), max_chunk_words):
                final_chunks.append(ch[i : i + max_chunk_words])
    return final_chunks


def accepts_cleanup(cleaned: str, raw: str, min_retained_share: float = 0.50) -> bool:
    raw_n = sum(1 for c in raw if c.isalnum())
    if raw_n < 60:
        return True
    return sum(1 for c in cleaned if c.isalnum()) >= raw_n * min_retained_share


class KirinkiEditCoreML:
    """Zero-PyTorch Core ML runner for Kirinki-Edit-14M (`KirinkiEdit.mlmodelc`)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        compute_units: str = "cpu_and_ne",
        delete_threshold: Optional[float] = None,
    ) -> None:
        import coremltools as ct

        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "kirinki_edit_config.json"
        if not cfg_path.exists():
            cfg_path = self.model_dir / "edit_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.seq_len = int(cfg.get("seq_len", 192))
        self.delete_threshold = float(
            delete_threshold if delete_threshold is not None else cfg.get("default_delete_threshold", 0.65)
        )

        cu_map = {
            "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
            "cpu_only": ct.ComputeUnit.CPU_ONLY,
            "all": ct.ComputeUnit.ALL,
        }
        if compute_units not in cu_map:
            raise ValueError(f"compute_units must be one of {list(cu_map)}")

        vocab_path = self.model_dir / "kirinki_edit_vocab.txt"
        if not vocab_path.exists():
            vocab_path = self.model_dir / "vocab.txt"
        self.tokenizer = WordPieceTokenizer(vocab_path)
        self.model = ct.models.CompiledMLModel(
            str(self.model_dir / "KirinkiEdit.mlmodelc"),
            compute_units=cu_map[compute_units],
        )

    def edit(
        self,
        text: str,
        *,
        apply_itn: bool = False,
        delete_threshold: Optional[float] = None,
    ) -> Tuple[str, float]:
        stripped = text.strip()
        if not stripped:
            return text, 0.0
        words = stripped.split()
        if len(words) <= 1:
            return (format_offline_itn(stripped) if apply_itn else stripped), 0.0

        tau = self.delete_threshold if delete_threshold is None else float(delete_threshold)
        chunks = chunk_words(words, max_chunk_words=110) if len(words) > 115 else [words]
        parts: List[str] = []
        total_ms = 0.0
        for ch in chunks:
            ids, mask, first_pos = self.tokenizer.encode_words(ch, seq_len=self.seq_len)
            t0 = time.perf_counter()
            logits = self.model.predict(
                {
                    "input_ids": np.asarray([ids], dtype=np.int32),
                    "attention_mask": np.asarray([mask], dtype=np.int32),
                }
            )["logits"][0]
            total_ms += (time.perf_counter() - t0) * 1000.0
            preds: List[int] = []
            for pos in first_pos:
                if pos < 0 or pos >= self.seq_len:
                    preds.append(LABEL_KEEP_IDENTITY)
                    continue
                row = logits[pos].astype(np.float64)
                probs = np.exp(row - np.max(row))
                probs /= np.sum(probs)
                lab = int(np.argmax(probs))
                if lab == LABEL_DELETE and float(probs[0]) < tau:
                    lab = int(1 + np.argmax(probs[1:]))
                preds.append(lab)
            part = apply_labels(ch, preds)
            if part:
                parts.append(part)

        edited = " ".join(parts).strip()
        if not edited or not accepts_cleanup(edited, stripped):
            edited = stripped
        if apply_itn:
            edited = format_offline_itn(edited)
        return edited, total_ms
