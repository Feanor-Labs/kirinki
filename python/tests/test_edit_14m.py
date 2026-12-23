"""Unit tests for Kirinki-Edit-14M WordPiece tokenizer, 16-class labels, chunking, and guards."""
from __future__ import annotations

from kirinki.edit_14m import (
    CLS_ID,
    LABEL_DELETE,
    LABEL_KEEP_IDENTITY,
    SEP_ID,
    WordPieceTokenizer,
    accepts_cleanup,
    apply_labels,
    chunk_words,
    decode_label,
)


def test_wordpiece_encode_words() -> None:
    tok = WordPieceTokenizer.from_vocab({"um": 10, ",": 11, "play": 12, "##ing": 13})
    ids, mask, first_pos = tok.encode_words(["Um,", "playing"], seq_len=8)
    assert ids[:6] == [CLS_ID, 10, 11, 12, 13, SEP_ID]
    assert mask == [1, 1, 1, 1, 1, 1, 0, 0]
    assert first_pos == [1, 3]


def test_decode_and_apply_labels() -> None:
    assert decode_label(LABEL_DELETE) == ("delete", "")
    assert decode_label(LABEL_KEEP_IDENTITY) == ("as_is", "orig")
    assert decode_label(6) == ("cap", "orig")
    assert decode_label(11) == ("lower", "orig")

    out = apply_labels(["Um,", "meet", "API", "now"], [0, 6, 11, 4])
    assert out == "Meet API now."


def test_retention_guard_and_repair_chunking() -> None:
    long_raw = "This is a sufficiently long dictation utterance with more than sixty alphanumeric characters total."
    assert accepts_cleanup(long_raw, long_raw)
    assert not accepts_cleanup("Short.", long_raw)

    filler = ("This is a clean background sentence with eight words. " * 14).strip()
    text = f"{filler} The rate cutoff is january twenty third. Sorry, january twenty ninth. {filler}"
    chunks = chunk_words(text.split(), max_chunk_words=110)
    assert len(chunks) >= 2
    assert any("twenty third. Sorry, january twenty ninth." in " ".join(c) for c in chunks)
