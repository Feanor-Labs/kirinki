"""Unit tests for Kirinki-Global zero-PyTorch frontend, KEBD v1 mmap, tokenizer, and stitcher."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from kirinki.global_coreml import (
    KEBD_MAGIC,
    KEBD_VERSION,
    CohereTokenizerDecoder,
    MmapKebdEmbedding,
    SlaneyMelFrontend,
    build_slaney_mel_filterbank,
    detect_repeat_loop,
    enc_frames_for_mel,
    make_prompt_ids,
    merge_overlap,
    reconstruct_kebd_embedding,
    slice_chunks,
)


def test_slaney_mel_frontend_shape_and_normalization() -> None:
    fb = build_slaney_mel_filterbank()
    assert fb.shape == (128, 257)
    assert np.isfinite(fb).all() and (fb >= 0).all()
    assert (fb.sum(axis=1) > 0).all()

    fe = SlaneyMelFrontend()
    t = np.arange(16_000, dtype=np.float32) / 16_000.0
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    feats, feat_len = fe.extract(tone)
    assert feats.shape == (101, 128)
    assert feat_len == 100
    assert np.isfinite(feats).all()
    assert np.allclose(feats[100], 0.0)
    assert enc_frames_for_mel(501) == 63
    assert enc_frames_for_mel(1501) == 188


def test_kebd_v1_rebuild_and_mmap_3bit_and_4bit(tmp_path: Path) -> None:
    vocab, dim, group_size = 32, 16, 16
    num_groups = vocab // group_size

    # 3-bit rebuild + mmap
    header = struct.pack("<8I", KEBD_MAGIC, KEBD_VERSION, vocab, dim, 3, group_size, num_groups, 32)
    lut = np.arange(num_groups * 8, dtype=np.float16).reshape(num_groups, 8) * np.float16(0.25)
    lut_bytes = lut.tobytes()

    idx_bytes = bytearray()
    expected_17 = []
    for tok in range(vocab):
        g = tok // group_size
        for blk in range(dim // 8):
            w = 0
            for j in range(8):
                code = (tok + blk + j) & 7
                w |= code << (3 * j)
                if tok == 17:
                    expected_17.append(lut[g, code])
            idx_bytes.extend([w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF])

    weight_path = tmp_path / "CohereDecoderStep.mlmodelc" / "weights" / "weight.bin"
    weight_path.parent.mkdir(parents=True)
    blob = bytearray(b"\xAA" * 64)
    idx_off = len(blob)
    blob.extend(idx_bytes)
    blob.extend(b"\x55" * 32)
    lut_off = len(blob)
    blob.extend(lut_bytes)
    weight_path.write_bytes(blob)

    full_emb = header + lut_bytes + bytes(idx_bytes)
    recipe = {
        "decoder_path": "CohereDecoderStep.mlmodelc/weights/weight.bin",
        "decoder_sha256": hashlib.sha256(blob).hexdigest(),
        "header_hex": header.hex(),
        "ranges": [
            {"part": "lut", "offset": lut_off, "length": len(lut_bytes)},
            {"part": "indices", "offset": idx_off, "length": len(idx_bytes)},
        ],
        "embedding_sha256": hashlib.sha256(full_emb).hexdigest(),
    }
    (tmp_path / "embed_lut3_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")

    out_bin = reconstruct_kebd_embedding(tmp_path)
    assert out_bin.read_bytes() == full_emb
    with MmapKebdEmbedding(out_bin) as emb:
        row = emb.lookup_row(17)
        assert row.shape == (1, dim)
        assert np.array_equal(row[0], np.asarray(expected_17, dtype=np.float16))

    # 4-bit direct mmap test
    header4 = struct.pack("<8I", KEBD_MAGIC, KEBD_VERSION, vocab, dim, 4, group_size, num_groups, 32)
    lut4 = np.arange(num_groups * 16, dtype=np.float16).reshape(num_groups, 16) * np.float16(0.125)
    idx4 = bytearray()
    expected_3 = []
    for tok in range(vocab):
        g = tok // group_size
        for j in range(0, dim, 2):
            lo = (tok + j) & 0x0F
            hi = (tok + j + 1) & 0x0F
            idx4.append(lo | (hi << 4))
            if tok == 3:
                expected_3.extend([lut4[g, lo], lut4[g, hi]])
    emb4_path = tmp_path / "embed_lut4.bin"
    emb4_path.write_bytes(header4 + lut4.tobytes() + bytes(idx4))
    with MmapKebdEmbedding(emb4_path) as emb4:
        assert np.array_equal(emb4.lookup_row(3)[0], np.asarray(expected_3, dtype=np.float16))


def test_tokenizer_stitcher_prompts_and_chunks(tmp_path: Path) -> None:
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(
        json.dumps(
            {
                "model": {
                    "vocab": {
                        "<|endoftext|>": 3,
                        "\u2581Hello": 10,
                        ",": 11,
                        "\u2581": 12,
                        "<0xE4>": 13,
                        "<0xB8>": 14,
                        "<0xAD>": 15,
                    }
                },
                "added_tokens": [{"id": 3, "content": "<|endoftext|>", "special": True}],
            }
        ),
        encoding="utf-8",
    )
    dec = CohereTokenizerDecoder(tok_json)
    assert dec.decode([10, 11, 12, 13, 14, 15, 3]) == "Hello, 中"

    assert make_prompt_ids(None, "clean") == [13764, 7, 4, 5, 222, 21]
    assert make_prompt_ids("en", "verbatim") == [13764, 7, 4, 5, 221, 62]
    assert not detect_repeat_loop([1, 2, 3, 4])
    assert detect_repeat_loop([9, 10, 11, 12] * 5)

    assert merge_overlap("The meeting starts at ten thirty", "ten thirty in room B") == "The meeting starts at ten thirty in room B"
    assert merge_overlap("L'université d'Uppsala", "Uppsala a publié un rapport", language_hint="fr") == "L'université d'Uppsala a publié un rapport"
    assert merge_overlap("今天天气非常好我们去公园", "常好我们去公园散步吧", language_hint="zh") == "今天天气非常好我们去公园散步吧"

    chunks = slice_chunks(np.zeros(16_000 * 10, dtype=np.float32), window_sec=5.0, overlap_sec=1.0)
    assert len(chunks) == 3
