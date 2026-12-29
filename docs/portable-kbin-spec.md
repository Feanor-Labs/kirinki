# Portable Kirinki Binary Format (`.kbin` v1) & C ABI Specification

**Status:** Frozen v1.0  
**Headers:** [`cpp/include/kbin_format.h`](../cpp/include/kbin_format.h) · [`cpp/include/kirinki.h`](../cpp/include/kirinki.h)  
**Targets:** Android (`arm64-v8a`, `x86_64`), Linux, macOS, iOS, WebAssembly (`wasm32-simd128`)

---

## 1. Design Goals & Non-Negotiable Invariants

`.kbin` v1 is a single-file, read-only `mmap`-native weight container designed so **both** Kirinki model families run across Android and every non-Core-ML platform with:

1. **Zero retraining & bit-for-bit weight parity:** `max |W_kbin - W_coreml| == 0.0` across every palettized (`lut2`, `lut3`, `lut4`, `lut6`), per-channel symmetric `int8`, and dense `fp16`/`fp32` weight matrix.
2. **Matching download & disk budgets:**
   - **Kirinki-Global (`FeanorLabs/Kirinki-Global`):** `portable/kirinki-global-v1.zip` → unpacks single `kirinki-global-v1.kbin` (`~138.5 MB` raw, `~134.1 MB` DEFLATE-1 / `~133.8 MB` DEFLATE-6 vs. `135.11 MB` Core ML ZIP).
   - **Kirinki-110M v2 + Kirinki-Edit-14M (`FeanorLabs/Kirinki-110M`):** `portable/kirinki-110m-v2-719d142a0191ac46.zip` → unpacks single combined `kirinki-110m-v2.kbin` (`82.32 MB` / `78.51 MiB` raw vs. `83.76 MB` / `79.88 MiB` Core ML unpacked; `75.77 MB` / `72.26 MiB` DEFLATE-1 ZIP vs. `77.46 MB` / `73.87 MiB` Core ML v2 ZIP). Legacy `portable/kirinki-110m-v1.zip` remains untouched on Hub `main` for `0.1.0`/`v0.2.0` SDK compatibility. Opening this same file with `kirinki_edit_open()` demand-pages **only** the `~6.9 MB` `edit.*` pages via `mmap` without touching the `asr.*` pages.
3. **Built-in tied-embedding deduplication:** Tied weights (`dec.embed.weight` and `dec.lm_head.weight` in Kirinki-Global) share identical `(data_offset, data_bytes, aux_offset, aux_bytes)` descriptors—saving `6,307,840 B` raw (`~6.17 MB` zipped) with **zero install-time KEBD reconstruction**.
4. **Zero runtime LUT shuffle overhead on ARM64 NEON:** Every `pgc16` LUT stores pre-split byte planes `[lut_lo[K], lut_hi[K]]` per group (identical byte count to interleaved FP16, ~47 KB smaller in DEFLATE) paired with 16-lane SIMD block-planar index packing (`vqtbl1q_u8` for `lut2/3/4`, `vqtbl4q_u8` for `lut6`).
5. **Zero external sidecar files & zero JSON parser in C++:** Model configs, SentencePiece decode tables, pre-sorted WordPiece vocabularies (for zero-heap O(log V) mmap binary search), and mel frontends live inside `.kbin` as 64-byte aligned binary assets.
6. **Clean file-backed VM pages for mobile memory killers (`lmkd` / Jetsam):** Opening a `.kbin` via `mmap(..., PROT_READ, MAP_SHARED, ...)` contributes `0` dirty anonymous RSS bytes for model weights and vocabularies.

---

## 2. File Layout, Endianness, Alignment, and Integrity

### 2.1 Endianness & Alignment

- **Byte order:** Strictly **little-endian** throughout the entire file (integers, IEEE-754 binary16, IEEE-754 binary32).
- **Alignment:** `KBIN_ALIGNMENT = 64` bytes. Every table, asset payload, tensor `data_offset`, tensor `aux_offset`, and the total `file_size` MUST be a multiple of `64`.
- **Padding bytes:** Every alignment gap between sections or payloads MUST be filled with `0x00` bytes (enforcing deterministic SHA-256 checksums and safe zero-padded over-read margins).

### 2.2 Overall Container Layout

```text
Offset 0x0000 ┌────────────────────────────────────────────────────────┐
              │ kbin_header_t (128 bytes, exact)                       │
Offset 0x0080 ├────────────────────────────────────────────────────────┤
              │ kbin_asset_desc_t[num_assets] (64 B each, name-sorted) │
              │ (zero-padded to 64 B boundary)                         │
              ├────────────────────────────────────────────────────────┤
              │ kbin_tensor_desc_t[num_tensors] (96 B each, sorted)    │
              │ (zero-padded to 64 B boundary)                         │
              ├────────────────────────────────────────────────────────┤
              │ UTF-8 NUL-terminated String Table                      │
              │ (zero-padded to 64 B boundary -> payload_offset)       │
              ├────────────────────────────────────────────────────────┤
              │ Embedded Binary Assets (each 64 B aligned)             │
              ├────────────────────────────────────────────────────────┤
              │ Tensor Payloads (each data_offset & aux_offset 64 B    │
              │ aligned; tied aliases point to primary offsets)        │
              └────────────────────────────────────────────────────────┘ file_size (mult of 64)
```

### 2.3 Versioning & SHA-256 Integrity

- `magic` MUST equal `0x4E49424B` (`'K','B','I','N'` in memory).
- `version_major` MUST equal `1`. Readers MUST reject `version_major != 1`.
- Within `version_major == 1`, `version_minor` additions are backward-compatible (new optional assets or reserved flag bits; fixed descriptor sizes remain checked against `header_size == 128`, `asset_desc_size == 64`, `tensor_desc_size == 96`).
- **Whole-file SHA-256 (`header.content_sha256[32]`):** Computed over the entire `[0 .. file_size)` byte stream with the 32 bytes at `[0x60 .. 0x80)` (`offsetof(kbin_header_t, content_sha256)`) replaced by `0x00`.
- **Fast open vs. strict verification:** `kirinki_config_t::verify_checksum` defaults to `0` so keyboard extensions open in `< 1 ms` without faulting weight pages (relying on download-time archive SHA-256 verification). Setting `verify_checksum = 1` runs full SHA-256 verification during `open()`.

---

## 3. Header, Asset Directory, and Tensor Directory

Exact C definitions with `static_assert` size and offset checks live in [`cpp/include/kbin_format.h`](../cpp/include/kbin_format.h).

### 3.1 `kbin_header_t` (128 bytes)

| Offset | Type | Field | Description |
|---:|---|---|---|
| `0x00` | `uint32_t` | `magic` | `0x4E49424B` (`"KBIN"`) |
| `0x04` | `uint16_t` | `version_major` | `1` |
| `0x06` | `uint16_t` | `version_minor` | `0` |
| `0x08` | `uint32_t` | `header_size` | `128` |
| `0x0C` | `uint32_t` | `model_kind` | `1`=Global, `2`=110M, `3`=Edit-14M, `4`=110M+Edit bundle |
| `0x10` | `uint64_t` | `flags` | Bitmask (`HAS_SHA256`, `HAS_EDIT_14M`, `HAS_TIED_ALIASES`, `BN_FOLDED`, mandatory `NEON_SPLIT_LUT`) |
| `0x18` | `uint64_t` | `file_size` | Exact file length in bytes (multiple of 64) |
| `0x20` | `uint64_t` | `assets_offset` | 64B-aligned offset to `kbin_asset_desc_t[num_assets]` |
| `0x28` | `uint32_t` | `num_assets` | Number of asset descriptors |
| `0x2C` | `uint32_t` | `asset_desc_size` | `64` |
| `0x30` | `uint64_t` | `tensors_offset` | 64B-aligned offset to `kbin_tensor_desc_t[num_tensors]` |
| `0x38` | `uint32_t` | `num_tensors` | Number of tensor descriptors (including tied aliases) |
| `0x3C` | `uint32_t` | `tensor_desc_size` | `96` |
| `0x40` | `uint64_t` | `strings_offset` | 64B-aligned offset to UTF-8 string table |
| `0x48` | `uint64_t` | `strings_size` | Unpadded byte length of string table |
| `0x50` | `uint64_t` | `payload_offset` | 64B-aligned start of asset + tensor binary payloads |
| `0x58` | `uint64_t` | `unique_payload_bytes` | Informational sum of unique payload bytes |
| `0x60` | `uint8_t[32]` | `content_sha256` | SHA-256 of `[0..file_size)` with `[0x60..0x80)` zeroed |

### 3.2 `kbin_asset_desc_t` (64 bytes)

Sorted lexicographically by UTF-8 asset name (allowing O(log A) lookup directly in mmap):

- `kind` (`kbin_asset_kind_t`):
  - `1` (`KBIN_ASSET_METADATA_JSON`): Informational provenance JSON (`metadata.json`).
  - `2` (`KBIN_ASSET_GLOBAL_CONFIG`): `kbin_global_config_t` (128 B, name `global.config`).
  - `3` (`KBIN_ASSET_110M_CONFIG`): `kbin_110m_config_t` (128 B, name `asr.config`).
  - `4` (`KBIN_ASSET_EDIT_CONFIG`): `kbin_edit_config_t` (64 B, name `edit.config`).
  - `5` (`KBIN_ASSET_SP_VOCAB`): Compact binary SentencePiece decode table (`global.vocab` or `asr.vocab`): `kbin_sp_vocab_header_t` (16 B) + `uint8_t is_special[align4(V)]` + `uint32_t piece_offsets[V+1]` + `utf8_blob`. Eliminates JSON parsing and saves ~1.6 MB raw / ~0.5 MB zipped vs. raw `tokenizer.json`.
  - `6` (`KBIN_ASSET_WORDPIECE_VOCAB`): Pre-sorted binary WordPiece vocab (`edit.vocab`): `kbin_wp_vocab_header_t` (32 B) + `uint32_t id_offsets[V+1]` + `uint32_t sorted_ids[V]` (lexicographically sorted by UTF-8 bytes) + `utf8_blob`. Enables zero-heap mmap binary search.
  - `7` (`KBIN_ASSET_MEL_FRONTEND`): `kbin_mel_frontend_header_t` (64 B, name `global.mel` or `asr.mel`) + optional 64B-aligned `float32 fb[n_mels, n_freq_bins]` and `float32 window[win_length]`.

### 3.3 `kbin_tensor_desc_t` (96 bytes)

Sorted lexicographically by UTF-8 canonical tensor name. Includes `name_hash = kbin_fnv1a64(name, name_length)`.

| `dtype` | Value | `data_offset` / `data_bytes` | `aux_offset` / `aux_bytes` |
|---|---:|---|---|
| `KBIN_DTYPE_FP32` | `1` | Row-major IEEE-754 binary32 (`numel * 4` B) | `0` / `0` |
| `KBIN_DTYPE_FP16` | `2` | Row-major IEEE-754 binary16 (`numel * 2` B) | `0` / `0` |
| `KBIN_DTYPE_INT32` | `5` | Row-major little-endian `int32_t` (`numel * 4` B) | `0` / `0` |
| `KBIN_DTYPE_LUT2_PGC16` | `10` | Split-byte LUT: `num_groups * 8` B | Block-64 planar 2-bit indices: `R * row_stride` B |
| `KBIN_DTYPE_LUT3_PGC16` | `11` | Split-byte LUT: `num_groups * 16` B | Block-128 planar 3-bit indices: `R * row_stride` B |
| `KBIN_DTYPE_LUT4_PGC16` | `12` | Split-byte LUT: `num_groups * 32` B | Block-32 planar 4-bit indices: `R * row_stride` B |
| `KBIN_DTYPE_LUT6_PGC16` | `13` | Split-byte LUT: `num_groups * 128` B | Block-64 planar 6-bit indices: `R * row_stride` B |
| `KBIN_DTYPE_INT8_SYM_PC` | `20` | Per-channel FP16 scales: `R * 2` B | Row-major `int8_t` weights: `R * C` B |

**Tied-offset aliasing rule:** An aliased tensor (e.g., `dec.lm_head.weight` aliased to `dec.embed.weight`) MUST set `KBIN_TENSOR_FLAG_ALIASED` and copy the exact `(data_offset, data_bytes, aux_offset, aux_bytes)` of its primary tensor. Readers MUST deduplicate spans by `(offset, bytes)` before checking pairwise disjointness.

---

## 4. `pgc16` LUT Layout & Block-Planar Bit-Packing Rules

Let a quantized weight tensor have shape `[R, d1, d2, d3]` (unused trailing dims set to `1`), with `R = shape[0]` output channels (rows) and `C = d1 * d2 * d3` elements per row (row-major: `OIHW` for Conv2d, `OIK` for Conv1d, `[O, I]` for Linear/Embedding).

Grouping is strictly along `axis = 0` with `group_size = 16`:
- `num_groups = (R + 15) / 16`
- Row `r` (`0 <= r < R`) belongs to group `g = r / 16`.

### 4.1 Pre-Split Byte LUT Layout (NEON Zero-Shuffle)

For each group `g` (`0 <= g < num_groups`) and `K = 1 << lut_bits` FP16 centroids `c[0 .. K-1]` (each a little-endian `uint16_t` IEEE-754 binary16 bit pattern):

- Bytes `[0 .. K-1]`: `lut_lo[k] = (uint8_t)(c[k] & 0xFF)`
- Bytes `[K .. 2*K-1]`: `lut_hi[k] = (uint8_t)(c[k] >> 8)`

Group `g` begins at byte offset `g * 2 * K` from `data_offset` (no per-group padding; end of the tensor's LUT blob is zero-padded to 64 bytes).

| `dtype` | `K` | Bytes / Group | ARM64 NEON Lookup Strategy |
|---|---:|---:|---|
| `LUT2_PGC16` | `4` | `8` (`4B lo + 4B hi`) | **Single 8B load** `vld1_u8` + `vcombine_u8(..., 0)` → 1 `Q` reg; `lo = vqtbl1q_u8(tbl, idx)`, `hi = vqtbl1q_u8(tbl, idx \| 4)`. *(Never use 16B `vld1q_u8` on the last group!)* |
| `LUT3_PGC16` | `8` | `16` (`8B lo + 8B hi`) | **Single 16B load** `vld1q_u8` → 1 `Q` reg; `lo = vqtbl1q_u8(tbl, idx)`, `hi = vqtbl1q_u8(tbl, idx \| 8)`. |
| `LUT4_PGC16` | `16` | `32` (`16B lo + 16B hi`) | Two 16B loads `tbl_lo`, `tbl_hi`; `vqtbl1q_u8(tbl_lo, idx)` & `vqtbl1q_u8(tbl_hi, idx)`. |
| `LUT6_PGC16` | `64` | `128` (`64B lo + 64B hi`) | Two `vld1q_u8_x4` (`tbl_lo`, `tbl_hi`); `vqtbl4q_u8(tbl_lo, idx)` & `vqtbl4q_u8(tbl_hi, idx)`. |

Recombination into two `float16x8_t` registers (16 contiguous FP16 weights) is identical for all 4 bit-widths:
`w0 = vreinterpretq_f16_u8(vzip1q_u8(lo, hi))`, `w1 = vreinterpretq_f16_u8(vzip2q_u8(lo, hi))`.

### 4.2 Per-Row SIMD Block-Planar Index Bit-Packing

Each row `r` (`0 <= r < R`) is packed independently at byte offset `r * row_stride_bytes` from `aux_offset`, enabling O(1) single-row embedding lookup and multi-row tiled GEMV/GEMM.

Every row consists of `n_blocks = C / block_elems` full SIMD blocks followed by `rem = C % block_elems` tail elements:

1. **`LUT2_PGC16` — Block-64 (`block_elems = 64`, `block_bytes = 16`)**:
   - For elements `e[0..63]` (values in `0..3`), byte `j` (`0 <= j < 16`) stores:
     `src[j] = (e[j] & 3) | ((e[j+16] & 3) << 2) | ((e[j+32] & 3) << 4) | ((e[j+48] & 3) << 6)`.
2. **`LUT3_PGC16` — Block-128 (`block_elems = 128`, `block_bytes = 48`)**:
   - Bytes `0..15` (`lo2_a`): low 2 bits (`e & 3`) of `e[0..63]` packed as `LUT2` Block-64.
   - Bytes `16..31` (`lo2_b`): low 2 bits (`e & 3`) of `e[64..127]` packed as `LUT2` Block-64.
   - Bytes `32..47` (`hi1`): bit 2 of all 128 elements; byte `j` (`0 <= j < 16`) bit `p` (`0 <= p < 8`) stores `((e[p * 16 + j] >> 2) & 1)`.
   - Unpacks into 8 contiguous `uint8x16_t` vectors via `vbslq_u8(mask4, shifted_hi1, i_p)` in 32 NEON instructions (0.25 insns/weight) and compresses ~25–37 KB smaller in DEFLATE than linear 24-bit packing on `embed_tokens`.
3. **`LUT4_PGC16` — Block-32 (`block_elems = 32`, `block_bytes = 16`)**:
   - For elements `e[0..31]` (values in `0..15`), byte `j` (`0 <= j < 16`) stores:
     `src[j] = (e[j] & 0x0F) | ((e[j+16] & 0x0F) << 4)`.
4. **`LUT6_PGC16` — Block-64 (`block_elems = 64`, `block_bytes = 48`)**:
   - Bytes `0..15` (`lo4_a`): low 4 bits (`e & 0x0F`) of `e[0..31]` packed as `LUT4` Block-32.
   - Bytes `16..31` (`lo4_b`): low 4 bits (`e & 0x0F`) of `e[32..63]` packed as `LUT4` Block-32.
   - Bytes `32..47` (`hi2`): high 2 bits (`(e >> 4) & 3`) of `e[0..63]` packed as `LUT2` Block-64 (`hi2[j]` holds elements `j, j+16, j+32, j+48`).
   - Unpacks into 4 contiguous `uint8x16_t` vectors via `vbslq_u8(mask30, shifted_hi2, i_p)` in 11 NEON instructions.

**Universal Tail Rule (`rem = C % block_elems > 0`):**
- Remaining `rem` elements are packed tightly LSB-first into `tail_bytes = (rem * nbits + 7) / 8` bytes: element `t` (`0 <= t < rem`) occupies bit positions `[t * nbits .. (t + 1) * nbits - 1]` in little-endian byte order. Unused top bits in the final tail byte MUST be `0`.
- Exact row stride: `row_stride_bytes = (C / block_elems) * block_bytes + ((C % block_elems) * nbits + 7) / 8`.
- Exact index payload size: `aux_bytes = (uint64_t)R * (uint64_t)row_stride_bytes`.
- This guarantees 0 wasted bytes on all `C % block_elems == 0` Linear/Embedding/pointwise-Conv tensors while cleanly supporting non-aligned spatial convs (e.g., `3x3` `C = 9`).

### 4.3 Symmetric Per-Channel INT8 (`KBIN_DTYPE_INT8_SYM_PC`)

Used for non-16-divisible matrices when quantized with Core ML's `linear_symmetric` per-channel INT8 (such as Kirinki-110M's `asr.dec.embed.weight [1025, 640]` and `asr.joint.out.weight [1030, 640]`):
- `data_offset` / `data_bytes`: `R` IEEE-754 FP16 scales (`uint16_t scales[R]`, `data_bytes = R * 2`).
- `aux_offset` / `aux_bytes`: row-major signed `int8_t` weights `[R, C]` (`row_stride_bytes = C`, `aux_bytes = R * C`).
- Dequantization: `W[r, c] = fp16_to_f32(scales[r]) * (float)q[r, c]` (zero-point is strictly `0`).

---

## 5. Canonical Tensor Inventories & Model Execution Rules

Runtime layers MUST dispatch matrix ops dynamically by each tensor's `desc.dtype` (`FP16`, `FP32`, `INT8_SYM_PC`, `LUT2/3/4/6_PGC16`) rather than hardcoding per-layer bit-widths.

### 5.1 Kirinki-Global (`KBIN_MODEL_KIRINKI_GLOBAL`)

**784 unique tensors + 1 tied alias = 785 descriptors** (from 904 safetensors: 24 `num_batches_tracked` dropped, 96 BatchNorm1d params folded in FP32 with `eps = 1e-5` into 24 `conv.dw.{weight,bias}`):

- **Assets:** `global.config` (`KBIN_ASSET_GLOBAL_CONFIG`), `global.vocab` (`KBIN_ASSET_SP_VOCAB`, 16,384 pieces, `BYTE_FALLBACK_HEX | STRIP_LEADING_SPACE`), `global.mel` (`KBIN_ASSET_MEL_FRONTEND`, 128-mel Slaney, `SLANEY_NORM | FEAT_LEN_FLOOR`, zero/constant STFT padding: `REFLECT_PAD = 0`), `metadata.json`.
- **Subsampler (12 tensors):**
  - `enc.subs.c0.{weight,bias}` `[256, 1, 3, 3]` / `[256]` (FP16, stride 2, pad 1, mask + SiLU)
  - `enc.subs.dw1.{weight,bias}` `[256, 1, 3, 3]` / `[256]` (FP16, groups=256, stride 2, pad 1, mask)
  - `enc.subs.pw1.{weight,bias}` `[256, 256, 1, 1]` (`LUT4_PGC16`) / `[256]` (FP16, mask + SiLU)
  - `enc.subs.dw2.{weight,bias}` `[256, 1, 3, 3]` / `[256]` (FP16, groups=256, stride 2, pad 1, mask)
  - `enc.subs.pw2.{weight,bias}` `[256, 256, 1, 1]` (`LUT4_PGC16`) / `[256]` (FP16, mask + SiLU)
  - `enc.subs.out.{weight,bias}` `[768, 4096]` (`LUT4_PGC16`) / `[768]` (FP16)
- **Encoder Layers `i = 0..23` (29 tensors/layer × 24 = 696 tensors):**
  - `enc.layers.{i}.n_ffn1.weight` `[768]` (FP16 RMSNorm, `eps = 2^-32`)
  - `enc.layers.{i}.ffn1.{gate,up}.{weight,bias}` `[2304, 768]` (`LUT2` or promoted `LUT3`) / `[2304]` (FP16)
  - `enc.layers.{i}.ffn1.down.{weight,bias}` `[768, 2304]` (`LUT2` or promoted `LUT3`) / `[768]` (FP16)
  - `enc.layers.{i}.n_attn.weight` `[768]` (FP16)
  - `enc.layers.{i}.attn.{q,k,v}.weight` `[768, 768]` (`LUT3`), `attn.o.{weight,bias}` `[768, 768]` (`LUT3`) / `[768]` (FP16)
  - `enc.layers.{i}.attn.{qn,kn}.weight` `[96]` (FP16 per-head QK-Norm before split-half RoPE `theta=10000`)
  - `enc.layers.{i}.n_conv.weight` `[768]` (FP16)
  - `enc.layers.{i}.conv.pw1.{weight,bias}` `[1536, 768, 1]` (`LUT3`) / `[1536]` (FP16, GLU + valid-frame mask)
  - `enc.layers.{i}.conv.dw.{weight,bias}` `[768, 1, 9]` / `[768]` (FP16, `KBIN_TENSOR_FLAG_BN_FOLDED`, groups=768, pad=4, SiLU)
  - `enc.layers.{i}.conv.pw2.{weight,bias}` `[768, 768, 1]` (`LUT3`) / `[768]` (FP16)
  - `enc.layers.{i}.n_ffn2.weight` `[768]` (FP16)
  - `enc.layers.{i}.ffn2.{gate,up}.{weight,bias}` `[2304, 768]` / `[2304]`, `ffn2.down.{weight,bias}` `[768, 2304]` / `[768]`
- **Encoder Final Norm (1 tensor):** `enc.norm.weight` `[768]` (FP16)
- **Bridge, Tied Embed/LM Head, Decoder Final Norm (3 unique + 1 alias = 4 descriptors):**
  - `dec.bridge.weight` `[1024, 768]` (`LUT3`)
  - `dec.embed.weight` `[16384, 1024]` (`LUT3`)
  - `dec.lm_head.weight` `[16384, 1024]` (`LUT3`, `KBIN_TENSOR_FLAG_ALIASED` → exact offsets of `dec.embed.weight`)
  - `dec.norm.weight` `[1024]` (FP16)
- **Decoder Layers `i = 0..3` (18 tensors/layer × 4 = 72 tensors):**
  - `dec.layers.{i}.n_sa.weight` `[1024]`, `sa.{q,o}.weight` `[1024, 1024]` (`LUT3`), `sa.{k,v}.weight` `[512, 1024]` (`LUT3`), `sa.{qn,kn}.weight` `[128]` (FP16)
  - `dec.layers.{i}.n_ca.weight` `[1024]`, `ca.{q,k,v,o}.weight` `[1024, 1024]` (`LUT3`), `ca.{qn,kn}.weight` `[128]` (FP16)
  - `dec.layers.{i}.n_mlp.weight` `[1024]`, `mlp.{gate,up}.weight` `[3072, 1024]` (`LUT3`), `mlp.down.weight` `[1024, 3072]` (`LUT3`)

### 5.2 Kirinki-110M ASR (`asr.*`, in `KBIN_MODEL_KIRINKI_110M` or `KBIN_MODEL_KIRINKI_110M_EDIT_BUNDLE`)

**617 active tensors** (`101 LUT4_PGC16`, `72 LUT6_PGC16`, `6 INT8_SYM_PC`, `438 FP16`; extracted bit-exact from `coreml/kirinki-110m-v2-f88fb40a6f1ae65e.zip` with `0.0` max weight diff):

- **Assets:** `asr.config` (`KBIN_ASSET_110M_CONFIG`, `enc_pos_proj_len = 375`), `asr.vocab` (`KBIN_ASSET_SP_VOCAB`, 1,024 pieces), `asr.mel` (`KBIN_ASSET_MEL_FRONTEND`, 80-mel Slaney with `HAS_FB_F32 | HAS_WINDOW_F32 | SLANEY_NORM | REFLECT_PAD`, exact FP32 `fb [80, 257]` matching Core ML `const_6`, symmetric Hann `window [400]`, reflect STFT padding of `n_fft / 2 = 256` samples matching `Preprocessor.mlmodelc`), `metadata.json`.
- **Spatial conv FP16 normalization rule:** The 20 tiny spatial convolutions (`3x subs c0/dw1/dw2 [256, 1, 3, 3]` + `17x BN-folded conv.dw [512, 1, 9]`, `85,248` total params) are dequantized from Core ML's FP16 LUT centroids into dense **`KBIN_DTYPE_FP16`** (`+107 KB` raw / `~+80 KB` ZIP, **0.0 max weight diff**). As a result, **every** spatial conv across both Kirinki models is dense `FP16`, and **every** `LUT2/3/4/6_PGC16` tensor across both shipping models is a 2D Linear/Embedding/pointwise-Conv matrix with `R % 16 == 0` and `C % 128 == 0` (zero SIMD tail overhead).
- **Subsampler (12 tensors, ReLU activation):**
  - `asr.enc.subs.c0.{weight,bias}` `[256, 1, 3, 3]` / `[256]` (`FP16`)
  - `asr.enc.subs.dw1.{weight,bias}` `[256, 1, 3, 3]` / `[256]` (`FP16`)
  - `asr.enc.subs.pw1.{weight,bias}` `[256, 256, 1, 1]` (`LUT6_PGC16`) / `[256]` (`FP16`)
  - `asr.enc.subs.dw2.{weight,bias}` `[256, 1, 3, 3]` / `[256]` (`FP16`)
  - `asr.enc.subs.pw2.{weight,bias}` `[256, 256, 1, 1]` (`LUT6_PGC16`) / `[256]` (`FP16`)
  - `asr.enc.subs.out.{weight,bias}` `[512, 2560]` (`LUT6_PGC16`) / `[512]` (`FP16`)
- **Encoder Layers `i = 0..16` (35 tensors/layer × 17 = 595 tensors):**
  - `asr.enc.layers.{i}.norm_ffn1.{weight,bias}` `[512]` (`FP16` LayerNorm `eps=1e-5`)
  - `asr.enc.layers.{i}.ffn1.linear1.{weight,bias}` `[2048, 512]` / `[2048]` (SiLU), `ffn1.linear2.{weight,bias}` `[512, 2048]` / `[512]` (0.5 residual scale; mixed `LUT4_PGC16` / `LUT6_PGC16` per Core ML partition)
  - `asr.enc.layers.{i}.norm_self_att.{weight,bias}` `[512]` (`FP16`)
  - `asr.enc.layers.{i}.self_attn.{q,k,v,o}.{weight,bias}` `[512, 512]` / `[512]` (mixed `LUT4_PGC16` / `LUT6_PGC16`)
  - `asr.enc.layers.{i}.self_attn.pos_proj` `[8, 64, 375]` (`FP16`): precomputed `linear_pos(pos_emb)` for `T_max = 188` (`2*188 - 1 = 375` relative offsets, matching Core ML constant-folded `var_{393+174*i}_to_fp16` with `0.0` diff and eliminating 17 runtime matmuls). For any chunk of `T <= 188` encoder frames, slice along axis 2 at `[188 - T .. 187 + T)` (length `2*T - 1`, zero-offset centered at index `187`).
  - `asr.enc.layers.{i}.self_attn.pos_bias_u` `[8, 64]` (`FP16`), `pos_bias_v` `[8, 64]` (`FP16`)
  - `asr.enc.layers.{i}.norm_conv.{weight,bias}` `[512]` (`FP16`)
  - `asr.enc.layers.{i}.conv.pw1.{weight,bias}` `[1024, 512, 1]` (`LUT6_PGC16`) / `[1024]` (`FP16`, GLU)
  - `asr.enc.layers.{i}.conv.dw.{weight,bias}` `[512, 1, 9]` / `[512]` (`FP16`, `KBIN_TENSOR_FLAG_BN_FOLDED`, SiLU)
  - `asr.enc.layers.{i}.conv.pw2.{weight,bias}` `[512, 512, 1]` (`LUT6_PGC16`) / `[512]` (`FP16`)
  - `asr.enc.layers.{i}.norm_ffn2.{weight,bias}` `[512]` (`FP16`)
  - `asr.enc.layers.{i}.ffn2.linear1.{weight,bias}` `[2048, 512]` / `[2048]`, `ffn2.linear2.{weight,bias}` `[512, 2048]` / `[512]`
  - `asr.enc.layers.{i}.norm_out.{weight,bias}` `[512]` (`FP16`)
- **TDT Prediction Network / LSTM Decoder (4 tensors, `INT8_SYM_PC`, canonical `[i, f, g, o]` gate order):**
  - `asr.dec.embed.weight` `[1025, 640]` (`KBIN_DTYPE_INT8_SYM_PC`, row 1024 = `blank_as_pad` zeros)
  - `asr.dec.lstm.weight_ih` `[2560, 640]` (`KBIN_DTYPE_INT8_SYM_PC`, `KBIN_TENSOR_FLAG_LSTM_IFGO`)
  - `asr.dec.lstm.weight_hh` `[2560, 640]` (`KBIN_DTYPE_INT8_SYM_PC`, `KBIN_TENSOR_FLAG_LSTM_IFGO`)
  - `asr.dec.lstm.bias` `[2560]` (`FP16`, `KBIN_TENSOR_FLAG_LSTM_IFGO`, pre-folded `bias_ih + bias_hh`)
  - **Exporter rule (Core ML → `.kbin`):** Core ML `mil.lstm` orders gates as `[i, f, o, g]`; swap gate row blocks `[2*640 : 3*640]` and `[3*640 : 4*640]` (both scales and int8 rows, plus bias) to emit canonical `[i, f, g, o]` with `0.0` loss.
- **Lean TDT Joint Network (6 tensors, `INT8_SYM_PC`, ReLU activation):**
  - `asr.joint.enc.{weight,bias}` `[640, 512]` (`KBIN_DTYPE_INT8_SYM_PC`) / `[640]` (`FP16`)
  - `asr.joint.pred.{weight,bias}` `[640, 640]` (`KBIN_DTYPE_INT8_SYM_PC`) / `[640]` (`FP16`)
  - `asr.joint.out.{weight,bias}` `[1030, 640]` (`KBIN_DTYPE_INT8_SYM_PC`) / `[1030]` (`FP16`, `[0..1023]` vocab, `1024` blank, `[1025..1029]` TDT durations `[0, 1, 2, 3, 4]`)

### 5.3 Kirinki-Edit-14M (`edit.*`, in `KBIN_MODEL_KIRINKI_EDIT_14M` or `KBIN_MODEL_KIRINKI_110M_EDIT_BUNDLE`)

**201 active tensors** (`75 LUT4_PGC16` + `126 FP16`; exact GELU `0.5 * x * (1 + erf(x / sqrt(2)))`; post-LN `LayerNorm` with `eps = 1e-12`):

- **Assets:** `edit.config` (`KBIN_ASSET_EDIT_CONFIG`, `max_position_embeddings = 192`, `type_vocab_size = 1`), `edit.vocab` (`KBIN_ASSET_WORDPIECE_VOCAB`, 30,522 uncased tokens).
- **Embeddings (7 tensors):**
  - `edit.emb.word.weight` `[30528, 128]` (`LUT4_PGC16`, `KBIN_TENSOR_FLAG_PADDED_OUT_C`)
  - `edit.emb.pos.weight` `[192, 128]` (`FP16`, Core ML sliced to `seq_len = 192`; runtime also accepts `[512, 128]`)
  - `edit.emb.tok_type.weight` `[1, 128]` (`FP16`, segment-0 vector broadcast across positions; runtime also accepts `[2, 128]` indexing row `0`)
  - `edit.emb.norm.{weight,bias}` `[128]` (`FP16`)
  - `edit.emb.proj.{weight,bias}` `[256, 128]` (`LUT4_PGC16`) / `[256]` (`FP16`)
- **Encoder Layers `i = 0..11` (16 tensors/layer × 12 = 192 tensors):**
  - `edit.layers.{i}.attn.{q,k,v,o}.{weight,bias}` `[256, 256]` (`LUT4_PGC16`) / `[256]` (`FP16`)
  - `edit.layers.{i}.attn.norm.{weight,bias}` `[256]` (`FP16`)
  - `edit.layers.{i}.ffn.inter.{weight,bias}` `[1024, 256]` (`LUT4_PGC16`) / `[1024]` (`FP16`, exact GELU)
  - `edit.layers.{i}.ffn.out.{weight,bias}` `[256, 1024]` (`LUT4_PGC16`) / `[256]` (`FP16`)
  - `edit.layers.{i}.ffn.norm.{weight,bias}` `[256]` (`FP16`)
- **Token Classification Head (2 tensors):**
  - `edit.classifier.{weight,bias}` `[16, 256]` (`LUT4_PGC16`) / `[16]` (`FP16`)

**Combined 110M + Edit-14M Bundle Total:** **818 tensors** (`176 LUT4_PGC16`, `72 LUT6_PGC16`, `6 INT8_SYM_PC`, `564 FP16`), `82.32 MB` (`78.51 MiB`) raw, `75.77 MB` (`72.26 MiB`) DEFLATE-1 ZIP (`< 73.87 MiB` Core ML v2 ZIP).

---

## 6. Hugging Face Distribution Layout & Deterministic ZIP Packaging

Portable archives live under `portable/` in the existing Hugging Face repositories:

| Model Family | HF Repo | Archive Path | Extracted File | Target ZIP Size |
|---|---|---|---|---:|
| **Kirinki-110M v2 + Edit-14M** | `FeanorLabs/Kirinki-110M` | `portable/kirinki-110m-v2-719d142a0191ac46.zip` | `kirinki-110m-v2.kbin` | `75.77 MB` (`72.26 MiB`) |
| **Kirinki-Global** | `FeanorLabs/Kirinki-Global` | `portable/kirinki-global-v1.zip` | `kirinki-global-v1.kbin` | `~133–135 MB` |

- Deterministic ZIP rules (matching `package_r2_archives.py`): fixed timestamp `(2026, 1, 1, 0, 0, 0)`, `create_system = 3`, permissions `0o644`, sorted entries, `ZIP_DEFLATED` (`compresslevel = 1` or `6`, recorded alongside SHA-256 and raw/zip byte counts in `portable/manifest.json`).
- Android Play Asset Delivery / APK packaging MAY store the unpacked `.kbin` uncompressed (`android:extractNativeLibs` / `noCompress "kbin"`) and open it directly via `kirinki_*_open_fd(afd.fd, afd.startOffset, afd.length, ...)` with zero extraction copy whenever `afd.startOffset % 64 == 0` (if `afd.startOffset` is not 64-byte aligned, pass `use_mmap = 0` or align assets to 64B/4KB via `zipalign`).

---

## 7. C ABI Overview (`kirinki.h`)

[`cpp/include/kirinki.h`](../cpp/include/kirinki.h) freezes the stable C11/C++20 runtime API:

- **Handles:** `kirinki_global_t*`, `kirinki_110m_t*`, `kirinki_edit_t*`, each supporting `*_open(path)`, `*_open_fd(fd, offset, size)`, `*_open_memory(ptr, size)`, `*_memory_stats(...)`, and `*_destroy(...)`.
- **Profiles:** `KIRINKI_PROFILE_MAIN_APP_15S` (15 s / 2 s overlap) and `KIRINKI_PROFILE_KEYBOARD_RESIDENT_5S` (5 s / 1 s overlap, minimal resident scratch heap).
- **Audio inputs:** Both 16 kHz mono `float` (`*_transcribe_f32`) and `int16_t` (`*_transcribe_i16`), plus `kirinki_global_transcribe_chunk_f32` for host-driven chunking.
- **Chunk-1 LID hook:** `kirinki_lid_fn` in `kirinki_global_options_t` lets Android inject `Core12LanguageIdentifier` or ML Kit after Chunk 1 in `>5 s` auto-LID keyboard mode.
- **Standalone tools:** `kirinki_edit_run(...)` and `kirinki_itn_format(...)`.
- **Diagnostics:** `kirinki_status_t`, thread-local `kirinki_last_error()`, `kirinki_version()`, `kirinki_isa_info()`, and per-handle `kirinki_memory_stats_t`.
