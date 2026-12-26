/*
 * kbin_format.h — Portable Kirinki Binary Weight Container (.kbin v1)
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 *
 * Single-file, little-endian, 64-byte aligned, read-only mmap weight container
 * shared by both Kirinki model families:
 *   - Kirinki-Global (CohereAsrV2: 24L FastConformer + 4L GQA Transformer,
 *     16,384 vocab, tied embed/lm_head via zero-copy offset aliasing)
 *   - Kirinki-110M + Kirinki-Edit-14M (17L FastConformer-TDT-CTC + 1L 640d LSTM
 *     + Lean Joint + 12L ELECTRA-small 16-class word-edit tagger)
 *
 * All LUT weights use ARM64 NEON-optimized pre-split byte LUTs ([lo[K], hi[K]]
 * per 16-channel group) and 16-lane block-planar bit-packing for lut2/3/4/6
 * with zero padding overhead and zero runtime shuffle/deinterleave cost.
 *
 * Full normative specification: docs/portable-kbin-spec.md
 */

#ifndef KIRINKI_KBIN_FORMAT_H
#define KIRINKI_KBIN_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/* Compile-time assertion helper (C11 / C++11+)                               */
/* ========================================================================== */

#if defined(__cplusplus)
#define KBIN_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define KBIN_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define KBIN_STATIC_ASSERT(cond, msg) \
    typedef char kbin_static_assert_##__LINE__[(cond) ? 1 : -1]
#endif

/* ========================================================================== */
/* Format Magic, Version, and Alignment Constants                             */
/* ========================================================================== */

/** Little-endian ASCII "KBIN" (bytes 'K', 'B', 'I', 'N' in memory). */
#define KBIN_MAGIC               0x4E49424Bu
#define KBIN_VERSION_MAJOR       1u
#define KBIN_VERSION_MINOR       0u

/** Mandatory byte alignment for all tables, asset payloads, and tensor blobs. */
#define KBIN_ALIGNMENT           64u

#define KBIN_HEADER_SIZE         128u
#define KBIN_ASSET_DESC_SIZE     64u
#define KBIN_TENSOR_DESC_SIZE    96u
#define KBIN_DEFAULT_GROUP_SIZE  16u

/** SIMD block-planar packing geometry per LUT bit-width. */
#define KBIN_LUT2_BLOCK_ELEMS    64u
#define KBIN_LUT2_BLOCK_BYTES    16u
#define KBIN_LUT3_BLOCK_ELEMS    128u
#define KBIN_LUT3_BLOCK_BYTES    48u
#define KBIN_LUT4_BLOCK_ELEMS    32u
#define KBIN_LUT4_BLOCK_BYTES    16u
#define KBIN_LUT6_BLOCK_ELEMS    64u
#define KBIN_LUT6_BLOCK_BYTES    48u

/** FNV-1a 64-bit hash constants for canonical tensor name hashes. */
#define KBIN_FNV1A64_OFFSET      UINT64_C(0xCBF29CE484222325)
#define KBIN_FNV1A64_PRIME       UINT64_C(0x00000100000001B3)

/* ========================================================================== */
/* Enumerations                                                               */
/* ========================================================================== */

typedef enum kbin_model_kind_t {
    KBIN_MODEL_UNKNOWN                = 0,
    /** 24L FastConformer + 4L GQA Transformer decoder (12-lang + verbatim/clean). */
    KBIN_MODEL_KIRINKI_GLOBAL         = 1,
    /** Standalone 17L FastConformer-TDT-CTC + 1L 640d LSTM + Lean Joint (English). */
    KBIN_MODEL_KIRINKI_110M           = 2,
    /** Standalone 12L ELECTRA-small 16-class word-edit tagger. */
    KBIN_MODEL_KIRINKI_EDIT_14M       = 3,
    /** Single-file English stack: Kirinki-110M (asr.*) + Kirinki-Edit-14M (edit.*). */
    KBIN_MODEL_KIRINKI_110M_EDIT_BUNDLE = 4
} kbin_model_kind_t;

typedef enum kbin_header_flags_t {
    KBIN_FLAG_HAS_SHA256       = (1u << 0), /**< header.content_sha256 is valid. */
    KBIN_FLAG_HAS_EDIT_14M     = (1u << 1), /**< Contains edit.* tensors + edit assets. */
    KBIN_FLAG_HAS_TIED_ALIASES = (1u << 2), /**< Contains tied tensor offset aliases. */
    KBIN_FLAG_BN_FOLDED        = (1u << 3), /**< BatchNorm1d folded into depthwise Conv1d. */
    KBIN_FLAG_NEON_SPLIT_LUT   = (1u << 4)  /**< Mandatory v1: [lut_lo[K], lut_hi[K]] LUTs. */
} kbin_header_flags_t;

typedef enum kbin_asset_kind_t {
    KBIN_ASSET_METADATA_JSON   = 1, /**< Informational UTF-8 JSON provenance blob. */
    KBIN_ASSET_GLOBAL_CONFIG   = 2, /**< Binary kbin_global_config_t (128 B). */
    KBIN_ASSET_110M_CONFIG     = 3, /**< Binary kbin_110m_config_t (128 B). */
    KBIN_ASSET_EDIT_CONFIG     = 4, /**< Binary kbin_edit_config_t (64 B). */
    KBIN_ASSET_SP_VOCAB        = 5, /**< Compact binary SentencePiece decode table. */
    KBIN_ASSET_WORDPIECE_VOCAB = 6, /**< Pre-sorted binary WordPiece vocab table. */
    KBIN_ASSET_MEL_FRONTEND    = 7  /**< Binary kbin_mel_frontend_header_t + optional fb/win. */
} kbin_asset_kind_t;

typedef enum kbin_dtype_t {
    KBIN_DTYPE_FP32        = 1,  /**< Dense IEEE-754 binary32, little-endian. */
    KBIN_DTYPE_FP16        = 2,  /**< Dense IEEE-754 binary16, little-endian. */
    KBIN_DTYPE_BF16        = 3,  /**< Reserved: bfloat16. */
    KBIN_DTYPE_INT8        = 4,  /**< Reserved: dense signed 8-bit integer. */
    KBIN_DTYPE_INT32       = 5,  /**< Dense signed 32-bit integer, little-endian. */

    /**
     * Per-grouped-channel k-means LUT palettization (axis=0, group_size=16).
     *   data_offset -> pre-split FP16 LUT: num_groups * [lo[K], hi[K]] bytes
     *   aux_offset  -> row-major SIMD block-planar packed indices
     */
    KBIN_DTYPE_LUT2_PGC16  = 10, /**< 2-bit LUT (K=4),  8 B/grp LUT,  Block-64  (16 B). */
    KBIN_DTYPE_LUT3_PGC16  = 11, /**< 3-bit LUT (K=8),  16 B/grp LUT, Block-128 (48 B). */
    KBIN_DTYPE_LUT4_PGC16  = 12, /**< 4-bit LUT (K=16), 32 B/grp LUT, Block-32  (16 B). */
    KBIN_DTYPE_LUT6_PGC16  = 13, /**< 6-bit LUT (K=64), 128 B/grp LUT, Block-64 (48 B). */
    KBIN_DTYPE_LUT8_PGC16  = 14, /**< Reserved: 8-bit LUT (K=256). */

    /**
     * Symmetric per-channel INT8 quantization along axis=0 (arbitrary out_channels,
     * e.g. Kirinki-110M Decoder embed [1025, 640] and Joint out [1030, 640]).
     *   data_offset -> uint16_t fp16_scales[shape[0]] (shape[0] * 2 bytes)
     *   aux_offset  -> int8_t   weights[shape[0] * row_elems] (row-major)
     *   dequant(r, c) = fp16_to_f32(scales[r]) * (float)weights[r * row_elems + c]
     */
    KBIN_DTYPE_INT8_SYM_PC = 20
} kbin_dtype_t;

typedef enum kbin_tensor_flags_t {
    KBIN_TENSOR_FLAG_ALIASED      = (1u << 0), /**< Shares data_offset/aux_offset with primary tensor. */
    KBIN_TENSOR_FLAG_BN_FOLDED    = (1u << 1), /**< BatchNorm1d pre-folded in FP32 into Conv1d. */
    KBIN_TENSOR_FLAG_PADDED_OUT_C = (1u << 2), /**< dim 0 padded to mult-of-16 (e.g., 30522 -> 30528). */
    KBIN_TENSOR_FLAG_LSTM_IFGO    = (1u << 3)  /**< LSTM gates in canonical [i, f, g, o] order. */
} kbin_tensor_flags_t;

typedef enum kbin_sp_vocab_flags_t {
    KBIN_SP_FLAG_BYTE_FALLBACK_HEX   = (1u << 0), /**< Supports <0xXX> UTF-8 byte fallback pieces. */
    KBIN_SP_FLAG_STRIP_LEADING_SPACE = (1u << 1)  /**< Strip leading ASCII space after ▁ replace. */
} kbin_sp_vocab_flags_t;

typedef enum kbin_mel_flags_t {
    KBIN_MEL_FLAG_HAS_FB_F32     = (1u << 0), /**< Asset includes FP32 mel filterbank [n_mels, n_freq_bins]. */
    KBIN_MEL_FLAG_HAS_WINDOW_F32 = (1u << 1), /**< Asset includes FP32 window [win_length]. */
    KBIN_MEL_FLAG_SLANEY_NORM    = (1u << 2), /**< Slaney scale & area normalization. */
    KBIN_MEL_FLAG_PERIODIC_HANN  = (1u << 3), /**< 0 = symmetric Hann (periodic=False); 1 = periodic. */
    KBIN_MEL_FLAG_FEAT_LEN_FLOOR = (1u << 4), /**< 1 = min(t_mel, n_samples / hop) (Global); 0 = t_mel (110M). */
    KBIN_MEL_FLAG_REFLECT_PAD    = (1u << 5)  /**< 1 = STFT reflect padding (110M); 0 = zero/constant pad (Global). */
} kbin_mel_flags_t;

typedef enum kbin_validate_err_t {
    KBIN_VALID_OK                 =   0,
    KBIN_VALID_ERR_NULL           =  -1,
    KBIN_VALID_ERR_TOO_SMALL      =  -2,
    KBIN_VALID_ERR_BAD_MAGIC      =  -3,
    KBIN_VALID_ERR_BAD_VERSION    =  -4,
    KBIN_VALID_ERR_BAD_SIZES      =  -5,
    KBIN_VALID_ERR_BAD_ALIGNMENT  =  -6,
    KBIN_VALID_ERR_OUT_OF_BOUNDS  =  -7,
    KBIN_VALID_ERR_MISSING_FLAG   =  -8,
    KBIN_VALID_ERR_BAD_MODEL_KIND =  -9,
    KBIN_VALID_ERR_SECTION_ORDER  = -10
} kbin_validate_err_t;

/* ========================================================================== */
/* Binary Container Structures (Little-Endian, Zero Implicit Padding)         */
/* ========================================================================== */

/** 128-byte .kbin v1 file header at byte offset 0. */
typedef struct kbin_header_t {
    uint32_t magic;                /* 0x00: KBIN_MAGIC (0x4E49424B) */
    uint16_t version_major;        /* 0x04: KBIN_VERSION_MAJOR (1) */
    uint16_t version_minor;        /* 0x06: KBIN_VERSION_MINOR (0) */
    uint32_t header_size;          /* 0x08: 128 */
    uint32_t model_kind;           /* 0x0C: kbin_model_kind_t */
    uint64_t flags;                /* 0x10: kbin_header_flags_t bitmask */
    uint64_t file_size;            /* 0x18: exact total file size (multiple of 64) */

    uint64_t assets_offset;        /* 0x20: 64B-aligned offset to kbin_asset_desc_t[num_assets] */
    uint32_t num_assets;           /* 0x28: number of embedded assets */
    uint32_t asset_desc_size;      /* 0x2C: 64 */

    uint64_t tensors_offset;       /* 0x30: 64B-aligned offset to kbin_tensor_desc_t[num_tensors] */
    uint32_t num_tensors;          /* 0x38: number of tensor descriptors (incl. tied aliases) */
    uint32_t tensor_desc_size;     /* 0x3C: 96 */

    uint64_t strings_offset;       /* 0x40: 64B-aligned offset to NUL-terminated UTF-8 strings */
    uint64_t strings_size;         /* 0x48: exact unpadded byte length of string table */

    uint64_t payload_offset;       /* 0x50: 64B-aligned start of binary payload region */
    uint64_t unique_payload_bytes; /* 0x58: informational sum of unique payload bytes */

    /** SHA-256 over [0..file_size) with bytes [0x60..0x80) treated as 0x00. */
    uint8_t  content_sha256[32];   /* 0x60 */
} kbin_header_t;

KBIN_STATIC_ASSERT(sizeof(kbin_header_t) == KBIN_HEADER_SIZE, "kbin_header_t must be 128 bytes");
KBIN_STATIC_ASSERT(offsetof(kbin_header_t, content_sha256) == 0x60, "content_sha256 offset must be 0x60");

/** 64-byte embedded asset descriptor (sorted lexicographically by asset name). */
typedef struct kbin_asset_desc_t {
    uint32_t kind;        /* 0x00: kbin_asset_kind_t */
    uint32_t name_offset; /* 0x04: byte offset into string table (NUL-terminated) */
    uint32_t name_length; /* 0x08: UTF-8 byte length excluding NUL */
    uint32_t flags;       /* 0x0C: asset-specific flags (0 if unused) */
    uint64_t data_offset; /* 0x10: 64B-aligned file offset to asset payload */
    uint64_t data_bytes;  /* 0x18: exact unpadded asset payload byte length */
    uint8_t  sha256[32];  /* 0x20: SHA-256 of asset payload (or all-zero if omitted) */
} kbin_asset_desc_t;

KBIN_STATIC_ASSERT(sizeof(kbin_asset_desc_t) == KBIN_ASSET_DESC_SIZE, "kbin_asset_desc_t must be 64 bytes");
KBIN_STATIC_ASSERT(offsetof(kbin_asset_desc_t, sha256) == 0x20, "asset sha256 offset must be 0x20");

/**
 * 96-byte tensor descriptor (sorted lexicographically by canonical tensor name).
 *
 * Payload semantics by dtype:
 *   - Dense (FP32, FP16, INT32):
 *       data_offset / data_bytes = 64B-aligned dense row-major elements.
 *       aux_offset = 0, aux_bytes = 0, group_size = 0, lut_bits = 0, num_groups = 0.
 *   - Palettized LUT (LUT2/3/4/6_PGC16):
 *       data_offset / data_bytes = 64B-aligned pre-split FP16 LUT ([lo[K], hi[K]] per group).
 *       aux_offset  / aux_bytes  = 64B-aligned row-major SIMD block-planar packed indices.
 *       quant_axis = 0, group_size = 16, num_groups = ceil(shape[0] / 16).
 *   - Symmetric per-channel INT8 (INT8_SYM_PC):
 *       data_offset / data_bytes = 64B-aligned uint16_t FP16 scales[shape[0]].
 *       aux_offset  / aux_bytes  = 64B-aligned int8_t weights[shape[0] * row_elems].
 *       quant_axis = 0, group_size = 1, lut_bits = 8, num_groups = shape[0].
 *
 * Tied-weight aliasing:
 *   An aliased tensor (e.g. Kirinki-Global dec.lm_head.weight -> dec.embed.weight)
 *   sets KBIN_TENSOR_FLAG_ALIASED and stores the EXACT same (data_offset, data_bytes,
 *   aux_offset, aux_bytes) as the primary tensor. Zero duplicated bytes in file or mmap.
 */
typedef struct kbin_tensor_desc_t {
    uint64_t name_hash;        /* 0x00: kbin_fnv1a64(name, name_length) */
    uint32_t name_offset;      /* 0x08: byte offset into string table (NUL-terminated) */
    uint32_t name_length;      /* 0x0C: UTF-8 byte length excluding NUL */
    uint16_t dtype;            /* 0x10: kbin_dtype_t */
    uint8_t  ndim;             /* 0x12: 1..4 */
    uint8_t  quant_axis;       /* 0x13: 0 for axis-0 pgc16 / int8_sym_pc; 0 for dense */
    uint16_t group_size;       /* 0x14: 16 for pgc16; 1 for int8_sym_pc; 0 for dense */
    uint16_t lut_bits;         /* 0x16: 2/3/4/6 for LUT; 8 for int8_sym_pc; 0 for dense */
    uint32_t flags;            /* 0x18: kbin_tensor_flags_t bitmask */
    uint32_t num_groups;       /* 0x1C: ceil(shape[0]/group_size) for quant; 0 for dense */
    uint32_t shape[4];         /* 0x20: [d0, d1, d2, d3]; unused trailing dims = 1 */
    uint32_t row_stride_bytes; /* 0x30: exact byte stride per dim-0 row (0 for 1D dense) */
    uint32_t reserved0;        /* 0x34: must be 0 */
    uint64_t data_offset;      /* 0x38: 64B-aligned file offset (dense OR LUT/scales) */
    uint64_t data_bytes;       /* 0x40: exact unpadded byte size at data_offset */
    uint64_t aux_offset;       /* 0x48: 64B-aligned file offset (packed indices/int8, or 0) */
    uint64_t aux_bytes;        /* 0x50: exact unpadded byte size at aux_offset (or 0) */
    uint64_t reserved1;        /* 0x58: must be 0 */
} kbin_tensor_desc_t;

KBIN_STATIC_ASSERT(sizeof(kbin_tensor_desc_t) == KBIN_TENSOR_DESC_SIZE, "kbin_tensor_desc_t must be 96 bytes");
KBIN_STATIC_ASSERT(offsetof(kbin_tensor_desc_t, data_offset) == 0x38, "tensor data_offset must be 0x38");
KBIN_STATIC_ASSERT(offsetof(kbin_tensor_desc_t, aux_offset) == 0x48, "tensor aux_offset must be 0x48");

/* ========================================================================== */
/* Embedded Binary Asset Structures                                           */
/* ========================================================================== */

/** Binary config asset for Kirinki-Global (asset name "global.config", 128 B). */
typedef struct kbin_global_config_t {
    uint32_t struct_size;              /* 0x00: 128 */
    uint32_t enc_hidden_size;          /* 0x04: 768 */
    uint32_t enc_num_layers;           /* 0x08: 24 */
    uint32_t enc_num_heads;            /* 0x0C: 8 */
    uint32_t enc_intermediate_size;    /* 0x10: 2304 */
    uint32_t enc_conv_kernel_size;     /* 0x14: 9 */
    uint32_t enc_subsampling_factor;   /* 0x18: 8 */
    uint32_t enc_subsampling_channels; /* 0x1C: 256 */
    uint32_t enc_num_mel_bins;         /* 0x20: 128 */
    float    enc_ffn_residual_scale;   /* 0x24: 0.5f */
    float    enc_rms_norm_eps;         /* 0x28: 2.44140625e-10f (2^-32) */
    float    enc_rope_theta;           /* 0x2C: 10000.0f */

    uint32_t dec_vocab_size;           /* 0x30: 16384 */
    uint32_t dec_hidden_size;          /* 0x34: 1024 */
    uint32_t dec_num_layers;           /* 0x38: 4 */
    uint32_t dec_num_heads;            /* 0x3C: 8 */
    uint32_t dec_num_kv_heads;         /* 0x40: 4 */
    uint32_t dec_head_dim;             /* 0x44: 128 */
    uint32_t dec_intermediate_size;    /* 0x48: 3072 */
    uint32_t dec_cache_len;            /* 0x4C: 352 */
    float    dec_rms_norm_eps;         /* 0x50: 2.44140625e-10f */
    float    dec_rope_theta;           /* 0x54: 10000.0f */

    uint32_t decoder_start_id;         /* 0x58: 13764 */
    uint32_t bos_id;                   /* 0x5C: 4 */
    uint32_t eos_id;                   /* 0x60: 3 */
    uint32_t pad_id;                   /* 0x64: 2 */
    uint32_t prompt_prefix_ids[4];     /* 0x68: {13764, 7, 4, 5} */
    uint32_t mode_verbatim_id;         /* 0x78: 221 */
    uint32_t mode_clean_id;            /* 0x7C: 222 */
} kbin_global_config_t;

KBIN_STATIC_ASSERT(sizeof(kbin_global_config_t) == 128u, "kbin_global_config_t must be 128 bytes");

/** Binary config asset for Kirinki-110M ASR (asset name "asr.config", 128 B). */
typedef struct kbin_110m_config_t {
    uint32_t struct_size;              /* 0x00: 128 */
    uint32_t sample_rate;              /* 0x04: 16000 */
    uint32_t max_audio_samples;        /* 0x08: 240000 (15.0 s) */
    uint32_t chunk_step_samples;       /* 0x0C: 208000 (13.0 s -> 2.0 s overlap) */
    uint32_t enc_feat_in;              /* 0x10: 80 */
    uint32_t enc_d_model;              /* 0x14: 512 */
    uint32_t enc_num_layers;           /* 0x18: 17 */
    uint32_t enc_num_heads;            /* 0x1C: 8 */
    uint32_t enc_ffn_dim;              /* 0x20: 2048 */
    uint32_t enc_conv_kernel_size;     /* 0x24: 9 */
    uint32_t enc_subsampling_factor;   /* 0x28: 8 */
    uint32_t enc_subsampling_channels; /* 0x2C: 256 */
    float    enc_layer_norm_eps;       /* 0x30: 1e-5f */
    float    enc_ffn_residual_scale;   /* 0x34: 0.5f */
    float    frame_duration_sec;       /* 0x38: 0.08f */
    uint32_t enc_flags;                /* 0x3C: bit 0=xscaling(0), bit 1=untie_biases(1) */

    uint32_t vocab_size;               /* 0x40: 1024 */
    uint32_t blank_id;                 /* 0x44: 1024 */
    uint32_t dec_pred_layers;          /* 0x48: 1 */
    uint32_t dec_pred_hidden;          /* 0x4C: 640 */
    uint32_t joint_hidden;             /* 0x50: 640 */
    uint32_t num_tdt_durations;        /* 0x54: 5 */
    uint32_t tdt_durations[8];         /* 0x58: {0, 1, 2, 3, 4, 0, 0, 0} */
    uint32_t max_symbols_per_step;     /* 0x78: 10 */
    uint32_t enc_pos_proj_len;         /* 0x7C: 375 (2*188 - 1 precomputed RelPos table; 0 if dynamic) */
} kbin_110m_config_t;

KBIN_STATIC_ASSERT(sizeof(kbin_110m_config_t) == 128u, "kbin_110m_config_t must be 128 bytes");

/** Binary config asset for Kirinki-Edit-14M (asset name "edit.config", 64 B). */
typedef struct kbin_edit_config_t {
    uint32_t struct_size;              /* 0x00: 64 */
    uint32_t vocab_size;               /* 0x04: 30522 */
    uint32_t padded_vocab_size;        /* 0x08: 30528 */
    uint32_t embedding_size;           /* 0x0C: 128 */
    uint32_t hidden_size;              /* 0x10: 256 */
    uint32_t num_layers;               /* 0x14: 12 */
    uint32_t num_heads;                /* 0x18: 4 */
    uint32_t intermediate_size;        /* 0x1C: 1024 */
    uint32_t max_position_embeddings;  /* 0x20: 192 (Core ML export) or 512 (full PyTorch) */
    uint32_t type_vocab_size;          /* 0x24: 1 (single-segment Core ML) or 2 */
    uint32_t seq_len;                  /* 0x28: 192 */
    uint32_t num_labels;               /* 0x2C: 16 */
    float    layer_norm_eps;           /* 0x30: 1e-12f */
    float    default_delete_threshold; /* 0x34: 0.65f */
    uint32_t retention_min_alnum;      /* 0x38: 60 */
    float    retention_min_share;      /* 0x3C: 0.50f */
} kbin_edit_config_t;

KBIN_STATIC_ASSERT(sizeof(kbin_edit_config_t) == 64u, "kbin_edit_config_t must be 64 bytes");

/**
 * Compact binary SentencePiece decode table (asset "global.vocab" or "asr.vocab").
 * Immediately followed by:
 *   1. uint8_t  is_special[align4(vocab_size)]    (1 = skip on decode, 0 = emit)
 *   2. uint32_t piece_offsets[vocab_size + 1]     (byte offsets into utf8_blob)
 *   3. uint8_t  utf8_blob[text_bytes]             (raw UTF-8 pieces, no NUL required)
 */
typedef struct kbin_sp_vocab_header_t {
    uint32_t vocab_size;    /* 0x00: 16384 (Global) or 1024 (110M) */
    uint32_t flags;         /* 0x04: kbin_sp_vocab_flags_t */
    uint32_t offsets_bytes; /* 0x08: (vocab_size + 1) * 4 */
    uint32_t text_bytes;    /* 0x0C: byte length of utf8_blob */
} kbin_sp_vocab_header_t;

KBIN_STATIC_ASSERT(sizeof(kbin_sp_vocab_header_t) == 16u, "kbin_sp_vocab_header_t must be 16 bytes");

/**
 * Pre-sorted binary WordPiece vocabulary (asset "edit.vocab").
 * Enables zero-heap mmap O(log V) binary search at inference time.
 * Layout starting from asset base:
 *   - 0x00:                 kbin_wp_vocab_header_t (32 B)
 *   - 0x20:                 uint32_t id_offsets[vocab_size + 1] (byte offsets into utf8_blob)
 *   - sorted_index_offset:  uint32_t sorted_ids[vocab_size] (lexicographically sorted by UTF-8 bytes)
 *   - text_offset:          uint8_t  utf8_blob[text_bytes]
 */
typedef struct kbin_wp_vocab_header_t {
    uint32_t vocab_size;          /* 0x00: 30522 */
    uint32_t pad_id;              /* 0x04: 0 */
    uint32_t unk_id;              /* 0x08: 100 */
    uint32_t cls_id;              /* 0x0C: 101 */
    uint32_t sep_id;              /* 0x10: 102 */
    uint32_t sorted_index_offset; /* 0x14: byte offset from asset start to sorted_ids */
    uint32_t text_offset;         /* 0x18: byte offset from asset start to utf8_blob */
    uint32_t text_bytes;          /* 0x1C: byte length of utf8_blob */
} kbin_wp_vocab_header_t;

KBIN_STATIC_ASSERT(sizeof(kbin_wp_vocab_header_t) == 32u, "kbin_wp_vocab_header_t must be 32 bytes");

/**
 * Mel spectrogram frontend asset (asset "global.mel" or "asr.mel").
 * Optional FP32 filterbank [n_mels, n_freq_bins] and Hann window [win_length]
 * follow at 64B-aligned byte offsets relative to the asset start.
 */
typedef struct kbin_mel_frontend_header_t {
    uint32_t struct_size;    /* 0x00: 64 */
    uint32_t sample_rate;    /* 0x04: 16000 */
    uint32_t n_fft;          /* 0x08: 512 */
    uint32_t win_length;     /* 0x0C: 400 */
    uint32_t hop_length;     /* 0x10: 160 */
    uint32_t n_mels;         /* 0x14: 128 (Global) or 80 (110M) */
    uint32_t n_freq_bins;    /* 0x18: 257 */
    uint32_t flags;          /* 0x1C: kbin_mel_flags_t */
    float    preemphasis;    /* 0x20: 0.97f */
    float    log_zero_guard; /* 0x24: 5.960464477539063e-8f (2^-24) */
    float    norm_eps;       /* 0x28: 1e-5f */
    float    fmin;           /* 0x2C: 0.0f */
    float    fmax;           /* 0x30: 8000.0f */
    float    dither;         /* 0x34: 0.0f */
    uint32_t fb_offset;      /* 0x38: 64B-aligned offset from asset start (0 if analytical) */
    uint32_t window_offset;  /* 0x3C: 64B-aligned offset from asset start (0 if analytical) */
} kbin_mel_frontend_header_t;

KBIN_STATIC_ASSERT(sizeof(kbin_mel_frontend_header_t) == 64u, "kbin_mel_frontend_header_t must be 64 bytes");

/* ========================================================================== */
/* Normative Inline Formula & Bit-Unpacking Helpers (Single Source of Truth)  */
/* ========================================================================== */

static inline uint64_t kbin_align_up(uint64_t v, uint64_t align) {
    return (v + (align - 1u)) & ~(align - 1u);
}

static inline uint64_t kbin_fnv1a64(const char* data, size_t len) {
    uint64_t h = KBIN_FNV1A64_OFFSET;
    size_t i;
    for (i = 0; i < len; ++i) {
        h ^= (uint64_t)(uint8_t)data[i];
        h *= KBIN_FNV1A64_PRIME;
    }
    return h;
}

static inline int kbin_dtype_is_lut(uint16_t dtype) {
    return dtype == KBIN_DTYPE_LUT2_PGC16
        || dtype == KBIN_DTYPE_LUT3_PGC16
        || dtype == KBIN_DTYPE_LUT4_PGC16
        || dtype == KBIN_DTYPE_LUT6_PGC16;
}

static inline uint16_t kbin_dtype_lut_bits(uint16_t dtype) {
    switch (dtype) {
        case KBIN_DTYPE_LUT2_PGC16: return 2u;
        case KBIN_DTYPE_LUT3_PGC16: return 3u;
        case KBIN_DTYPE_LUT4_PGC16: return 4u;
        case KBIN_DTYPE_LUT6_PGC16: return 6u;
        default:                    return 0u;
    }
}

static inline uint32_t kbin_dtype_block_elems(uint16_t dtype) {
    switch (dtype) {
        case KBIN_DTYPE_LUT2_PGC16: return KBIN_LUT2_BLOCK_ELEMS;
        case KBIN_DTYPE_LUT3_PGC16: return KBIN_LUT3_BLOCK_ELEMS;
        case KBIN_DTYPE_LUT4_PGC16: return KBIN_LUT4_BLOCK_ELEMS;
        case KBIN_DTYPE_LUT6_PGC16: return KBIN_LUT6_BLOCK_ELEMS;
        default:                    return 0u;
    }
}

static inline uint32_t kbin_dtype_block_bytes(uint16_t dtype) {
    switch (dtype) {
        case KBIN_DTYPE_LUT2_PGC16: return KBIN_LUT2_BLOCK_BYTES;
        case KBIN_DTYPE_LUT3_PGC16: return KBIN_LUT3_BLOCK_BYTES;
        case KBIN_DTYPE_LUT4_PGC16: return KBIN_LUT4_BLOCK_BYTES;
        case KBIN_DTYPE_LUT6_PGC16: return KBIN_LUT6_BLOCK_BYTES;
        default:                    return 0u;
    }
}

/** Pre-split LUT bytes per 16-channel group: K lo bytes + K hi bytes = 2*K bytes. */
static inline uint32_t kbin_lut_group_bytes(uint16_t lut_bits) {
    return (lut_bits >= 1u && lut_bits <= 8u) ? (2u << lut_bits) : 0u;
}

static inline uint32_t kbin_num_groups(uint32_t out_channels, uint16_t group_size) {
    if (out_channels == 0u || group_size == 0u) return 0u;
    return (out_channels + (uint32_t)group_size - 1u) / (uint32_t)group_size;
}

static inline uint64_t kbin_lut_payload_bytes(
    uint32_t out_channels,
    uint16_t group_size,
    uint16_t lut_bits
) {
    return (uint64_t)kbin_num_groups(out_channels, group_size)
         * (uint64_t)kbin_lut_group_bytes(lut_bits);
}

static inline uint64_t kbin_int8_scales_bytes(uint32_t out_channels) {
    return (uint64_t)out_channels * 2u;
}

/** Exact packed byte stride of one dim-0 row containing `row_elems` weights. */
static inline uint32_t kbin_row_stride_bytes(uint16_t dtype, uint32_t row_elems) {
    switch (dtype) {
        case KBIN_DTYPE_FP32:
        case KBIN_DTYPE_INT32:
            return row_elems * 4u;
        case KBIN_DTYPE_FP16:
        case KBIN_DTYPE_BF16:
            return row_elems * 2u;
        case KBIN_DTYPE_INT8:
        case KBIN_DTYPE_INT8_SYM_PC:
            return row_elems;
        case KBIN_DTYPE_LUT2_PGC16:
        case KBIN_DTYPE_LUT3_PGC16:
        case KBIN_DTYPE_LUT4_PGC16:
        case KBIN_DTYPE_LUT6_PGC16: {
            uint32_t b_elems = kbin_dtype_block_elems(dtype);
            uint32_t b_bytes = kbin_dtype_block_bytes(dtype);
            uint32_t bits    = (uint32_t)kbin_dtype_lut_bits(dtype);
            uint32_t n_blk   = row_elems / b_elems;
            uint32_t rem     = row_elems % b_elems;
            uint32_t tail_b  = (rem * bits + 7u) / 8u;
            return n_blk * b_bytes + tail_b;
        }
        default:
            return 0u;
    }
}

/**
 * Portable reference unpacker: unpacks one row of SIMD block-planar + LSB-first
 * tail indices into `out_indices[0 .. row_elems - 1]` (values in [0, 2^bits - 1]).
 * Returns 0 on success, -1 on unsupported dtype.
 */
static inline int kbin_unpack_row_indices(
    uint16_t       dtype,
    const uint8_t* row_packed,
    uint32_t       row_elems,
    uint8_t*       out_indices
) {
    uint32_t b_elems = kbin_dtype_block_elems(dtype);
    uint32_t b_bytes = kbin_dtype_block_bytes(dtype);
    uint32_t bits    = (uint32_t)kbin_dtype_lut_bits(dtype);
    if (b_elems == 0u || bits == 0u) return -1;

    uint32_t n_blk = row_elems / b_elems;
    uint32_t rem   = row_elems % b_elems;
    uint32_t b, j, t;
    const uint8_t* src = row_packed;
    uint8_t* dst = out_indices;

    if (dtype == KBIN_DTYPE_LUT2_PGC16) {
        for (b = 0; b < n_blk; ++b, src += 16u, dst += 64u) {
            for (j = 0; j < 16u; ++j) {
                uint8_t v = src[j];
                dst[j]       = (uint8_t)(v & 3u);
                dst[j + 16u] = (uint8_t)((v >> 2u) & 3u);
                dst[j + 32u] = (uint8_t)((v >> 4u) & 3u);
                dst[j + 48u] = (uint8_t)(v >> 6u);
            }
        }
    } else if (dtype == KBIN_DTYPE_LUT3_PGC16) {
        for (b = 0; b < n_blk; ++b, src += 48u, dst += 128u) {
            for (j = 0; j < 16u; ++j) {
                uint8_t a  = src[j];
                uint8_t c  = src[16u + j];
                uint8_t hi = src[32u + j];
                dst[j]        = (uint8_t)((a & 3u)         | ((hi & 1u) << 2u));
                dst[j + 16u]  = (uint8_t)(((a >> 2u) & 3u) | (((hi >> 1u) & 1u) << 2u));
                dst[j + 32u]  = (uint8_t)(((a >> 4u) & 3u) | (((hi >> 2u) & 1u) << 2u));
                dst[j + 48u]  = (uint8_t)((a >> 6u)        | (((hi >> 3u) & 1u) << 2u));
                dst[j + 64u]  = (uint8_t)((c & 3u)         | (((hi >> 4u) & 1u) << 2u));
                dst[j + 80u]  = (uint8_t)(((c >> 2u) & 3u) | (((hi >> 5u) & 1u) << 2u));
                dst[j + 96u]  = (uint8_t)(((c >> 4u) & 3u) | (((hi >> 6u) & 1u) << 2u));
                dst[j + 112u] = (uint8_t)((c >> 6u)        | (((hi >> 7u) & 1u) << 2u));
            }
        }
    } else if (dtype == KBIN_DTYPE_LUT4_PGC16) {
        for (b = 0; b < n_blk; ++b, src += 16u, dst += 32u) {
            for (j = 0; j < 16u; ++j) {
                uint8_t v = src[j];
                dst[j]       = (uint8_t)(v & 0x0Fu);
                dst[j + 16u] = (uint8_t)(v >> 4u);
            }
        }
    } else if (dtype == KBIN_DTYPE_LUT6_PGC16) {
        for (b = 0; b < n_blk; ++b, src += 48u, dst += 64u) {
            for (j = 0; j < 16u; ++j) {
                uint8_t a  = src[j];
                uint8_t c  = src[16u + j];
                uint8_t hi = src[32u + j];
                dst[j]       = (uint8_t)((a & 0x0Fu) | ((hi & 3u) << 4u));
                dst[j + 16u] = (uint8_t)((a >> 4u)   | (((hi >> 2u) & 3u) << 4u));
                dst[j + 32u] = (uint8_t)((c & 0x0Fu) | (((hi >> 4u) & 3u) << 4u));
                dst[j + 48u] = (uint8_t)((c >> 4u)   | ((hi >> 6u) << 4u));
            }
        }
    } else {
        (void)b_bytes;
        return -1;
    }

    /* Universal LSB-first tail for rem = row_elems % block_elems */
    if (rem > 0u) {
        uint32_t mask = (1u << bits) - 1u;
        uint32_t tail_bytes = (rem * bits + 7u) / 8u;
        for (t = 0; t < rem; ++t) {
            uint32_t bit_pos = t * bits;
            uint32_t byte_i  = bit_pos >> 3u;
            uint32_t bit_off = bit_pos & 7u;
            uint32_t word    = (uint32_t)src[byte_i];
            if (byte_i + 1u < tail_bytes) {
                word |= ((uint32_t)src[byte_i + 1u]) << 8u;
            }
            dst[t] = (uint8_t)((word >> bit_off) & mask);
        }
    }
    return 0;
}

/**
 * Portable reference single-row LUT dequantizer to raw IEEE-754 binary16 bit patterns.
 * Matches ARM64 NEON vqtbl1q_u8 / vqtbl4q_u8 dequantization bit-for-bit.
 */
static inline int kbin_dequantize_row_lut_fp16_bits(
    uint16_t       dtype,
    uint16_t       group_size,
    const uint8_t* lut_base,
    const uint8_t* row_packed,
    uint32_t       row_idx,
    uint32_t       row_elems,
    uint16_t*      out_fp16_bits
) {
    uint16_t bits = kbin_dtype_lut_bits(dtype);
    if (bits == 0u || group_size == 0u) return -1;
    uint32_t k_entries = 1u << bits;
    uint32_t g         = row_idx / (uint32_t)group_size;
    const uint8_t* lut_lo = lut_base + (size_t)g * (2u * k_entries);
    const uint8_t* lut_hi = lut_lo + k_entries;

    /* Unpack in stack chunks of 128 indices to avoid any heap allocation. */
    uint32_t b_elems = kbin_dtype_block_elems(dtype);
    uint32_t b_bytes = kbin_dtype_block_bytes(dtype);
    uint32_t n_blk   = row_elems / b_elems;
    uint32_t rem     = row_elems % b_elems;
    uint8_t  tmp[128];
    uint32_t b, i;
    const uint8_t* src = row_packed;
    uint16_t* dst = out_fp16_bits;

    for (b = 0; b < n_blk; ++b, src += b_bytes, dst += b_elems) {
        if (kbin_unpack_row_indices(dtype, src, b_elems, tmp) != 0) return -1;
        for (i = 0; i < b_elems; ++i) {
            uint8_t idx = tmp[i];
            dst[i] = (uint16_t)((uint16_t)lut_lo[idx] | ((uint16_t)lut_hi[idx] << 8u));
        }
    }
    if (rem > 0u) {
        if (kbin_unpack_row_indices(dtype, src, rem, tmp) != 0) return -1;
        for (i = 0; i < rem; ++i) {
            uint8_t idx = tmp[i];
            dst[i] = (uint16_t)((uint16_t)lut_lo[idx] | ((uint16_t)lut_hi[idx] << 8u));
        }
    }
    return 0;
}

/** Structural validation of a mapped .kbin v1 header (fast O(1), no payload scan). */
static inline kbin_validate_err_t kbin_validate_header(
    const kbin_header_t* hdr,
    uint64_t             actual_file_size
) {
    uint64_t assets_bytes;
    uint64_t tensors_bytes;

    if (hdr == NULL) return KBIN_VALID_ERR_NULL;
    if (actual_file_size < KBIN_HEADER_SIZE) return KBIN_VALID_ERR_TOO_SMALL;
    if (hdr->magic != KBIN_MAGIC) return KBIN_VALID_ERR_BAD_MAGIC;
    if (hdr->version_major != KBIN_VERSION_MAJOR) return KBIN_VALID_ERR_BAD_VERSION;
    if (hdr->header_size != KBIN_HEADER_SIZE
        || hdr->asset_desc_size != KBIN_ASSET_DESC_SIZE
        || hdr->tensor_desc_size != KBIN_TENSOR_DESC_SIZE) {
        return KBIN_VALID_ERR_BAD_SIZES;
    }
    if (hdr->model_kind == KBIN_MODEL_UNKNOWN) {
        return KBIN_VALID_ERR_BAD_MODEL_KIND;
    }
    if ((hdr->flags & KBIN_FLAG_NEON_SPLIT_LUT) == 0u) {
        return KBIN_VALID_ERR_MISSING_FLAG;
    }
    if (hdr->file_size != actual_file_size || (hdr->file_size % KBIN_ALIGNMENT) != 0u) {
        return KBIN_VALID_ERR_BAD_ALIGNMENT;
    }
    if ((hdr->assets_offset % KBIN_ALIGNMENT) != 0u
        || (hdr->tensors_offset % KBIN_ALIGNMENT) != 0u
        || (hdr->strings_offset % KBIN_ALIGNMENT) != 0u
        || (hdr->payload_offset % KBIN_ALIGNMENT) != 0u) {
        return KBIN_VALID_ERR_BAD_ALIGNMENT;
    }
    assets_bytes  = (uint64_t)hdr->num_assets * (uint64_t)hdr->asset_desc_size;
    tensors_bytes = (uint64_t)hdr->num_tensors * (uint64_t)hdr->tensor_desc_size;

    if (hdr->assets_offset < KBIN_HEADER_SIZE
        || hdr->assets_offset > hdr->file_size
        || assets_bytes > hdr->file_size - hdr->assets_offset
        || hdr->tensors_offset < KBIN_HEADER_SIZE
        || hdr->tensors_offset > hdr->file_size
        || tensors_bytes > hdr->file_size - hdr->tensors_offset
        || hdr->strings_offset < KBIN_HEADER_SIZE
        || hdr->strings_offset > hdr->file_size
        || hdr->strings_size > hdr->file_size - hdr->strings_offset
        || hdr->payload_offset < KBIN_HEADER_SIZE
        || hdr->payload_offset > hdr->file_size) {
        return KBIN_VALID_ERR_OUT_OF_BOUNDS;
    }
    /* Enforce canonical non-overlapping section ordering. */
    if (hdr->assets_offset + assets_bytes > hdr->tensors_offset
        || hdr->tensors_offset + tensors_bytes > hdr->strings_offset
        || hdr->strings_offset + hdr->strings_size > hdr->payload_offset) {
        return KBIN_VALID_ERR_SECTION_ORDER;
    }
    return KBIN_VALID_OK;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KIRINKI_KBIN_FORMAT_H */
