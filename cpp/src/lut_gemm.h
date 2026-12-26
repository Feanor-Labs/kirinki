/*
 * lut_gemm.h — Zero-dequantization-in-RAM pgc16 LUT / INT8 / FP16 GEMM, GEMV & Embedding kernels
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_LUT_GEMM_H
#define KIRINKI_LUT_GEMM_H

#include "kbin_loader.h"
#include "thread_pool.h"

#include <cstddef>
#include <cstdint>

namespace kirinki {

/* ========================================================================== */
/* IEEE-754 binary16 <-> binary32 Conversion Utilities                        */
/* ========================================================================== */

float fp16_to_f32(uint16_t bits) noexcept;
uint16_t f32_to_fp16(float value) noexcept;

void fp16_to_f32_vec(const uint16_t* src, float* dst, size_t n) noexcept;
void f32_to_fp16_vec(const float* src, uint16_t* dst, size_t n) noexcept;

/* ========================================================================== */
/* Unified Quantized / Dense Linear (GEMV & Tiled GEMM)                       */
/* ========================================================================== */

/**
 * Compute Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N]), streaming tile-by-tile
 * directly from read-only mmap weight storage with zero full-matrix dequantization.
 *
 * Supported `weight.dtype()`:
 *   - KBIN_DTYPE_LUT2_PGC16 (pre-split 8 B/grp LUT, Block-64 planar indices)
 *   - KBIN_DTYPE_LUT3_PGC16 (pre-split 16 B/grp LUT, Block-128 planar indices)
 *   - KBIN_DTYPE_LUT4_PGC16 (pre-split 32 B/grp LUT, Block-32 planar indices)
 *   - KBIN_DTYPE_LUT6_PGC16 (pre-split 128 B/grp LUT, Block-64 planar indices)
 *   - KBIN_DTYPE_INT8_SYM_PC (per-row FP16 scales + row-major int8_t weights)
 *   - KBIN_DTYPE_FP16
 *   - KBIN_DTYPE_FP32
 *
 * Weight shape may be 2D `[N, K]`, 3D pointwise `[N, K, 1]`, or 4D pointwise `[N, K, 1, 1]`.
 * `bias` is optional (`nullptr` if none); if provided, may be FP16 or FP32 of length `N`.
 * `isa_flags == 0` auto-selects active runtime ISA; pass `KIRINKI_ISA_FORCE_SCALAR` to force scalar.
 * If `accumulate == true`, adds `(X @ W^T + bias)` into existing `y` instead of overwriting.
 */
void linear(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    float*            y,
    int32_t           M,
    ThreadPool*       pool       = nullptr,
    uint32_t          isa_flags  = 0u,
    bool              accumulate = false
);

/** Convenience overload with explicit FP32 bias pointer (nullable). */
void linear_f32_bias(
    const float*      x,
    const TensorView& weight,
    const float*      bias_f32,
    float*            y,
    int32_t           M,
    ThreadPool*       pool       = nullptr,
    uint32_t          isa_flags  = 0u,
    bool              accumulate = false
);

/* ========================================================================== */
/* Single-Row & Batch Embedding Lookup / Row Dequantization                   */
/* ========================================================================== */

/**
 * Single-row embedding lookup into FP32 `out[D]`.
 * Supports LUT2/3/4/6_PGC16, INT8_SYM_PC, FP16, and FP32 tables `[V, D]`.
 * Out-of-range token IDs are clamped safely (negative -> 0, >= V -> V - 1).
 */
void embedding_lookup_f32(
    const TensorView& table,
    int32_t           token_id,
    float*            out,
    uint32_t          isa_flags = 0u
);

/**
 * Single-row embedding lookup into raw IEEE-754 FP16 bit patterns `out_fp16[D]`.
 * Matches KEBD v1 `lut3`/`lut4` reference vectors bit-for-bit on LUT/FP16 tables.
 */
void embedding_lookup_f16(
    const TensorView& table,
    int32_t           token_id,
    uint16_t*         out_fp16,
    uint32_t          isa_flags = 0u
);

/** Batch embedding lookup for `count` tokens into FP32 `out[count, D]`. */
void embedding_lookup_batch_f32(
    const TensorView& table,
    const int32_t*    token_ids,
    int32_t           count,
    float*            out,
    uint32_t          isa_flags = 0u
);

/** Dequantize a single row `row_idx` (`0 <= row_idx < weight.rows()`) into FP32 `[weight.cols()]`. */
void dequantize_row_f32(
    const TensorView& weight,
    uint32_t          row_idx,
    float*            out_f32,
    uint32_t          isa_flags = 0u
);

/* ========================================================================== */
/* General FP32 Activation-Activation Matmul                                  */
/* ========================================================================== */

/**
 * Compute C[M, N] = alpha * (A[M, K] @ B^T)  when transpose_b == true  (B is [N, K])
 *              or = alpha * (A[M, K] @ B)    when transpose_b == false (B is [K, N]).
 */
void matmul_f32(
    const float* a,
    const float* b,
    float*       c,
    int32_t      M,
    int32_t      N,
    int32_t      K,
    bool         transpose_b = true,
    float        alpha       = 1.0f,
    bool         accumulate  = false
);

} // namespace kirinki

#endif /* KIRINKI_LUT_GEMM_H */
