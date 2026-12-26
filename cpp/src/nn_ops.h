/*
 * nn_ops.h — Core neural network primitives for Kirinki-Global, Kirinki-110M, and Kirinki-Edit-14M
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tensor layout conventions across all runners:
 *   - Sequence activations: time-major FP32 `[T, C]` (or `[T, num_heads, head_dim]`).
 *   - 2D Conv feature maps: NCHW FP32 `[C, H, W]` (batch = 1).
 *   - Decoder KV cache & precomputed cross-attention K/V: head-major FP32 `[num_heads, L, head_dim]`.
 */

#ifndef KIRINKI_NN_OPS_H
#define KIRINKI_NN_OPS_H

#include "kbin_loader.h"
#include "lut_gemm.h"
#include "thread_pool.h"

#include <cstddef>
#include <cstdint>

namespace kirinki {

/* ========================================================================== */
/* Activations, Bias, Residual, Softmax, Argmax, Layout Utilities             */
/* ========================================================================== */

void silu_inplace(float* x, size_t n, ThreadPool* pool = nullptr) noexcept;
void gelu_exact_inplace(float* x, size_t n, ThreadPool* pool = nullptr) noexcept;
void relu_inplace(float* x, size_t n, ThreadPool* pool = nullptr) noexcept;

/** `out[i] = silu(gate[i]) * up[i]` (out may alias gate or up). */
void swiglu(const float* gate, const float* up, float* out, size_t n, ThreadPool* pool = nullptr) noexcept;

/**
 * GLU across channel dimension on time-major `[T, 2*C]` -> `[T, C]`:
 *   `out[t, c] = in[t, c] * sigmoid(in[t, c + C]) * (frame_mask ? frame_mask[t] : 1.0f)`.
 */
void glu_masked_time_major(
    const float* in_2c,
    const float* frame_mask,
    float*       out_c,
    int32_t      T,
    int32_t      C,
    ThreadPool*  pool = nullptr
) noexcept;

/** `dst[i] += scale * src[i]`. */
void add_inplace(float* dst, const float* src, size_t n, float scale = 1.0f, ThreadPool* pool = nullptr) noexcept;

/** Add a 1D FP16 or FP32 bias tensor `[dim]` to every row of `x [rows, dim]`. */
void add_bias_inplace(float* x, const TensorView& bias, int32_t rows, int32_t dim) noexcept;

/** Add a single FP16 vector `src_fp16[dim]` into `dst[dim]`. */
void add_fp16_row_inplace(float* dst, const uint16_t* src_fp16, int32_t dim) noexcept;

/** Numerically stable in-place softmax over `n` elements. */
void softmax_inplace(float* x, size_t n) noexcept;

/** Index of maximum finite element in `x[0..n-1]` (0 if n == 0). */
int32_t argmax_f32(const float* x, size_t n) noexcept;

/** Transpose `[T, H, D]` -> `[H, T, D]` (e.g., precomputing decoder cross_k/cross_v). */
void transpose_thd_to_htd(
    const float* src,
    float*       dst,
    int32_t      T,
    int32_t      H,
    int32_t      D,
    ThreadPool*  pool = nullptr
) noexcept;

/* ========================================================================== */
/* Normalization (RMSNorm & LayerNorm)                                        */
/* ========================================================================== */

/**
 * Row-wise RMSNorm on `[rows, dim]` with FP16 or FP32 `weight [dim]`.
 * `fp16_safe = true` applies max-abs rescaling (`s = max(max_abs(row), 1e-4f)`),
 * matching `phase05_real_weight_coreml.py` `RMSNormExport`.
 * `y` may alias `x`.
 */
void rms_norm(
    const float*      x,
    const TensorView& weight,
    float*            y,
    int32_t           rows,
    int32_t           dim,
    float             eps,
    bool              fp16_safe = true,
    ThreadPool*       pool      = nullptr
) noexcept;

/**
 * In-place per-head QK RMSNorm on `[T, num_heads, head_dim]` using shared `weight [head_dim]`.
 */
void rms_norm_heads_inplace(
    float*            x,
    const TensorView& weight,
    int32_t           T,
    int32_t           num_heads,
    int32_t           head_dim,
    float             eps,
    bool              fp16_safe = true,
    ThreadPool*       pool      = nullptr
) noexcept;

/**
 * Row-wise LayerNorm on `[rows, dim]` with FP16 or FP32 `weight [dim]` and optional `bias [dim]`.
 * Uses two-pass centered variance accumulation for accuracy at `eps = 1e-12f` (Edit-14M)
 * and `eps = 1e-5f` (Kirinki-110M). `y` may alias `x`.
 */
void layer_norm(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    float*            y,
    int32_t           rows,
    int32_t           dim,
    float             eps,
    ThreadPool*       pool = nullptr
) noexcept;

/* ========================================================================== */
/* 2D Convolution & 5-Conv2d FastConformer Subsampler                         */
/* ========================================================================== */

enum class SubsamplerAct : uint8_t {
    SiLU = 0, /**< Kirinki-Global */
    ReLU = 1  /**< Kirinki-110M */
};

/**
 * General 2D convolution on single-batch NCHW FP32 `[C_in, H_in, W_in] -> [C_out, H_out, W_out]`.
 * Supports standard (`groups == 1`) and depthwise (`groups == C_in == C_out`) convs with
 * FP16 or FP32 weights `[C_out, C_in / groups, kH, kW]` and optional FP16/FP32 bias `[C_out]`.
 * For `kH == 1 && kW == 1 && groups == 1`, supports all quantized `lut_gemm` dtypes too.
 */
void conv2d_nchw(
    const float*      in,
    const TensorView& weight,
    const TensorView* bias,
    float*            out,
    int32_t           C_in,
    int32_t           H_in,
    int32_t           W_in,
    int32_t           stride_h,
    int32_t           stride_w,
    int32_t           pad_h,
    int32_t           pad_w,
    int32_t           groups,
    ThreadPool*       pool      = nullptr,
    uint32_t          isa_flags = 0u
);

/**
 * Fast specialized 3x3 stride-2 pad-1 depthwise Conv2d on `[C, H, W] -> [C, (H+1)/2, (W+1)/2]`.
 * `weight` is FP16/FP32 `[C, 1, 3, 3]`, `bias` is optional FP16/FP32 `[C]`.
 */
void conv2d_depthwise_3x3_s2_p1(
    const float*      in,
    const TensorView& weight,
    const TensorView* bias,
    float*            out,
    int32_t           C,
    int32_t           H,
    int32_t           W,
    ThreadPool*       pool = nullptr
);

/**
 * Pointwise 1x1 Conv2d on `[C_in, H, W] -> [C_out, H, W]` via `lut_gemm::linear`.
 * Supports LUT2/3/4/6_PGC16, INT8_SYM_PC, FP16, and FP32 weights `[C_out, C_in, 1, 1]`.
 */
void conv2d_pointwise_1x1(
    const float*      in,
    const TensorView& weight,
    const TensorView* bias,
    float*            out,
    int32_t           C_in,
    int32_t           H,
    int32_t           W,
    float*            scratch_hwc = nullptr,
    ThreadPool*       pool        = nullptr,
    uint32_t          isa_flags   = 0u
);

/** Weights & configuration for the 8x 5-Conv2d + Linear FastConformer subsampler. */
struct FastConformerSubsamplerWeights {
    TensorView c0_w, c0_b;   /**< [C, 1, 3, 3] / [C] FP16 */
    TensorView dw1_w, dw1_b; /**< [C, 1, 3, 3] / [C] FP16 */
    TensorView pw1_w, pw1_b; /**< [C, C, 1, 1] LUT/FP16 / [C] FP16 */
    TensorView dw2_w, dw2_b; /**< [C, 1, 3, 3] / [C] FP16 */
    TensorView pw2_w, pw2_b; /**< [C, C, 1, 1] LUT/FP16 / [C] FP16 */
    TensorView out_w, out_b; /**< [D_out, C * F_out] LUT/FP16 / [D_out] FP16 */
    SubsamplerAct activation          = SubsamplerAct::SiLU;
    bool          mask_after_all_conv = true; /**< true = Global (5-conv mask); false = 110M */
};

/** Compute output frame count after 3x stride-2 k=3 p=1 downsampling. */
inline int32_t subsampler_out_frames(int32_t t_mel) noexcept {
    int32_t t = t_mel;
    for (int i = 0; i < 3; ++i) {
        t = (t > 0) ? ((t - 1) / 2 + 1) : 0;
    }
    return t;
}

/** Required float count for caller-supplied scratch buffer in `fastconformer_subsampler()`. */
size_t fastconformer_subsampler_scratch_floats(
    int32_t t_mel,
    int32_t n_mels,
    int32_t conv_channels
) noexcept;

/**
 * Run the complete 8x FastConformer subsampler (c0 -> dw1/pw1 -> dw2/pw2 -> out):
 *   - `mel`:         [t_mel, n_mels] row-major FP32
 *   - `mel_mask`:    optional [t_mel] FP32 (1.0 valid, 0.0 padded; if provided and
 *                    `weights.mask_after_all_conv == true`, applies exact 5-Conv2d masking)
 *   - `out`:         [t_out, D_out] row-major FP32 where `t_out = subsampler_out_frames(t_mel)`
 *   - `out_mask`:    optional [t_out] FP32 receiving strided `m3` mask (`mel_mask[::8]`)
 *   - `scratch`:     optional caller workspace of >= `fastconformer_subsampler_scratch_floats(...)`
 *                    floats (if nullptr, allocates internally for the call).
 */
void fastconformer_subsampler(
    const float*                          mel,
    const float*                          mel_mask,
    const FastConformerSubsamplerWeights& weights,
    int32_t                               t_mel,
    int32_t                               n_mels,
    float*                                out,
    float*                                out_mask  = nullptr,
    float*                                scratch   = nullptr,
    ThreadPool*                           pool      = nullptr,
    uint32_t                              isa_flags = 0u
);

/* ========================================================================== */
/* 1D Depthwise Convolution (Conformer ConvModule, k=9, BN-folded)            */
/* ========================================================================== */

/**
 * Depthwise 1D convolution with symmetric zero-padding (`pad = kernel_size / 2`)
 * on time-major activations `[T, C] -> [T, C]`.
 * `weight` is FP16 or FP32 `[C, 1, K]` (OIK row-major, BN already folded),
 * `bias` is optional FP16 or FP32 `[C]`.
 * If `apply_silu == true`, fuses SiLU activation into the output store.
 */
void conv1d_depthwise_time_major(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    float*            y,
    int32_t           T,
    int32_t           C,
    int32_t           kernel_size,
    bool              apply_silu = false,
    ThreadPool*       pool       = nullptr
);

/* ========================================================================== */
/* Rotary Position Embedding (Split-Half RoPE)                                */
/* ========================================================================== */

/**
 * Precompute half-dim RoPE tables `cos_half [max_pos, head_dim/2]` and
 * `sin_half [max_pos, head_dim/2]` for `theta` (default 10000.0f).
 */
void rope_build_cache(
    int32_t max_pos,
    int32_t head_dim,
    float   theta,
    float*  cos_half,
    float*  sin_half
) noexcept;

/**
 * Apply split-half RoPE in-place to `x [seq_len, num_heads, head_dim]`
 * starting at position `start_pos`.
 */
void rope_apply_inplace(
    float*       x,
    int32_t      seq_len,
    int32_t      num_heads,
    int32_t      head_dim,
    int32_t      start_pos,
    const float* cos_half,
    const float* sin_half,
    ThreadPool*  pool = nullptr
) noexcept;

/* ========================================================================== */
/* Attention Kernels (Bidirectional, Causal GQA KV-Cache, Cross, 110M RelPos) */
/* ========================================================================== */

/**
 * Bidirectional Scaled Dot-Product Attention (Global encoder & Edit-14M).
 *   - `q`:        [T_q,  num_heads,    head_dim]
 *   - `k`:        [T_kv, num_kv_heads, head_dim]
 *   - `v`:        [T_kv, num_kv_heads, head_dim]
 *   - `key_mask`: optional [T_kv] FP32 (> 0.5f valid, <= 0.5f masked)
 *   - `out`:      [T_q,  num_heads,    head_dim]
 */
void sdpa_bidirectional(
    const float* q,
    const float* k,
    const float* v,
    const float* key_mask,
    float*       out,
    int32_t      T_q,
    int32_t      T_kv,
    int32_t      num_heads,
    int32_t      num_kv_heads,
    int32_t      head_dim,
    float        scale,
    ThreadPool*  pool = nullptr
);

/**
 * Causal Self-Attention with GQA and head-major KV cache (Global 4L decoder).
 * Writes `k_new` and `v_new` into `k_cache` / `v_cache` at `[start_pos .. start_pos + S)`,
 * then attends causally over `[0 .. start_pos + s]` for each `0 <= s < S`.
 *   - `q`:       [S, num_heads,    head_dim]
 *   - `k_new`:   [S, num_kv_heads, head_dim]
 *   - `v_new`:   [S, num_kv_heads, head_dim]
 *   - `k_cache`: [num_kv_heads, max_cache_len, head_dim]
 *   - `v_cache`: [num_kv_heads, max_cache_len, head_dim]
 *   - `out`:     [S, num_heads,    head_dim]
 */
void sdpa_causal_kv_cache(
    const float* q,
    const float* k_new,
    const float* v_new,
    float*       k_cache,
    float*       v_cache,
    float*       out,
    int32_t      S,
    int32_t      start_pos,
    int32_t      max_cache_len,
    int32_t      num_heads,
    int32_t      num_kv_heads,
    int32_t      head_dim,
    float        scale,
    ThreadPool*  pool = nullptr
);

/**
 * Cross-Attention with precomputed head-major K, V (Global 4L decoder).
 *   - `q`:        [S, num_heads, head_dim]
 *   - `cross_k`:  [num_heads, T_enc, head_dim]
 *   - `cross_v`:  [num_heads, T_enc, head_dim]
 *   - `enc_mask`: optional [T_enc] FP32 (> 0.5f valid, <= 0.5f masked)
 *   - `out`:      [S, num_heads, head_dim]
 */
void sdpa_cross_precomputed(
    const float* q,
    const float* cross_k,
    const float* cross_v,
    const float* enc_mask,
    float*       out,
    int32_t      S,
    int32_t      T_enc,
    int32_t      num_heads,
    int32_t      head_dim,
    float        scale,
    ThreadPool*  pool = nullptr
);

/**
 * Kirinki-110M Relative-Positional Multi-Head Self-Attention (FastConformer).
 * Uses precomputed `pos_proj [num_heads, head_dim, pos_proj_len]` (e.g. `[8, 64, 375]` FP16,
 * zero-offset centered at `center = pos_proj_len / 2 = 187`, slicing `[188 - T : 187 + T]`).
 *   - `q, k, v`:    [T, num_heads, head_dim]
 *   - `pos_bias_u`: TensorView [num_heads, head_dim] (FP16 or FP32)
 *   - `pos_bias_v`: TensorView [num_heads, head_dim] (FP16 or FP32)
 *   - `pos_proj`:   TensorView [num_heads, head_dim, pos_proj_len] (FP16 or FP32)
 *   - `valid_mask`: optional [T] FP32 (> 0.5f valid, <= 0.5f padded; padded rows zeroed)
 *   - `out`:        [T, num_heads, head_dim]
 */
void rel_pos_mha_110m(
    const float*      q,
    const float*      k,
    const float*      v,
    const TensorView& pos_bias_u,
    const TensorView& pos_bias_v,
    const TensorView& pos_proj,
    const float*      valid_mask,
    float*            out,
    int32_t           T,
    int32_t           num_heads,
    int32_t           head_dim,
    ThreadPool*       pool = nullptr
);

/* ========================================================================== */
/* 1-Layer LSTM (Canonical [i, f, g, o] Gate Order + Single Folded Bias)      */
/* ========================================================================== */

/**
 * Single time-step of a 1-layer LSTM:
 *   gates[4*H] = weight_ih @ x + weight_hh @ h_prev + bias   (order: [i, f, g, o])
 *   c_out = sigmoid(f) * c_prev + sigmoid(i) * tanh(g)
 *   h_out = sigmoid(o) * tanh(c_out)
 *
 * Supports any `lut_gemm` dtype for `weight_ih [4*H, D_in]` and `weight_hh [4*H, H]`
 * (including INT8_SYM_PC for Kirinki-110M) and FP16/FP32 `bias [4*H]`.
 * `h_out`/`c_out` may alias `h_prev`/`c_prev`.
 * `scratch_4h` is an optional buffer of >= `4 * H` floats.
 */
void lstm_step_ifgo(
    const float*      x,
    const float*      h_prev,
    const float*      c_prev,
    const TensorView& weight_ih,
    const TensorView& weight_hh,
    const TensorView& bias,
    float*            h_out,
    float*            c_out,
    float*            scratch_4h = nullptr,
    ThreadPool*       pool       = nullptr,
    uint32_t          isa_flags  = 0u
);

} // namespace kirinki

#endif /* KIRINKI_NN_OPS_H */
