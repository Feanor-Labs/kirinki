/*
 * nn_ops.cpp — Core neural network primitives for Kirinki-Global, Kirinki-110M, and Kirinki-Edit-14M
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "nn_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define KIRINKI_NN_NEON 1
#else
#define KIRINKI_NN_NEON 0
#endif

namespace kirinki {

namespace {

// Upper bound for reusable per-thread scratch (512 KiB/thread) to keep dirty RSS bounded.
constexpr size_t kTlsScratchMaxFloats = 131072u;

inline float fast_sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

inline float load_scalar_tensor_elem(const TensorView& tv, size_t idx) noexcept {
    if (tv.dtype() == KBIN_DTYPE_FP16) return fp16_to_f32(tv.fp16()[idx]);
    if (tv.dtype() == KBIN_DTYPE_FP32) return tv.fp32()[idx];
    return 0.0f;
}

inline void load_tensor_to_f32(const TensorView& tv, float* dst, size_t n) noexcept {
    if (tv.dtype() == KBIN_DTYPE_FP16) {
        fp16_to_f32_vec(tv.fp16(), dst, n);
    } else if (tv.dtype() == KBIN_DTYPE_FP32) {
        std::memcpy(dst, tv.fp32(), n * sizeof(float));
    } else {
        std::memset(dst, 0, n * sizeof(float));
    }
}

#if KIRINKI_NN_NEON

/* ========================================================================== */
/* Baseline ARMv8.0-A NEON Vector Math Helpers (Zero ARMv8.2 Instructions)    */
/* ========================================================================== */

/**
 * Fast, accurate ARMv8.0-A NEON exp(x) for non-positive inputs (x <= 0).
 * Uses Cody-Waite range reduction + Estrin degree-6 polynomial (max rel err < 5e-7).
 * Inputs < -87.33654475f (including -inf) map cleanly to exact +0.0f.
 */
inline float32x4_t exp_neg_ps_neon(float32x4_t x) noexcept {
    const float32x4_t kMinX  = vdupq_n_f32(-87.33654475f);
    const float32x4_t kLog2E = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t kLn2Hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t kLn2Lo = vdupq_n_f32(1.42860676533018705e-6f);

    const uint32x4_t in_range = vcgeq_f32(x, kMinX);
    const float32x4_t xc = vmaxq_f32(x, kMinX);

    // n = round(xc * log2(e)) in [-126, 0]
    const float32x4_t nf = vrndnq_f32(vmulq_f32(xc, kLog2E));
    float32x4_t r = vfmsq_f32(xc, nf, kLn2Hi);
    r = vfmsq_f32(r, nf, kLn2Lo);

    const float32x4_t c6 = vdupq_n_f32(1.38888889e-3f);
    const float32x4_t c5 = vdupq_n_f32(8.33333333e-3f);
    const float32x4_t c4 = vdupq_n_f32(4.16666667e-2f);
    const float32x4_t c3 = vdupq_n_f32(1.66666667e-1f);
    const float32x4_t c2 = vdupq_n_f32(0.5f);
    const float32x4_t c1 = vdupq_n_f32(1.0f);

    const float32x4_t r2     = vmulq_f32(r, r);
    const float32x4_t p01    = vaddq_f32(c1, r);
    const float32x4_t p23    = vfmaq_f32(c2, c3, r);
    const float32x4_t p45    = vfmaq_f32(c4, c5, r);
    const float32x4_t p456   = vfmaq_f32(p45, c6, r2);
    const float32x4_t p23456 = vfmaq_f32(p23, p456, r2);
    const float32x4_t poly   = vfmaq_f32(p01, p23456, r2);

    // 2^n via IEEE-754 exponent shift (ni + 127 in [1, 127])
    const int32x4_t ni = vcvtq_s32_f32(nf);
    const int32x4_t pow2n_i = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    const float32x4_t res = vmulq_f32(poly, vreinterpretq_f32_s32(pow2n_i));
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(res), in_range));
}

/** Numerically stable ARMv8.0-A NEON sigmoid(x) using only exp(-|x|). */
inline float32x4_t sigmoid_ps_neon(float32x4_t x) noexcept {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t e   = exp_neg_ps_neon(vnegq_f32(vabsq_f32(x)));
    const float32x4_t num = vbslq_f32(vcltzq_f32(x), e, one);
    return vdivq_f32(num, vaddq_f32(one, e));
}

/** Numerically stable ARMv8.0-A NEON SiLU(x) = x * sigmoid(x). */
inline float32x4_t silu_ps_neon(float32x4_t x) noexcept {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t e   = exp_neg_ps_neon(vnegq_f32(vabsq_f32(x)));
    const float32x4_t num = vbslq_f32(vcltzq_f32(x), vmulq_f32(x, e), x);
    return vdivq_f32(num, vaddq_f32(one, e));
}

/** Numerically stable ARMv8.0-A NEON tanh(x) = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|)). */
inline float32x4_t tanh_ps_neon(float32x4_t x) noexcept {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t e   = exp_neg_ps_neon(vmulq_f32(vdupq_n_f32(-2.0f), vabsq_f32(x)));
    const float32x4_t mag = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    return vreinterpretq_f32_u32(
        vbslq_u32(sign_mask, vreinterpretq_u32_f32(x), vreinterpretq_u32_f32(mag)));
}

/**
 * Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
 * Uses Abramowitz & Stegun 7.1.26 erfc(|z|) = poly(t) * exp(-z^2) (max err <= 1.5e-7)
 * in cancellation-free form:
 *   x >= 0 -> x * (1 - 0.5 * erfc(|z|))
 *   x <  0 -> x * (0.5 * erfc(|z|))
 */
inline float32x4_t gelu_exact_ps_neon(float32x4_t x) noexcept {
    const float32x4_t kInvSqrt2 = vdupq_n_f32(0.70710678118654752440f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t z    = vmulq_f32(vabsq_f32(x), kInvSqrt2);
    const float32x4_t t    = vdivq_f32(one, vfmaq_f32(one, vdupq_n_f32(0.3275911f), z));

    float32x4_t poly = vdupq_n_f32(1.061405429f);
    poly = vfmaq_f32(vdupq_n_f32(-1.453152027f), poly, t);
    poly = vfmaq_f32(vdupq_n_f32( 1.421413741f), poly, t);
    poly = vfmaq_f32(vdupq_n_f32(-0.284496736f), poly, t);
    poly = vfmaq_f32(vdupq_n_f32( 0.254829592f), poly, t);
    poly = vmulq_f32(poly, t);

    const float32x4_t exp_mz2   = exp_neg_ps_neon(vnegq_f32(vmulq_f32(z, z)));
    const float32x4_t half_erfc = vmulq_f32(vmulq_f32(half, poly), exp_mz2);
    const float32x4_t factor    = vbslq_f32(vcltzq_f32(x), half_erfc, vsubq_f32(one, half_erfc));
    return vmulq_f32(x, factor);
}

inline void transpose4x4_f32(
    float32x4_t& r0,
    float32x4_t& r1,
    float32x4_t& r2,
    float32x4_t& r3
) noexcept {
    const float32x4_t t0 = vtrn1q_f32(r0, r1);
    const float32x4_t t1 = vtrn2q_f32(r0, r1);
    const float32x4_t t2 = vtrn1q_f32(r2, r3);
    const float32x4_t t3 = vtrn2q_f32(r2, r3);
    r0 = vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2));
    r1 = vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3));
    r2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
    r3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
}

#endif /* KIRINKI_NN_NEON */

inline float dot_f32(const float* a, const float* b, int32_t n) noexcept {
    int32_t i = 0;
    float sum = 0.0f;
#if KIRINKI_NN_NEON
    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f);
    float32x4_t v3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        v0 = vfmaq_f32(v0, vld1q_f32(a + i),      vld1q_f32(b + i));
        v1 = vfmaq_f32(v1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        v2 = vfmaq_f32(v2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        v3 = vfmaq_f32(v3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) {
        v0 = vfmaq_f32(v0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

inline void silu_range(float* x, size_t n) noexcept {
    size_t i = 0;
#if KIRINKI_NN_NEON
    for (; i + 16 <= n; i += 16) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float32x4_t v2 = vld1q_f32(x + i + 8);
        const float32x4_t v3 = vld1q_f32(x + i + 12);
        vst1q_f32(x + i,      silu_ps_neon(v0));
        vst1q_f32(x + i + 4,  silu_ps_neon(v1));
        vst1q_f32(x + i + 8,  silu_ps_neon(v2));
        vst1q_f32(x + i + 12, silu_ps_neon(v3));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, silu_ps_neon(vld1q_f32(x + i)));
    }
#endif
    for (; i < n; ++i) {
        x[i] *= fast_sigmoid(x[i]);
    }
}

inline void gelu_exact_range(float* x, size_t n) noexcept {
    size_t i = 0;
#if KIRINKI_NN_NEON
    for (; i + 16 <= n; i += 16) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float32x4_t v2 = vld1q_f32(x + i + 8);
        const float32x4_t v3 = vld1q_f32(x + i + 12);
        vst1q_f32(x + i,      gelu_exact_ps_neon(v0));
        vst1q_f32(x + i + 4,  gelu_exact_ps_neon(v1));
        vst1q_f32(x + i + 8,  gelu_exact_ps_neon(v2));
        vst1q_f32(x + i + 12, gelu_exact_ps_neon(v3));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, gelu_exact_ps_neon(vld1q_f32(x + i)));
    }
#endif
    static constexpr float kInvSqrt2 = 0.70710678118654752440f;
    for (; i < n; ++i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
    }
}

inline void relu_range(float* x, size_t n) noexcept {
    size_t i = 0;
#if KIRINKI_NN_NEON
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(x + i,      vmaxq_f32(vld1q_f32(x + i),      zero));
        vst1q_f32(x + i + 4,  vmaxq_f32(vld1q_f32(x + i + 4),  zero));
        vst1q_f32(x + i + 8,  vmaxq_f32(vld1q_f32(x + i + 8),  zero));
        vst1q_f32(x + i + 12, vmaxq_f32(vld1q_f32(x + i + 12), zero));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, vmaxq_f32(vld1q_f32(x + i), zero));
    }
#endif
    for (; i < n; ++i) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}

inline void swiglu_range(const float* gate, const float* up, float* out, size_t n) noexcept {
    size_t i = 0;
#if KIRINKI_NN_NEON
    for (; i + 16 <= n; i += 16) {
        const float32x4_t g0 = vld1q_f32(gate + i);
        const float32x4_t g1 = vld1q_f32(gate + i + 4);
        const float32x4_t g2 = vld1q_f32(gate + i + 8);
        const float32x4_t g3 = vld1q_f32(gate + i + 12);
        const float32x4_t u0 = vld1q_f32(up + i);
        const float32x4_t u1 = vld1q_f32(up + i + 4);
        const float32x4_t u2 = vld1q_f32(up + i + 8);
        const float32x4_t u3 = vld1q_f32(up + i + 12);
        vst1q_f32(out + i,      vmulq_f32(silu_ps_neon(g0), u0));
        vst1q_f32(out + i + 4,  vmulq_f32(silu_ps_neon(g1), u1));
        vst1q_f32(out + i + 8,  vmulq_f32(silu_ps_neon(g2), u2));
        vst1q_f32(out + i + 12, vmulq_f32(silu_ps_neon(g3), u3));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vmulq_f32(silu_ps_neon(vld1q_f32(gate + i)), vld1q_f32(up + i)));
    }
#endif
    for (; i < n; ++i) {
        const float g = gate[i];
        out[i] = (g * fast_sigmoid(g)) * up[i];
    }
}

inline void add_range(float* dst, const float* src, size_t n, float scale) noexcept {
    size_t i = 0;
#if KIRINKI_NN_NEON
    if (scale == 1.0f) {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(dst + i,      vaddq_f32(vld1q_f32(dst + i),      vld1q_f32(src + i)));
            vst1q_f32(dst + i + 4,  vaddq_f32(vld1q_f32(dst + i + 4),  vld1q_f32(src + i + 4)));
            vst1q_f32(dst + i + 8,  vaddq_f32(vld1q_f32(dst + i + 8),  vld1q_f32(src + i + 8)));
            vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        }
    } else {
        const float32x4_t vs = vdupq_n_f32(scale);
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(dst + i,      vfmaq_f32(vld1q_f32(dst + i),      vs, vld1q_f32(src + i)));
            vst1q_f32(dst + i + 4,  vfmaq_f32(vld1q_f32(dst + i + 4),  vs, vld1q_f32(src + i + 4)));
            vst1q_f32(dst + i + 8,  vfmaq_f32(vld1q_f32(dst + i + 8),  vs, vld1q_f32(src + i + 8)));
            vst1q_f32(dst + i + 12, vfmaq_f32(vld1q_f32(dst + i + 12), vs, vld1q_f32(src + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vs, vld1q_f32(src + i)));
        }
    }
#endif
    for (; i < n; ++i) {
        dst[i] += scale * src[i];
    }
}

/**
 * Compute unnormalized softmax weights `s[j] = exp(s[j] - max_s)` in-place and return `1.0f / sum_e`.
 * Returns `0.0f` and zeroes `s[0..n-1]` if no finite score exists.
 * Non-finite `-inf` entries map cleanly to `0.0f` without branches.
 */
inline float softmax_unnorm_row(float* s, int32_t n) noexcept {
    if (n <= 0) return 0.0f;
    float max_s = -std::numeric_limits<float>::infinity();
    int32_t i = 0;
#if KIRINKI_NN_NEON
    float32x4_t vm0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    float32x4_t vm1 = vm0;
    for (; i + 8 <= n; i += 8) {
        vm0 = vmaxq_f32(vm0, vld1q_f32(s + i));
        vm1 = vmaxq_f32(vm1, vld1q_f32(s + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        vm0 = vmaxq_f32(vm0, vld1q_f32(s + i));
    }
    max_s = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#endif
    for (; i < n; ++i) {
        if (s[i] > max_s) max_s = s[i];
    }
    if (!std::isfinite(max_s)) {
        std::memset(s, 0, static_cast<size_t>(n) * sizeof(float));
        return 0.0f;
    }

    float sum_e = 0.0f;
    i = 0;
#if KIRINKI_NN_NEON
    const float32x4_t vmax = vdupq_n_f32(max_s);
    float32x4_t vs0 = vdupq_n_f32(0.0f);
    float32x4_t vs1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        const float32x4_t e0 = exp_neg_ps_neon(vsubq_f32(vld1q_f32(s + i),     vmax));
        const float32x4_t e1 = exp_neg_ps_neon(vsubq_f32(vld1q_f32(s + i + 4), vmax));
        vst1q_f32(s + i,     e0);
        vst1q_f32(s + i + 4, e1);
        vs0 = vaddq_f32(vs0, e0);
        vs1 = vaddq_f32(vs1, e1);
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t e0 = exp_neg_ps_neon(vsubq_f32(vld1q_f32(s + i), vmax));
        vst1q_f32(s + i, e0);
        vs0 = vaddq_f32(vs0, e0);
    }
    sum_e = vaddvq_f32(vaddq_f32(vs0, vs1));
#endif
    for (; i < n; ++i) {
        const float si = s[i];
        if (!std::isfinite(si)) {
            s[i] = 0.0f;
        } else {
            const float e = std::exp(si - max_s);
            s[i] = e;
            sum_e += e;
        }
    }
    return (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
}

/* ========================================================================== */
/* Tiled 2D Transpose & Fused Subsampler Helpers                              */
/* ========================================================================== */

void transpose_2d_f32(
    const float* src,
    float*       dst,
    int32_t      R,
    int32_t      C,
    ThreadPool*  pool
) noexcept {
    if (R <= 0 || C <= 0) return;
    constexpr int32_t kTile = 32;
    const bool use_pool = (pool && pool->num_threads() > 1 && static_cast<int64_t>(R) * C >= 32768);

    auto run_tile = [&](int32_t r0, int32_t r1, int32_t c0, int32_t c1) {
        int32_t r = r0;
#if KIRINKI_NN_NEON
        for (; r + 4 <= r1; r += 4) {
            const float* sr0 = src + static_cast<size_t>(r) * C;
            const float* sr1 = sr0 + C;
            const float* sr2 = sr1 + C;
            const float* sr3 = sr2 + C;
            int32_t c = c0;
            for (; c + 4 <= c1; c += 4) {
                float32x4_t v0 = vld1q_f32(sr0 + c);
                float32x4_t v1 = vld1q_f32(sr1 + c);
                float32x4_t v2 = vld1q_f32(sr2 + c);
                float32x4_t v3 = vld1q_f32(sr3 + c);
                transpose4x4_f32(v0, v1, v2, v3);
                vst1q_f32(dst + static_cast<size_t>(c)     * R + r, v0);
                vst1q_f32(dst + static_cast<size_t>(c + 1) * R + r, v1);
                vst1q_f32(dst + static_cast<size_t>(c + 2) * R + r, v2);
                vst1q_f32(dst + static_cast<size_t>(c + 3) * R + r, v3);
            }
            for (; c < c1; ++c) {
                float* dc = dst + static_cast<size_t>(c) * R + r;
                dc[0] = sr0[c];
                dc[1] = sr1[c];
                dc[2] = sr2[c];
                dc[3] = sr3[c];
            }
        }
#endif
        for (; r < r1; ++r) {
            const float* sr = src + static_cast<size_t>(r) * C;
            for (int32_t c = c0; c < c1; ++c) {
                dst[static_cast<size_t>(c) * R + r] = sr[c];
            }
        }
    };

    if (R >= C) {
        const int32_t r_blocks = (R + kTile - 1) / kTile;
        parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(r_blocks), 1,
                     [&](int64_t rb_begin, int64_t rb_end, int32_t) {
            for (int64_t rb = rb_begin; rb < rb_end; ++rb) {
                const int32_t r0 = static_cast<int32_t>(rb) * kTile;
                const int32_t r1 = std::min(R, r0 + kTile);
                for (int32_t c0 = 0; c0 < C; c0 += kTile) {
                    const int32_t c1 = std::min(C, c0 + kTile);
                    run_tile(r0, r1, c0, c1);
                }
            }
        });
    } else {
        const int32_t c_blocks = (C + kTile - 1) / kTile;
        parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(c_blocks), 1,
                     [&](int64_t cb_begin, int64_t cb_end, int32_t) {
            for (int64_t cb = cb_begin; cb < cb_end; ++cb) {
                const int32_t c0 = static_cast<int32_t>(cb) * kTile;
                const int32_t c1 = std::min(C, c0 + kTile);
                for (int32_t r0 = 0; r0 < R; r0 += kTile) {
                    const int32_t r1 = std::min(R, r0 + kTile);
                    run_tile(r0, r1, c0, c1);
                }
            }
        });
    }
}

template <int ActMode>
inline float apply_act_scalar(float v) noexcept {
    if constexpr (ActMode == 1) {
        return v * fast_sigmoid(v);
    } else if constexpr (ActMode == 2) {
        return (v > 0.0f) ? v : 0.0f;
    } else {
        return v;
    }
}

#if KIRINKI_NN_NEON
template <int ActMode>
inline float32x4_t apply_act_neon(float32x4_t v) noexcept {
    if constexpr (ActMode == 1) {
        return silu_ps_neon(v);
    } else if constexpr (ActMode == 2) {
        return vmaxq_f32(v, vdupq_n_f32(0.0f));
    } else {
        return v;
    }
}
#endif

/**
 * Fused `[T, F, C] -> [C, T, F]` transpose with optional per-time-frame mask and SiLU/ReLU.
 * Tiled in 16-channel strips so each thread streams sequentially into 16 contiguous output planes.
 */
template <int ActMode>
void transpose_hwc_to_chw_masked_act_impl(
    const float* src,
    float*       dst,
    int32_t      T,
    int32_t      F,
    int32_t      C,
    const float* t_mask,
    ThreadPool*  pool
) noexcept {
    constexpr int32_t kCBlock = 16;
    const int32_t c_blocks = (C + kCBlock - 1) / kCBlock;
    const size_t plane = static_cast<size_t>(T) * F;
    const bool use_pool = (pool && pool->num_threads() > 1 && plane * C >= 32768u);

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(c_blocks), 1,
                 [&](int64_t cb_begin, int64_t cb_end, int32_t) {
        for (int64_t cb = cb_begin; cb < cb_end; ++cb) {
            const int32_t c0 = static_cast<int32_t>(cb) * kCBlock;
            const int32_t c1 = std::min(C, c0 + kCBlock);
            for (int32_t t = 0; t < T; ++t) {
                const float m = t_mask ? t_mask[t] : 1.0f;
                const size_t t_off = static_cast<size_t>(t) * F;
                if (m == 0.0f) {
                    for (int32_t c = c0; c < c1; ++c) {
                        std::memset(dst + static_cast<size_t>(c) * plane + t_off,
                                    0, static_cast<size_t>(F) * sizeof(float));
                    }
                    continue;
                }
                const float* src_t = src + t_off * C;
                int32_t f = 0;
#if KIRINKI_NN_NEON
                const float32x4_t vm = vdupq_n_f32(m);
                const bool scale_m = (m != 1.0f);
                for (; f + 4 <= F; f += 4) {
                    const float* s0 = src_t + static_cast<size_t>(f) * C;
                    const float* s1 = s0 + C;
                    const float* s2 = s1 + C;
                    const float* s3 = s2 + C;
                    int32_t c = c0;
                    for (; c + 4 <= c1; c += 4) {
                        float32x4_t v0 = vld1q_f32(s0 + c);
                        float32x4_t v1 = vld1q_f32(s1 + c);
                        float32x4_t v2 = vld1q_f32(s2 + c);
                        float32x4_t v3 = vld1q_f32(s3 + c);
                        if (scale_m) {
                            v0 = vmulq_f32(v0, vm);
                            v1 = vmulq_f32(v1, vm);
                            v2 = vmulq_f32(v2, vm);
                            v3 = vmulq_f32(v3, vm);
                        }
                        v0 = apply_act_neon<ActMode>(v0);
                        v1 = apply_act_neon<ActMode>(v1);
                        v2 = apply_act_neon<ActMode>(v2);
                        v3 = apply_act_neon<ActMode>(v3);
                        transpose4x4_f32(v0, v1, v2, v3);
                        vst1q_f32(dst + static_cast<size_t>(c)     * plane + t_off + f, v0);
                        vst1q_f32(dst + static_cast<size_t>(c + 1) * plane + t_off + f, v1);
                        vst1q_f32(dst + static_cast<size_t>(c + 2) * plane + t_off + f, v2);
                        vst1q_f32(dst + static_cast<size_t>(c + 3) * plane + t_off + f, v3);
                    }
                    for (; c < c1; ++c) {
                        float* dc = dst + static_cast<size_t>(c) * plane + t_off + f;
                        dc[0] = apply_act_scalar<ActMode>(s0[c] * m);
                        dc[1] = apply_act_scalar<ActMode>(s1[c] * m);
                        dc[2] = apply_act_scalar<ActMode>(s2[c] * m);
                        dc[3] = apply_act_scalar<ActMode>(s3[c] * m);
                    }
                }
#endif
                for (; f < F; ++f) {
                    const float* sf = src_t + static_cast<size_t>(f) * C;
                    for (int32_t c = c0; c < c1; ++c) {
                        dst[static_cast<size_t>(c) * plane + t_off + f] =
                            apply_act_scalar<ActMode>(sf[c] * m);
                    }
                }
            }
        }
    });
}

/**
 * Fused `[T, F, C] -> [T, C, F]` per-frame transpose with optional mask and SiLU/ReLU.
 * Eliminates the extra `[T*F, C] -> [C, T*F] -> [T, C, F]` round-trip at the end of PW2!
 */
template <int ActMode>
void transpose_tfc_to_tcf_masked_act_impl(
    const float* src,
    float*       dst,
    int32_t      T,
    int32_t      F,
    int32_t      C,
    const float* t_mask,
    ThreadPool*  pool
) noexcept {
    const size_t cf = static_cast<size_t>(C) * F;
    const bool use_pool = (pool && pool->num_threads() > 1 && static_cast<size_t>(T) * cf >= 32768u);

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(T), 4,
                 [&](int64_t t_begin, int64_t t_end, int32_t) {
        for (int64_t ti = t_begin; ti < t_end; ++ti) {
            const int32_t t = static_cast<int32_t>(ti);
            float* dst_t = dst + static_cast<size_t>(t) * cf;
            const float m = t_mask ? t_mask[t] : 1.0f;
            if (m == 0.0f) {
                std::memset(dst_t, 0, cf * sizeof(float));
                continue;
            }
            const float* src_t = src + static_cast<size_t>(t) * cf;
            int32_t f = 0;
#if KIRINKI_NN_NEON
            const float32x4_t vm = vdupq_n_f32(m);
            const bool scale_m = (m != 1.0f);
            for (; f + 4 <= F; f += 4) {
                const float* s0 = src_t + static_cast<size_t>(f) * C;
                const float* s1 = s0 + C;
                const float* s2 = s1 + C;
                const float* s3 = s2 + C;
                int32_t c = 0;
                for (; c + 4 <= C; c += 4) {
                    float32x4_t v0 = vld1q_f32(s0 + c);
                    float32x4_t v1 = vld1q_f32(s1 + c);
                    float32x4_t v2 = vld1q_f32(s2 + c);
                    float32x4_t v3 = vld1q_f32(s3 + c);
                    if (scale_m) {
                        v0 = vmulq_f32(v0, vm);
                        v1 = vmulq_f32(v1, vm);
                        v2 = vmulq_f32(v2, vm);
                        v3 = vmulq_f32(v3, vm);
                    }
                    v0 = apply_act_neon<ActMode>(v0);
                    v1 = apply_act_neon<ActMode>(v1);
                    v2 = apply_act_neon<ActMode>(v2);
                    v3 = apply_act_neon<ActMode>(v3);
                    transpose4x4_f32(v0, v1, v2, v3);
                    vst1q_f32(dst_t + static_cast<size_t>(c)     * F + f, v0);
                    vst1q_f32(dst_t + static_cast<size_t>(c + 1) * F + f, v1);
                    vst1q_f32(dst_t + static_cast<size_t>(c + 2) * F + f, v2);
                    vst1q_f32(dst_t + static_cast<size_t>(c + 3) * F + f, v3);
                }
                for (; c < C; ++c) {
                    float* dc = dst_t + static_cast<size_t>(c) * F + f;
                    dc[0] = apply_act_scalar<ActMode>(s0[c] * m);
                    dc[1] = apply_act_scalar<ActMode>(s1[c] * m);
                    dc[2] = apply_act_scalar<ActMode>(s2[c] * m);
                    dc[3] = apply_act_scalar<ActMode>(s3[c] * m);
                }
            }
#endif
            for (; f < F; ++f) {
                const float* sf = src_t + static_cast<size_t>(f) * C;
                for (int32_t c = 0; c < C; ++c) {
                    dst_t[static_cast<size_t>(c) * F + f] =
                        apply_act_scalar<ActMode>(sf[c] * m);
                }
            }
        }
    });
}

/**
 * Vectorized 3x3 stride-2 pad-1 convolution on a single 2D plane `[H, W] -> [H_out, W_out]`,
 * with optional per-output-row mask (`row_mask[oh]`) and fused SiLU/ReLU activation.
 * Uses NEON `vld2q_f32` + `vextq_f32` (ARMv8.0-A) to compute 8 interior outputs per iteration.
 */
template <int ActMode>
void conv2d_3x3_s2_p1_plane_impl(
    const float* in_c,
    const float  kw[9],
    float        b_val,
    float*       out_c,
    int32_t      H,
    int32_t      W,
    const float* row_mask
) noexcept {
    const int32_t H_out = (H - 1) / 2 + 1;
    const int32_t W_out = (W - 1) / 2 + 1;

#if KIRINKI_NN_NEON
    const float32x4_t vb  = vdupq_n_f32(b_val);
    const float32x4_t vk0 = vdupq_n_f32(kw[0]);
    const float32x4_t vk1 = vdupq_n_f32(kw[1]);
    const float32x4_t vk2 = vdupq_n_f32(kw[2]);
    const float32x4_t vk3 = vdupq_n_f32(kw[3]);
    const float32x4_t vk4 = vdupq_n_f32(kw[4]);
    const float32x4_t vk5 = vdupq_n_f32(kw[5]);
    const float32x4_t vk6 = vdupq_n_f32(kw[6]);
    const float32x4_t vk7 = vdupq_n_f32(kw[7]);
    const float32x4_t vk8 = vdupq_n_f32(kw[8]);
#endif

    for (int32_t oh = 0; oh < H_out; ++oh) {
        float* out_row = out_c + static_cast<size_t>(oh) * W_out;
        const float m = row_mask ? row_mask[oh] : 1.0f;
        if (m == 0.0f) {
            std::memset(out_row, 0, static_cast<size_t>(W_out) * sizeof(float));
            continue;
        }

        const int32_t ih0 = oh * 2 - 1;
        const int32_t ih1 = oh * 2;
        const int32_t ih2 = oh * 2 + 1;
        const float* row0 = (ih0 >= 0 && ih0 < H) ? (in_c + static_cast<size_t>(ih0) * W) : nullptr;
        const float* row1 = (ih1 >= 0 && ih1 < H) ? (in_c + static_cast<size_t>(ih1) * W) : nullptr;
        const float* row2 = (ih2 >= 0 && ih2 < H) ? (in_c + static_cast<size_t>(ih2) * W) : nullptr;

        // Left border ow = 0 (iw0 = -1 out of bounds, iw1 = 0, iw2 = 1)
        {
            float sum = b_val;
            if (row0) {
                sum += row0[0] * kw[1];
                if (1 < W) sum += row0[1] * kw[2];
            }
            if (row1) {
                sum += row1[0] * kw[4];
                if (1 < W) sum += row1[1] * kw[5];
            }
            if (row2) {
                sum += row2[0] * kw[7];
                if (1 < W) sum += row2[1] * kw[8];
            }
            out_row[0] = apply_act_scalar<ActMode>(sum * m);
        }

        int32_t ow = 1;
#if KIRINKI_NN_NEON
        if (row0 && row1 && row2) {
            const float32x4_t vm = vdupq_n_f32(m);
            const bool scale_m = (m != 1.0f);

            // 8 output pixels per iteration: reads [2*ow - 1 .. 2*ow + 15]
            for (; ow + 7 < W_out && 2 * ow + 15 < W; ow += 8) {
                const int32_t p = 2 * ow - 1;

                const float32x4x2_t r0a = vld2q_f32(row0 + p);
                const float32x4x2_t r0b = vld2q_f32(row0 + p + 8);
                const float32x4_t r0a_2 = vextq_f32(r0a.val[0], r0b.val[0], 1);
                const float32x4_t r0b_2 = vextq_f32(r0b.val[0], vdupq_n_f32(row0[p + 16]), 1);

                const float32x4x2_t r1a = vld2q_f32(row1 + p);
                const float32x4x2_t r1b = vld2q_f32(row1 + p + 8);
                const float32x4_t r1a_2 = vextq_f32(r1a.val[0], r1b.val[0], 1);
                const float32x4_t r1b_2 = vextq_f32(r1b.val[0], vdupq_n_f32(row1[p + 16]), 1);

                const float32x4x2_t r2a = vld2q_f32(row2 + p);
                const float32x4x2_t r2b = vld2q_f32(row2 + p + 8);
                const float32x4_t r2a_2 = vextq_f32(r2a.val[0], r2b.val[0], 1);
                const float32x4_t r2b_2 = vextq_f32(r2b.val[0], vdupq_n_f32(row2[p + 16]), 1);

                float32x4_t acc_a = vb;
                float32x4_t acc_b = vb;
                acc_a = vfmaq_f32(acc_a, r0a.val[0], vk0);
                acc_b = vfmaq_f32(acc_b, r0b.val[0], vk0);
                acc_a = vfmaq_f32(acc_a, r0a.val[1], vk1);
                acc_b = vfmaq_f32(acc_b, r0b.val[1], vk1);
                acc_a = vfmaq_f32(acc_a, r0a_2,      vk2);
                acc_b = vfmaq_f32(acc_b, r0b_2,      vk2);

                acc_a = vfmaq_f32(acc_a, r1a.val[0], vk3);
                acc_b = vfmaq_f32(acc_b, r1b.val[0], vk3);
                acc_a = vfmaq_f32(acc_a, r1a.val[1], vk4);
                acc_b = vfmaq_f32(acc_b, r1b.val[1], vk4);
                acc_a = vfmaq_f32(acc_a, r1a_2,      vk5);
                acc_b = vfmaq_f32(acc_b, r1b_2,      vk5);

                acc_a = vfmaq_f32(acc_a, r2a.val[0], vk6);
                acc_b = vfmaq_f32(acc_b, r2b.val[0], vk6);
                acc_a = vfmaq_f32(acc_a, r2a.val[1], vk7);
                acc_b = vfmaq_f32(acc_b, r2b.val[1], vk7);
                acc_a = vfmaq_f32(acc_a, r2a_2,      vk8);
                acc_b = vfmaq_f32(acc_b, r2b_2,      vk8);

                if (scale_m) {
                    acc_a = vmulq_f32(acc_a, vm);
                    acc_b = vmulq_f32(acc_b, vm);
                }
                acc_a = apply_act_neon<ActMode>(acc_a);
                acc_b = apply_act_neon<ActMode>(acc_b);
                vst1q_f32(out_row + ow,     acc_a);
                vst1q_f32(out_row + ow + 4, acc_b);
            }

            // 4 output pixels per iteration: reads [2*ow - 1 .. 2*ow + 7]
            for (; ow + 3 < W_out && 2 * ow + 7 < W; ow += 4) {
                const int32_t p = 2 * ow - 1;
                const float32x4x2_t r0 = vld2q_f32(row0 + p);
                const float32x4x2_t r1 = vld2q_f32(row1 + p);
                const float32x4x2_t r2 = vld2q_f32(row2 + p);

                const float32x4_t r0_2 = vextq_f32(r0.val[0], vdupq_n_f32(row0[p + 8]), 1);
                const float32x4_t r1_2 = vextq_f32(r1.val[0], vdupq_n_f32(row1[p + 8]), 1);
                const float32x4_t r2_2 = vextq_f32(r2.val[0], vdupq_n_f32(row2[p + 8]), 1);

                float32x4_t acc = vb;
                acc = vfmaq_f32(acc, r0.val[0], vk0);
                acc = vfmaq_f32(acc, r0.val[1], vk1);
                acc = vfmaq_f32(acc, r0_2,      vk2);
                acc = vfmaq_f32(acc, r1.val[0], vk3);
                acc = vfmaq_f32(acc, r1.val[1], vk4);
                acc = vfmaq_f32(acc, r1_2,      vk5);
                acc = vfmaq_f32(acc, r2.val[0], vk6);
                acc = vfmaq_f32(acc, r2.val[1], vk7);
                acc = vfmaq_f32(acc, r2_2,      vk8);

                if (scale_m) acc = vmulq_f32(acc, vm);
                acc = apply_act_neon<ActMode>(acc);
                vst1q_f32(out_row + ow, acc);
            }
        }
#endif
        for (; ow < W_out; ++ow) {
            const int32_t iw0 = ow * 2 - 1;
            const int32_t iw1 = ow * 2;
            const int32_t iw2 = ow * 2 + 1;
            float sum = b_val;
            if (row0) {
                if (iw0 >= 0 && iw0 < W) sum += row0[iw0] * kw[0];
                if (iw1 >= 0 && iw1 < W) sum += row0[iw1] * kw[1];
                if (iw2 >= 0 && iw2 < W) sum += row0[iw2] * kw[2];
            }
            if (row1) {
                if (iw0 >= 0 && iw0 < W) sum += row1[iw0] * kw[3];
                if (iw1 >= 0 && iw1 < W) sum += row1[iw1] * kw[4];
                if (iw2 >= 0 && iw2 < W) sum += row1[iw2] * kw[5];
            }
            if (row2) {
                if (iw0 >= 0 && iw0 < W) sum += row2[iw0] * kw[6];
                if (iw1 >= 0 && iw1 < W) sum += row2[iw1] * kw[7];
                if (iw2 >= 0 && iw2 < W) sum += row2[iw2] * kw[8];
            }
            out_row[ow] = apply_act_scalar<ActMode>(sum * m);
        }
    }
}

template <int ActMode>
void conv2d_c0_3x3_s2_p1_impl(
    const float*      in,
    const TensorView& weight,
    const TensorView* bias,
    float*            out,
    int32_t           H,
    int32_t           W,
    const float*      row_mask,
    ThreadPool*       pool,
    uint32_t          isa_flags
) {
    const int32_t C_out = static_cast<int32_t>(weight.shape(0));
    const int32_t H_out = (H - 1) / 2 + 1;
    const int32_t W_out = (W - 1) / 2 + 1;
    const bool has_bias = (bias != nullptr && bias->valid());
    const bool dense_w  = (weight.dtype() == KBIN_DTYPE_FP16 || weight.dtype() == KBIN_DTYPE_FP32);

    parallel_for(pool, static_cast<int64_t>(C_out), 8, [&](int64_t co_begin, int64_t co_end, int32_t) {
        for (int64_t coi = co_begin; coi < co_end; ++coi) {
            const int32_t co = static_cast<int32_t>(coi);
            float kw[9];
            if (dense_w) {
                for (int k = 0; k < 9; ++k) {
                    kw[k] = load_scalar_tensor_elem(weight, static_cast<size_t>(co) * 9u + static_cast<size_t>(k));
                }
            } else {
                dequantize_row_f32(weight, static_cast<uint32_t>(co), kw, isa_flags);
            }
            const float b_val = has_bias ? load_scalar_tensor_elem(*bias, static_cast<size_t>(co)) : 0.0f;
            float* out_c = out + static_cast<size_t>(co) * H_out * W_out;
            conv2d_3x3_s2_p1_plane_impl<ActMode>(in, kw, b_val, out_c, H, W, row_mask);
        }
    });
}

void conv2d_dw_3x3_s2_p1_masked(
    const float*      in,
    const TensorView& weight,
    const TensorView* bias,
    float*            out,
    int32_t           C,
    int32_t           H,
    int32_t           W,
    const float*      row_mask,
    ThreadPool*       pool
) {
    const int32_t H_out = (H - 1) / 2 + 1;
    const int32_t W_out = (W - 1) / 2 + 1;
    const bool has_bias = (bias != nullptr && bias->valid());

    parallel_for(pool, static_cast<int64_t>(C), 8, [&](int64_t c_begin, int64_t c_end, int32_t) {
        for (int64_t ci = c_begin; ci < c_end; ++ci) {
            const int32_t c = static_cast<int32_t>(ci);
            float kw[9];
            for (int k = 0; k < 9; ++k) {
                kw[k] = load_scalar_tensor_elem(weight, static_cast<size_t>(c) * 9u + static_cast<size_t>(k));
            }
            const float b_val = has_bias ? load_scalar_tensor_elem(*bias, static_cast<size_t>(c)) : 0.0f;
            const float* in_c  = in  + static_cast<size_t>(c) * H * W;
            float*       out_c = out + static_cast<size_t>(c) * H_out * W_out;
            conv2d_3x3_s2_p1_plane_impl<0>(in_c, kw, b_val, out_c, H, W, row_mask);
        }
    });
}

/* ========================================================================== */
/* Shared Register-Blocked Attention Microkernels                             */
/* ========================================================================== */

/**
 * Compute `out_s[j] = dot(q, K[j]) * scale` for `j = 0..N-1` on contiguous `K [N, D]`.
 * Processes 4 keys simultaneously using ARMv8.0-A `vpaddq_f32` horizontal reduction.
 */
inline void attn_scores_1xN_f32(
    const float* q,
    const float* K,
    float*       out_s,
    int32_t      N,
    int32_t      D,
    float        scale
) noexcept {
    int32_t j = 0;
#if KIRINKI_NN_NEON
    const float32x4_t vscale = vdupq_n_f32(scale);
    for (; j + 4 <= N; j += 4) {
        const float* k0 = K + static_cast<size_t>(j)     * D;
        const float* k1 = k0 + D;
        const float* k2 = k1 + D;
        const float* k3 = k2 + D;

        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);

        int32_t d = 0;
        for (; d + 4 <= D; d += 4) {
            const float32x4_t vq = vld1q_f32(q + d);
            a0 = vfmaq_f32(a0, vq, vld1q_f32(k0 + d));
            a1 = vfmaq_f32(a1, vq, vld1q_f32(k1 + d));
            a2 = vfmaq_f32(a2, vq, vld1q_f32(k2 + d));
            a3 = vfmaq_f32(a3, vq, vld1q_f32(k3 + d));
        }
        float32x4_t s4 = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
        if (d < D) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (; d < D; ++d) {
                const float qd = q[d];
                t0 += qd * k0[d];
                t1 += qd * k1[d];
                t2 += qd * k2[d];
                t3 += qd * k3[d];
            }
            const float tail[4] = {t0, t1, t2, t3};
            s4 = vaddq_f32(s4, vld1q_f32(tail));
        }
        vst1q_f32(out_s + j, vmulq_f32(s4, vscale));
    }
#endif
    for (; j < N; ++j) {
        out_s[j] = dot_f32(q, K + static_cast<size_t>(j) * D, D) * scale;
    }
}

/**
 * Compute `out_s[r][j] = dot(q_ptrs[r], K[j]) * scale` for `r = 0..3`, `j = 0..N-1`
 * on contiguous `K [N, D]`. 4x4 register-blocked NEON microkernel (16 accumulators, 0 spills).
 */
inline void attn_scores_4xN_f32(
    const float* const q_ptrs[4],
    const float*       K,
    float*             s0,
    float*             s1,
    float*             s2,
    float*             s3,
    int32_t            N,
    int32_t            D,
    float              scale
) noexcept {
    const float* const q0 = q_ptrs[0];
    const float* const q1 = q_ptrs[1];
    const float* const q2 = q_ptrs[2];
    const float* const q3 = q_ptrs[3];
    int32_t j = 0;
#if KIRINKI_NN_NEON
    const float32x4_t vscale = vdupq_n_f32(scale);
    for (; j + 4 <= N; j += 4) {
        const float* k0 = K + static_cast<size_t>(j)     * D;
        const float* k1 = k0 + D;
        const float* k2 = k1 + D;
        const float* k3 = k2 + D;

        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

        int32_t d = 0;
        for (; d + 4 <= D; d += 4) {
            const float32x4_t vq0 = vld1q_f32(q0 + d);
            const float32x4_t vq1 = vld1q_f32(q1 + d);
            const float32x4_t vq2 = vld1q_f32(q2 + d);
            const float32x4_t vq3 = vld1q_f32(q3 + d);

            const float32x4_t vk0 = vld1q_f32(k0 + d);
            c00 = vfmaq_f32(c00, vq0, vk0);
            c10 = vfmaq_f32(c10, vq1, vk0);
            c20 = vfmaq_f32(c20, vq2, vk0);
            c30 = vfmaq_f32(c30, vq3, vk0);

            const float32x4_t vk1 = vld1q_f32(k1 + d);
            c01 = vfmaq_f32(c01, vq0, vk1);
            c11 = vfmaq_f32(c11, vq1, vk1);
            c21 = vfmaq_f32(c21, vq2, vk1);
            c31 = vfmaq_f32(c31, vq3, vk1);

            const float32x4_t vk2 = vld1q_f32(k2 + d);
            c02 = vfmaq_f32(c02, vq0, vk2);
            c12 = vfmaq_f32(c12, vq1, vk2);
            c22 = vfmaq_f32(c22, vq2, vk2);
            c32 = vfmaq_f32(c32, vq3, vk2);

            const float32x4_t vk3 = vld1q_f32(k3 + d);
            c03 = vfmaq_f32(c03, vq0, vk3);
            c13 = vfmaq_f32(c13, vq1, vk3);
            c23 = vfmaq_f32(c23, vq2, vk3);
            c33 = vfmaq_f32(c33, vq3, vk3);
        }

        float32x4_t r0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
        float32x4_t r1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
        float32x4_t r2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
        float32x4_t r3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));

        if (d < D) {
            float t0[4] = {}, t1[4] = {}, t2[4] = {}, t3[4] = {};
            const float* ks[4] = {k0, k1, k2, k3};
            for (; d < D; ++d) {
                for (int kk = 0; kk < 4; ++kk) {
                    const float kv = ks[kk][d];
                    t0[kk] += q0[d] * kv;
                    t1[kk] += q1[d] * kv;
                    t2[kk] += q2[d] * kv;
                    t3[kk] += q3[d] * kv;
                }
            }
            r0 = vaddq_f32(r0, vld1q_f32(t0));
            r1 = vaddq_f32(r1, vld1q_f32(t1));
            r2 = vaddq_f32(r2, vld1q_f32(t2));
            r3 = vaddq_f32(r3, vld1q_f32(t3));
        }

        if (scale != 1.0f) {
            r0 = vmulq_f32(r0, vscale);
            r1 = vmulq_f32(r1, vscale);
            r2 = vmulq_f32(r2, vscale);
            r3 = vmulq_f32(r3, vscale);
        }
        vst1q_f32(s0 + j, r0);
        vst1q_f32(s1 + j, r1);
        vst1q_f32(s2 + j, r2);
        vst1q_f32(s3 + j, r3);
    }
#endif
    for (; j < N; ++j) {
        const float* kj = K + static_cast<size_t>(j) * D;
        s0[j] = dot_f32(q0, kj, D) * scale;
        s1[j] = dot_f32(q1, kj, D) * scale;
        s2[j] = dot_f32(q2, kj, D) * scale;
        s3[j] = dot_f32(q3, kj, D) * scale;
    }
}

/**
 * Compute `out[d] = inv_sum * sum_{j=0}^{N-1} w[j] * V[j, d]` on contiguous `V [N, D]`.
 * Keeps output accumulators in NEON registers across the entire `j` loop (64 floats at a time,
 * branch-free with 4-way unrolled `vfmaq_laneq_f32`).
 */
inline void attn_pv_1xN_f32(
    const float* w,
    const float* V,
    float*       out,
    int32_t      N,
    int32_t      D,
    float        inv_sum
) noexcept {
    if (inv_sum == 0.0f || N <= 0) {
        std::memset(out, 0, static_cast<size_t>(D) * sizeof(float));
        return;
    }
    int32_t d = 0;
#if KIRINKI_NN_NEON
    const float32x4_t vinv = vdupq_n_f32(inv_sum);
    for (; d + 64 <= D; d += 64) {
        float32x4_t o0  = vdupq_n_f32(0.0f), o1  = vdupq_n_f32(0.0f);
        float32x4_t o2  = vdupq_n_f32(0.0f), o3  = vdupq_n_f32(0.0f);
        float32x4_t o4  = vdupq_n_f32(0.0f), o5  = vdupq_n_f32(0.0f);
        float32x4_t o6  = vdupq_n_f32(0.0f), o7  = vdupq_n_f32(0.0f);
        float32x4_t o8  = vdupq_n_f32(0.0f), o9  = vdupq_n_f32(0.0f);
        float32x4_t o10 = vdupq_n_f32(0.0f), o11 = vdupq_n_f32(0.0f);
        float32x4_t o12 = vdupq_n_f32(0.0f), o13 = vdupq_n_f32(0.0f);
        float32x4_t o14 = vdupq_n_f32(0.0f), o15 = vdupq_n_f32(0.0f);

        int32_t j = 0;
        const float* vp = V + d;
        for (; j + 4 <= N; j += 4) {
            const float32x4_t pw = vld1q_f32(w + j);
            const float* v0p = vp;
            const float* v1p = v0p + D;
            const float* v2p = v1p + D;
            const float* v3p = v2p + D;
            vp = v3p + D;

            o0  = vfmaq_laneq_f32(o0,  vld1q_f32(v0p),      pw, 0);
            o1  = vfmaq_laneq_f32(o1,  vld1q_f32(v0p + 4),  pw, 0);
            o2  = vfmaq_laneq_f32(o2,  vld1q_f32(v0p + 8),  pw, 0);
            o3  = vfmaq_laneq_f32(o3,  vld1q_f32(v0p + 12), pw, 0);
            o4  = vfmaq_laneq_f32(o4,  vld1q_f32(v0p + 16), pw, 0);
            o5  = vfmaq_laneq_f32(o5,  vld1q_f32(v0p + 20), pw, 0);
            o6  = vfmaq_laneq_f32(o6,  vld1q_f32(v0p + 24), pw, 0);
            o7  = vfmaq_laneq_f32(o7,  vld1q_f32(v0p + 28), pw, 0);
            o8  = vfmaq_laneq_f32(o8,  vld1q_f32(v0p + 32), pw, 0);
            o9  = vfmaq_laneq_f32(o9,  vld1q_f32(v0p + 36), pw, 0);
            o10 = vfmaq_laneq_f32(o10, vld1q_f32(v0p + 40), pw, 0);
            o11 = vfmaq_laneq_f32(o11, vld1q_f32(v0p + 44), pw, 0);
            o12 = vfmaq_laneq_f32(o12, vld1q_f32(v0p + 48), pw, 0);
            o13 = vfmaq_laneq_f32(o13, vld1q_f32(v0p + 52), pw, 0);
            o14 = vfmaq_laneq_f32(o14, vld1q_f32(v0p + 56), pw, 0);
            o15 = vfmaq_laneq_f32(o15, vld1q_f32(v0p + 60), pw, 0);

            o0  = vfmaq_laneq_f32(o0,  vld1q_f32(v1p),      pw, 1);
            o1  = vfmaq_laneq_f32(o1,  vld1q_f32(v1p + 4),  pw, 1);
            o2  = vfmaq_laneq_f32(o2,  vld1q_f32(v1p + 8),  pw, 1);
            o3  = vfmaq_laneq_f32(o3,  vld1q_f32(v1p + 12), pw, 1);
            o4  = vfmaq_laneq_f32(o4,  vld1q_f32(v1p + 16), pw, 1);
            o5  = vfmaq_laneq_f32(o5,  vld1q_f32(v1p + 20), pw, 1);
            o6  = vfmaq_laneq_f32(o6,  vld1q_f32(v1p + 24), pw, 1);
            o7  = vfmaq_laneq_f32(o7,  vld1q_f32(v1p + 28), pw, 1);
            o8  = vfmaq_laneq_f32(o8,  vld1q_f32(v1p + 32), pw, 1);
            o9  = vfmaq_laneq_f32(o9,  vld1q_f32(v1p + 36), pw, 1);
            o10 = vfmaq_laneq_f32(o10, vld1q_f32(v1p + 40), pw, 1);
            o11 = vfmaq_laneq_f32(o11, vld1q_f32(v1p + 44), pw, 1);
            o12 = vfmaq_laneq_f32(o12, vld1q_f32(v1p + 48), pw, 1);
            o13 = vfmaq_laneq_f32(o13, vld1q_f32(v1p + 52), pw, 1);
            o14 = vfmaq_laneq_f32(o14, vld1q_f32(v1p + 56), pw, 1);
            o15 = vfmaq_laneq_f32(o15, vld1q_f32(v1p + 60), pw, 1);

            o0  = vfmaq_laneq_f32(o0,  vld1q_f32(v2p),      pw, 2);
            o1  = vfmaq_laneq_f32(o1,  vld1q_f32(v2p + 4),  pw, 2);
            o2  = vfmaq_laneq_f32(o2,  vld1q_f32(v2p + 8),  pw, 2);
            o3  = vfmaq_laneq_f32(o3,  vld1q_f32(v2p + 12), pw, 2);
            o4  = vfmaq_laneq_f32(o4,  vld1q_f32(v2p + 16), pw, 2);
            o5  = vfmaq_laneq_f32(o5,  vld1q_f32(v2p + 20), pw, 2);
            o6  = vfmaq_laneq_f32(o6,  vld1q_f32(v2p + 24), pw, 2);
            o7  = vfmaq_laneq_f32(o7,  vld1q_f32(v2p + 28), pw, 2);
            o8  = vfmaq_laneq_f32(o8,  vld1q_f32(v2p + 32), pw, 2);
            o9  = vfmaq_laneq_f32(o9,  vld1q_f32(v2p + 36), pw, 2);
            o10 = vfmaq_laneq_f32(o10, vld1q_f32(v2p + 40), pw, 2);
            o11 = vfmaq_laneq_f32(o11, vld1q_f32(v2p + 44), pw, 2);
            o12 = vfmaq_laneq_f32(o12, vld1q_f32(v2p + 48), pw, 2);
            o13 = vfmaq_laneq_f32(o13, vld1q_f32(v2p + 52), pw, 2);
            o14 = vfmaq_laneq_f32(o14, vld1q_f32(v2p + 56), pw, 2);
            o15 = vfmaq_laneq_f32(o15, vld1q_f32(v2p + 60), pw, 2);

            o0  = vfmaq_laneq_f32(o0,  vld1q_f32(v3p),      pw, 3);
            o1  = vfmaq_laneq_f32(o1,  vld1q_f32(v3p + 4),  pw, 3);
            o2  = vfmaq_laneq_f32(o2,  vld1q_f32(v3p + 8),  pw, 3);
            o3  = vfmaq_laneq_f32(o3,  vld1q_f32(v3p + 12), pw, 3);
            o4  = vfmaq_laneq_f32(o4,  vld1q_f32(v3p + 16), pw, 3);
            o5  = vfmaq_laneq_f32(o5,  vld1q_f32(v3p + 20), pw, 3);
            o6  = vfmaq_laneq_f32(o6,  vld1q_f32(v3p + 24), pw, 3);
            o7  = vfmaq_laneq_f32(o7,  vld1q_f32(v3p + 28), pw, 3);
            o8  = vfmaq_laneq_f32(o8,  vld1q_f32(v3p + 32), pw, 3);
            o9  = vfmaq_laneq_f32(o9,  vld1q_f32(v3p + 36), pw, 3);
            o10 = vfmaq_laneq_f32(o10, vld1q_f32(v3p + 40), pw, 3);
            o11 = vfmaq_laneq_f32(o11, vld1q_f32(v3p + 44), pw, 3);
            o12 = vfmaq_laneq_f32(o12, vld1q_f32(v3p + 48), pw, 3);
            o13 = vfmaq_laneq_f32(o13, vld1q_f32(v3p + 52), pw, 3);
            o14 = vfmaq_laneq_f32(o14, vld1q_f32(v3p + 56), pw, 3);
            o15 = vfmaq_laneq_f32(o15, vld1q_f32(v3p + 60), pw, 3);
        }
        for (; j < N; ++j, vp += D) {
            const float pj = w[j];
            o0  = vfmaq_n_f32(o0,  vld1q_f32(vp),      pj);
            o1  = vfmaq_n_f32(o1,  vld1q_f32(vp + 4),  pj);
            o2  = vfmaq_n_f32(o2,  vld1q_f32(vp + 8),  pj);
            o3  = vfmaq_n_f32(o3,  vld1q_f32(vp + 12), pj);
            o4  = vfmaq_n_f32(o4,  vld1q_f32(vp + 16), pj);
            o5  = vfmaq_n_f32(o5,  vld1q_f32(vp + 20), pj);
            o6  = vfmaq_n_f32(o6,  vld1q_f32(vp + 24), pj);
            o7  = vfmaq_n_f32(o7,  vld1q_f32(vp + 28), pj);
            o8  = vfmaq_n_f32(o8,  vld1q_f32(vp + 32), pj);
            o9  = vfmaq_n_f32(o9,  vld1q_f32(vp + 36), pj);
            o10 = vfmaq_n_f32(o10, vld1q_f32(vp + 40), pj);
            o11 = vfmaq_n_f32(o11, vld1q_f32(vp + 44), pj);
            o12 = vfmaq_n_f32(o12, vld1q_f32(vp + 48), pj);
            o13 = vfmaq_n_f32(o13, vld1q_f32(vp + 52), pj);
            o14 = vfmaq_n_f32(o14, vld1q_f32(vp + 56), pj);
            o15 = vfmaq_n_f32(o15, vld1q_f32(vp + 60), pj);
        }
        vst1q_f32(out + d,      vmulq_f32(o0,  vinv));
        vst1q_f32(out + d + 4,  vmulq_f32(o1,  vinv));
        vst1q_f32(out + d + 8,  vmulq_f32(o2,  vinv));
        vst1q_f32(out + d + 12, vmulq_f32(o3,  vinv));
        vst1q_f32(out + d + 16, vmulq_f32(o4,  vinv));
        vst1q_f32(out + d + 20, vmulq_f32(o5,  vinv));
        vst1q_f32(out + d + 24, vmulq_f32(o6,  vinv));
        vst1q_f32(out + d + 28, vmulq_f32(o7,  vinv));
        vst1q_f32(out + d + 32, vmulq_f32(o8,  vinv));
        vst1q_f32(out + d + 36, vmulq_f32(o9,  vinv));
        vst1q_f32(out + d + 40, vmulq_f32(o10, vinv));
        vst1q_f32(out + d + 44, vmulq_f32(o11, vinv));
        vst1q_f32(out + d + 48, vmulq_f32(o12, vinv));
        vst1q_f32(out + d + 52, vmulq_f32(o13, vinv));
        vst1q_f32(out + d + 56, vmulq_f32(o14, vinv));
        vst1q_f32(out + d + 60, vmulq_f32(o15, vinv));
    }
    for (; d + 16 <= D; d += 16) {
        float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f);
        float32x4_t o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
        const float* vp = V + d;
        for (int32_t j = 0; j < N; ++j, vp += D) {
            const float pj = w[j];
            o0 = vfmaq_n_f32(o0, vld1q_f32(vp),      pj);
            o1 = vfmaq_n_f32(o1, vld1q_f32(vp + 4),  pj);
            o2 = vfmaq_n_f32(o2, vld1q_f32(vp + 8),  pj);
            o3 = vfmaq_n_f32(o3, vld1q_f32(vp + 12), pj);
        }
        vst1q_f32(out + d,      vmulq_f32(o0, vinv));
        vst1q_f32(out + d + 4,  vmulq_f32(o1, vinv));
        vst1q_f32(out + d + 8,  vmulq_f32(o2, vinv));
        vst1q_f32(out + d + 12, vmulq_f32(o3, vinv));
    }
    for (; d + 4 <= D; d += 4) {
        float32x4_t o0 = vdupq_n_f32(0.0f);
        const float* vp = V + d;
        for (int32_t j = 0; j < N; ++j, vp += D) {
            o0 = vfmaq_n_f32(o0, vld1q_f32(vp), w[j]);
        }
        vst1q_f32(out + d, vmulq_f32(o0, vinv));
    }
#endif
    for (; d < D; ++d) {
        float acc = 0.0f;
        for (int32_t j = 0; j < N; ++j) {
            acc += w[j] * V[static_cast<size_t>(j) * D + d];
        }
        out[d] = acc * inv_sum;
    }
}

/**
 * Compute 4 query outputs simultaneously: `out[r][d] = inv_sum[r] * sum_j w[r][j] * V[j, d]`.
 * Streams `V` once per 16-dim tile across all 4 queries using `vfmaq_laneq_f32` (zero scalar->SIMD moves).
 */
inline void attn_pv_4xN_f32(
    const float* w0,
    const float* w1,
    const float* w2,
    const float* w3,
    const float* V,
    float*       o_ptrs[4],
    int32_t      N,
    int32_t      D,
    const float  inv_sum[4]
) noexcept {
    if (N <= 0) {
        for (int r = 0; r < 4; ++r) std::memset(o_ptrs[r], 0, static_cast<size_t>(D) * sizeof(float));
        return;
    }
    int32_t d = 0;
#if KIRINKI_NN_NEON
    const float32x4_t vinv0 = vdupq_n_f32(inv_sum[0]);
    const float32x4_t vinv1 = vdupq_n_f32(inv_sum[1]);
    const float32x4_t vinv2 = vdupq_n_f32(inv_sum[2]);
    const float32x4_t vinv3 = vdupq_n_f32(inv_sum[3]);

    for (; d + 16 <= D; d += 16) {
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f), a02 = vdupq_n_f32(0.0f), a03 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f), a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f), a22 = vdupq_n_f32(0.0f), a23 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f), a32 = vdupq_n_f32(0.0f), a33 = vdupq_n_f32(0.0f);

        int32_t j = 0;
        const float* vp = V + d;
        for (; j + 4 <= N; j += 4) {
            const float32x4_t p0v = vld1q_f32(w0 + j);
            const float32x4_t p1v = vld1q_f32(w1 + j);
            const float32x4_t p2v = vld1q_f32(w2 + j);
            const float32x4_t p3v = vld1q_f32(w3 + j);

            auto step_lane = [&](const float* vr, auto lane_tag) {
                constexpr int L = decltype(lane_tag)::value;
                const float32x4_t v0 = vld1q_f32(vr);
                const float32x4_t v1 = vld1q_f32(vr + 4);
                const float32x4_t v2 = vld1q_f32(vr + 8);
                const float32x4_t v3 = vld1q_f32(vr + 12);
                a00 = vfmaq_laneq_f32(a00, v0, p0v, L);
                a01 = vfmaq_laneq_f32(a01, v1, p0v, L);
                a02 = vfmaq_laneq_f32(a02, v2, p0v, L);
                a03 = vfmaq_laneq_f32(a03, v3, p0v, L);
                a10 = vfmaq_laneq_f32(a10, v0, p1v, L);
                a11 = vfmaq_laneq_f32(a11, v1, p1v, L);
                a12 = vfmaq_laneq_f32(a12, v2, p1v, L);
                a13 = vfmaq_laneq_f32(a13, v3, p1v, L);
                a20 = vfmaq_laneq_f32(a20, v0, p2v, L);
                a21 = vfmaq_laneq_f32(a21, v1, p2v, L);
                a22 = vfmaq_laneq_f32(a22, v2, p2v, L);
                a23 = vfmaq_laneq_f32(a23, v3, p2v, L);
                a30 = vfmaq_laneq_f32(a30, v0, p3v, L);
                a31 = vfmaq_laneq_f32(a31, v1, p3v, L);
                a32 = vfmaq_laneq_f32(a32, v2, p3v, L);
                a33 = vfmaq_laneq_f32(a33, v3, p3v, L);
            };
            step_lane(vp,           std::integral_constant<int, 0>{});
            step_lane(vp + D,       std::integral_constant<int, 1>{});
            step_lane(vp + 2 * D,   std::integral_constant<int, 2>{});
            step_lane(vp + 3 * D,   std::integral_constant<int, 3>{});
            vp += 4 * D;
        }
        for (; j < N; ++j, vp += D) {
            const float32x4_t v0 = vld1q_f32(vp);
            const float32x4_t v1 = vld1q_f32(vp + 4);
            const float32x4_t v2 = vld1q_f32(vp + 8);
            const float32x4_t v3 = vld1q_f32(vp + 12);

            const float p0 = w0[j];
            a00 = vfmaq_n_f32(a00, v0, p0);
            a01 = vfmaq_n_f32(a01, v1, p0);
            a02 = vfmaq_n_f32(a02, v2, p0);
            a03 = vfmaq_n_f32(a03, v3, p0);

            const float p1 = w1[j];
            a10 = vfmaq_n_f32(a10, v0, p1);
            a11 = vfmaq_n_f32(a11, v1, p1);
            a12 = vfmaq_n_f32(a12, v2, p1);
            a13 = vfmaq_n_f32(a13, v3, p1);

            const float p2 = w2[j];
            a20 = vfmaq_n_f32(a20, v0, p2);
            a21 = vfmaq_n_f32(a21, v1, p2);
            a22 = vfmaq_n_f32(a22, v2, p2);
            a23 = vfmaq_n_f32(a23, v3, p2);

            const float p3 = w3[j];
            a30 = vfmaq_n_f32(a30, v0, p3);
            a31 = vfmaq_n_f32(a31, v1, p3);
            a32 = vfmaq_n_f32(a32, v2, p3);
            a33 = vfmaq_n_f32(a33, v3, p3);
        }

        vst1q_f32(o_ptrs[0] + d,      vmulq_f32(a00, vinv0));
        vst1q_f32(o_ptrs[0] + d + 4,  vmulq_f32(a01, vinv0));
        vst1q_f32(o_ptrs[0] + d + 8,  vmulq_f32(a02, vinv0));
        vst1q_f32(o_ptrs[0] + d + 12, vmulq_f32(a03, vinv0));

        vst1q_f32(o_ptrs[1] + d,      vmulq_f32(a10, vinv1));
        vst1q_f32(o_ptrs[1] + d + 4,  vmulq_f32(a11, vinv1));
        vst1q_f32(o_ptrs[1] + d + 8,  vmulq_f32(a12, vinv1));
        vst1q_f32(o_ptrs[1] + d + 12, vmulq_f32(a13, vinv1));

        vst1q_f32(o_ptrs[2] + d,      vmulq_f32(a20, vinv2));
        vst1q_f32(o_ptrs[2] + d + 4,  vmulq_f32(a21, vinv2));
        vst1q_f32(o_ptrs[2] + d + 8,  vmulq_f32(a22, vinv2));
        vst1q_f32(o_ptrs[2] + d + 12, vmulq_f32(a23, vinv2));

        vst1q_f32(o_ptrs[3] + d,      vmulq_f32(a30, vinv3));
        vst1q_f32(o_ptrs[3] + d + 4,  vmulq_f32(a31, vinv3));
        vst1q_f32(o_ptrs[3] + d + 8,  vmulq_f32(a32, vinv3));
        vst1q_f32(o_ptrs[3] + d + 12, vmulq_f32(a33, vinv3));
    }
    for (; d + 4 <= D; d += 4) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        const float* vp = V + d;
        for (int32_t j = 0; j < N; ++j, vp += D) {
            const float32x4_t v0 = vld1q_f32(vp);
            a0 = vfmaq_n_f32(a0, v0, w0[j]);
            a1 = vfmaq_n_f32(a1, v0, w1[j]);
            a2 = vfmaq_n_f32(a2, v0, w2[j]);
            a3 = vfmaq_n_f32(a3, v0, w3[j]);
        }
        vst1q_f32(o_ptrs[0] + d, vmulq_f32(a0, vinv0));
        vst1q_f32(o_ptrs[1] + d, vmulq_f32(a1, vinv1));
        vst1q_f32(o_ptrs[2] + d, vmulq_f32(a2, vinv2));
        vst1q_f32(o_ptrs[3] + d, vmulq_f32(a3, vinv3));
    }
#endif
    for (; d < D; ++d) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int32_t j = 0; j < N; ++j) {
            const float vj = V[static_cast<size_t>(j) * D + d];
            a0 += w0[j] * vj;
            a1 += w1[j] * vj;
            a2 += w2[j] * vj;
            a3 += w3[j] * vj;
        }
        o_ptrs[0][d] = a0 * inv_sum[0];
        o_ptrs[1][d] = a1 * inv_sum[1];
        o_ptrs[2][d] = a2 * inv_sum[2];
        o_ptrs[3][d] = a3 * inv_sum[3];
    }
}

/**
 * Inspect optional mask `[T]`: returns `true` if mask is null or a contiguous prefix `[0..prefix_len)`
 * of valid (> 0.5f) elements followed only by invalid (<= 0.5f) elements.
 */
inline bool is_prefix_mask(const float* mask, int32_t T, int32_t& prefix_len) noexcept {
    if (!mask) {
        prefix_len = T;
        return true;
    }
    int32_t p = 0;
    while (p < T && mask[p] > 0.5f) ++p;
    for (int32_t i = p; i < T; ++i) {
        if (mask[i] > 0.5f) return false;
    }
    prefix_len = p;
    return true;
}

/** Helper to acquire bounded thread_local scratch without dirty-RSS bloat. */
inline float* acquire_tls_scratch(std::vector<float>& fallback_heap, size_t need) {
    thread_local std::vector<float> tls_buf;
    if (need <= kTlsScratchMaxFloats) {
        if (tls_buf.size() < need) tls_buf.resize(need);
        return tls_buf.data();
    }
    fallback_heap.resize(need);
    return fallback_heap.data();
}

} // namespace

/* ========================================================================== */
/* Activations, Bias, Residual, Softmax, Argmax, Layout Utilities             */
/* ========================================================================== */

void silu_inplace(float* x, size_t n, ThreadPool* pool) noexcept {
    if (!x || n == 0) return;
    if (pool && pool->num_threads() > 1 && n >= 32768u) {
        parallel_for(pool, static_cast<int64_t>(n), 8192, [&](int64_t b, int64_t e, int32_t) {
            silu_range(x + b, static_cast<size_t>(e - b));
        });
    } else {
        silu_range(x, n);
    }
}

void gelu_exact_inplace(float* x, size_t n, ThreadPool* pool) noexcept {
    if (!x || n == 0) return;
    if (pool && pool->num_threads() > 1 && n >= 32768u) {
        parallel_for(pool, static_cast<int64_t>(n), 8192, [&](int64_t b, int64_t e, int32_t) {
            gelu_exact_range(x + b, static_cast<size_t>(e - b));
        });
    } else {
        gelu_exact_range(x, n);
    }
}

void relu_inplace(float* x, size_t n, ThreadPool* pool) noexcept {
    if (!x || n == 0) return;
    if (pool && pool->num_threads() > 1 && n >= 131072u) {
        parallel_for(pool, static_cast<int64_t>(n), 16384, [&](int64_t b, int64_t e, int32_t) {
            relu_range(x + b, static_cast<size_t>(e - b));
        });
    } else {
        relu_range(x, n);
    }
}

void swiglu(const float* gate, const float* up, float* out, size_t n, ThreadPool* pool) noexcept {
    if (!gate || !up || !out || n == 0) return;
    if (pool && pool->num_threads() > 1 && n >= 32768u) {
        parallel_for(pool, static_cast<int64_t>(n), 8192, [&](int64_t b, int64_t e, int32_t) {
            swiglu_range(gate + b, up + b, out + b, static_cast<size_t>(e - b));
        });
    } else {
        swiglu_range(gate, up, out, n);
    }
}

void glu_masked_time_major(
    const float* in_2c,
    const float* frame_mask,
    float*       out_c,
    int32_t      T,
    int32_t      C,
    ThreadPool*  pool
) noexcept {
    if (!in_2c || !out_c || T <= 0 || C <= 0) return;
    const bool use_pool = (pool && pool->num_threads() > 1 && static_cast<int64_t>(T) * C >= 32768 && T >= 4);
    const int64_t min_chunk = std::max<int64_t>(1, 8192 / C);

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(T), min_chunk,
                 [&](int64_t t_begin, int64_t t_end, int32_t) {
        for (int64_t ti = t_begin; ti < t_end; ++ti) {
            const int32_t t = static_cast<int32_t>(ti);
            const float m = frame_mask ? frame_mask[t] : 1.0f;
            const float* a = in_2c + static_cast<size_t>(t) * (2 * C);
            const float* b = a + C;
            float* dst = out_c + static_cast<size_t>(t) * C;
            if (m == 0.0f) {
                std::memset(dst, 0, static_cast<size_t>(C) * sizeof(float));
            } else if (m == 1.0f) {
                int32_t c = 0;
#if KIRINKI_NN_NEON
                for (; c + 8 <= C; c += 8) {
                    const float32x4_t s0 = sigmoid_ps_neon(vld1q_f32(b + c));
                    const float32x4_t s1 = sigmoid_ps_neon(vld1q_f32(b + c + 4));
                    vst1q_f32(dst + c,     vmulq_f32(vld1q_f32(a + c),     s0));
                    vst1q_f32(dst + c + 4, vmulq_f32(vld1q_f32(a + c + 4), s1));
                }
                for (; c + 4 <= C; c += 4) {
                    vst1q_f32(dst + c, vmulq_f32(vld1q_f32(a + c), sigmoid_ps_neon(vld1q_f32(b + c))));
                }
#endif
                for (; c < C; ++c) {
                    dst[c] = a[c] * fast_sigmoid(b[c]);
                }
            } else {
                int32_t c = 0;
#if KIRINKI_NN_NEON
                const float32x4_t vm = vdupq_n_f32(m);
                for (; c + 8 <= C; c += 8) {
                    const float32x4_t s0 = sigmoid_ps_neon(vld1q_f32(b + c));
                    const float32x4_t s1 = sigmoid_ps_neon(vld1q_f32(b + c + 4));
                    vst1q_f32(dst + c,     vmulq_f32(vmulq_f32(vld1q_f32(a + c),     s0), vm));
                    vst1q_f32(dst + c + 4, vmulq_f32(vmulq_f32(vld1q_f32(a + c + 4), s1), vm));
                }
                for (; c + 4 <= C; c += 4) {
                    vst1q_f32(dst + c, vmulq_f32(vmulq_f32(vld1q_f32(a + c), sigmoid_ps_neon(vld1q_f32(b + c))), vm));
                }
#endif
                for (; c < C; ++c) {
                    dst[c] = a[c] * fast_sigmoid(b[c]) * m;
                }
            }
        }
    });
}

void add_inplace(float* dst, const float* src, size_t n, float scale, ThreadPool* pool) noexcept {
    if (!dst || !src || n == 0) return;
    if (pool && pool->num_threads() > 1 && n >= 262144u) {
        parallel_for(pool, static_cast<int64_t>(n), 32768, [&](int64_t b, int64_t e, int32_t) {
            add_range(dst + b, src + b, static_cast<size_t>(e - b), scale);
        });
    } else {
        add_range(dst, src, n, scale);
    }
}

void add_bias_inplace(float* x, const TensorView& bias, int32_t rows, int32_t dim) noexcept {
    if (!x || !bias.valid() || rows <= 0 || dim <= 0) return;
    if (bias.dtype() == KBIN_DTYPE_FP32) {
        const float* b = bias.fp32();
        for (int32_t r = 0; r < rows; ++r) {
            add_range(x + static_cast<size_t>(r) * dim, b, static_cast<size_t>(dim), 1.0f);
        }
    } else if (bias.dtype() == KBIN_DTYPE_FP16) {
        alignas(64) float b_stack[4096];
        std::vector<float> b_heap;
        float* b = b_stack;
        if (dim > 4096) {
            b_heap.resize(static_cast<size_t>(dim));
            b = b_heap.data();
        }
        fp16_to_f32_vec(bias.fp16(), b, static_cast<size_t>(dim));
        for (int32_t r = 0; r < rows; ++r) {
            add_range(x + static_cast<size_t>(r) * dim, b, static_cast<size_t>(dim), 1.0f);
        }
    }
}

void add_fp16_row_inplace(float* dst, const uint16_t* src_fp16, int32_t dim) noexcept {
    int32_t i = 0;
#if KIRINKI_NN_NEON
    for (; i + 8 <= dim; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src_fp16 + i));
        vst1q_f32(dst + i,     vaddq_f32(vld1q_f32(dst + i),     vcvt_f32_f16(vget_low_f16(h))));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vcvt_f32_f16(vget_high_f16(h))));
    }
#endif
    for (; i < dim; ++i) {
        dst[i] += fp16_to_f32(src_fp16[i]);
    }
}

void softmax_inplace(float* x, size_t n) noexcept {
    if (!x || n == 0) return;
    const float inv_sum = softmax_unnorm_row(x, static_cast<int32_t>(n));
    if (inv_sum == 0.0f) return;
    size_t i = 0;
#if KIRINKI_NN_NEON
    const float32x4_t vinv = vdupq_n_f32(inv_sum);
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(x + i,     vmulq_f32(vld1q_f32(x + i),     vinv));
        vst1q_f32(x + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vinv));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    }
#endif
    for (; i < n; ++i) {
        x[i] *= inv_sum;
    }
}

int32_t argmax_f32(const float* x, size_t n) noexcept {
    if (!x || n == 0) return 0;
    int32_t best_idx = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    size_t i = 0;
#if KIRINKI_NN_NEON
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float32x4_t v2 = vld1q_f32(x + i + 8);
        const float32x4_t v3 = vld1q_f32(x + i + 12);
        // Check all 16 lanes finite: v - v == 0 iff finite.
        const uint32x4_t f0 = vceqq_f32(vsubq_f32(v0, v0), zero);
        const uint32x4_t f1 = vceqq_f32(vsubq_f32(v1, v1), zero);
        const uint32x4_t f2 = vceqq_f32(vsubq_f32(v2, v2), zero);
        const uint32x4_t f3 = vceqq_f32(vsubq_f32(v3, v3), zero);
        const uint32x4_t all_fin = vandq_u32(vandq_u32(f0, f1), vandq_u32(f2, f3));
        if (vminvq_u32(all_fin) != 0u) {
            const float blk_max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
            if (blk_max > best_val) {
                for (size_t k = 0; k < 16; ++k) {
                    const float v = x[i + k];
                    if (v > best_val) {
                        best_val = v;
                        best_idx = static_cast<int32_t>(i + k);
                    }
                }
            }
        } else {
            for (size_t k = 0; k < 16; ++k) {
                const float v = x[i + k];
                if (std::isfinite(v) && v > best_val) {
                    best_val = v;
                    best_idx = static_cast<int32_t>(i + k);
                }
            }
        }
    }
#endif
    for (; i < n; ++i) {
        const float v = x[i];
        if (std::isfinite(v) && v > best_val) {
            best_val = v;
            best_idx = static_cast<int32_t>(i);
        }
    }
    return best_idx;
}

void transpose_thd_to_htd(
    const float* src,
    float*       dst,
    int32_t      T,
    int32_t      H,
    int32_t      D,
    ThreadPool*  pool
) noexcept {
    if (!src || !dst || T <= 0 || H <= 0 || D <= 0) return;
    const bool use_pool = (pool && pool->num_threads() > 1 && static_cast<int64_t>(T) * H * D >= 32768 && H > 1);
    const size_t row_bytes = static_cast<size_t>(D) * sizeof(float);
    const size_t src_t_stride = static_cast<size_t>(H) * D;

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(H), 1,
                 [&](int64_t h_begin, int64_t h_end, int32_t) {
        for (int64_t hi = h_begin; hi < h_end; ++hi) {
            const int32_t h = static_cast<int32_t>(hi);
            float* dst_h = dst + static_cast<size_t>(h) * T * D;
            const float* src_h = src + static_cast<size_t>(h) * D;
            for (int32_t t = 0; t < T; ++t) {
                std::memcpy(dst_h + static_cast<size_t>(t) * D,
                            src_h + static_cast<size_t>(t) * src_t_stride,
                            row_bytes);
            }
        }
    });
}

/* ========================================================================== */
/* Normalization (RMSNorm & LayerNorm)                                        */
/* ========================================================================== */

void rms_norm(
    const float*      x,
    const TensorView& weight,
    float*            y,
    int32_t           rows,
    int32_t           dim,
    float             eps,
    bool              fp16_safe,
    ThreadPool*       pool
) noexcept {
    if (!x || !y || !weight.valid() || rows <= 0 || dim <= 0) return;

    alignas(64) float w_stack[4096];
    std::vector<float> w_heap;
    float* w = w_stack;
    if (dim > 4096) {
        w_heap.resize(static_cast<size_t>(dim));
        w = w_heap.data();
    }
    load_tensor_to_f32(weight, w, static_cast<size_t>(dim));

    const double eps_eff = fp16_safe ? std::max(static_cast<double>(eps), 1e-12) : static_cast<double>(eps);
    const double inv_dim = 1.0 / static_cast<double>(dim);
    const bool use_pool = (pool && pool->num_threads() > 1 &&
                           static_cast<int64_t>(rows) * dim >= 65536 && rows >= 8);
    const int64_t min_chunk = std::max<int64_t>(1, (static_cast<int64_t>(rows) + 7) / 8);

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(rows), min_chunk,
                 [&](int64_t r_begin, int64_t r_end, int32_t) {
        for (int64_t ri = r_begin; ri < r_end; ++ri) {
            const float* xr = x + static_cast<size_t>(ri) * dim;
            float* yr = y + static_cast<size_t>(ri) * dim;

            float scale = 1.0f;
            if (fp16_safe) {
                // Single-pass simultaneous max_abs + sum_sq!
                // Mathematically identical to (1/s) / sqrt(sum((x/s)^2)/dim + eps_eff)
                //   == 1 / sqrt(sum(x^2)/dim + s^2 * eps_eff) whenever 1e-18 < max_abs < 1e18.
                float max_abs = 0.0f;
                float sum_sq_f = 0.0f;
                int32_t i = 0;
#if KIRINKI_NN_NEON
                float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
                float32x4_t vm2 = vdupq_n_f32(0.0f), vm3 = vdupq_n_f32(0.0f);
                float32x4_t s0  = vdupq_n_f32(0.0f), s1  = vdupq_n_f32(0.0f);
                float32x4_t s2  = vdupq_n_f32(0.0f), s3  = vdupq_n_f32(0.0f);
                for (; i + 16 <= dim; i += 16) {
                    const float32x4_t x0 = vld1q_f32(xr + i);
                    const float32x4_t x1 = vld1q_f32(xr + i + 4);
                    const float32x4_t x2 = vld1q_f32(xr + i + 8);
                    const float32x4_t x3 = vld1q_f32(xr + i + 12);
                    vm0 = vmaxq_f32(vm0, vabsq_f32(x0));
                    vm1 = vmaxq_f32(vm1, vabsq_f32(x1));
                    vm2 = vmaxq_f32(vm2, vabsq_f32(x2));
                    vm3 = vmaxq_f32(vm3, vabsq_f32(x3));
                    s0  = vfmaq_f32(s0, x0, x0);
                    s1  = vfmaq_f32(s1, x1, x1);
                    s2  = vfmaq_f32(s2, x2, x2);
                    s3  = vfmaq_f32(s3, x3, x3);
                }
                for (; i + 4 <= dim; i += 4) {
                    const float32x4_t x0 = vld1q_f32(xr + i);
                    vm0 = vmaxq_f32(vm0, vabsq_f32(x0));
                    s0  = vfmaq_f32(s0, x0, x0);
                }
                max_abs  = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
                sum_sq_f = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
                for (; i < dim; ++i) {
                    const float v = xr[i];
                    const float a = std::fabs(v);
                    if (a > max_abs) max_abs = a;
                    sum_sq_f += v * v;
                }

                const double s_d = std::max(static_cast<double>(max_abs), 1e-4);
                if (max_abs == 0.0f) {
                    scale = static_cast<float>((1.0 / s_d) / std::sqrt(eps_eff));
                } else if (max_abs > 1e-18f && max_abs < 1e18f) {
                    scale = static_cast<float>(
                        1.0 / std::sqrt(static_cast<double>(sum_sq_f) * inv_dim + (s_d * s_d) * eps_eff));
                } else {
                    const double inv_s_d = 1.0 / s_d;
                    double sum_sq = 0.0;
                    for (int32_t j = 0; j < dim; ++j) {
                        const double xs = static_cast<double>(xr[j]) * inv_s_d;
                        sum_sq += xs * xs;
                    }
                    scale = static_cast<float>(inv_s_d / std::sqrt(sum_sq * inv_dim + eps_eff));
                }
            } else {
                double sum_sq = 0.0;
                int32_t j = 0;
#if KIRINKI_NN_NEON
                // Use ARMv8.0-A FP64 NEON to avoid overflow on arbitrarily large unscaled inputs.
                float64x2_t d0 = vdupq_n_f64(0.0);
                float64x2_t d1 = vdupq_n_f64(0.0);
                for (; j + 4 <= dim; j += 4) {
                    const float32x4_t vx = vld1q_f32(xr + j);
                    const float64x2_t lo = vcvt_f64_f32(vget_low_f32(vx));
                    const float64x2_t hi = vcvt_high_f64_f32(vx);
                    d0 = vfmaq_f64(d0, lo, lo);
                    d1 = vfmaq_f64(d1, hi, hi);
                }
                sum_sq = vaddvq_f64(vaddq_f64(d0, d1));
#endif
                for (; j < dim; ++j) {
                    const double v = static_cast<double>(xr[j]);
                    sum_sq += v * v;
                }
                scale = static_cast<float>(1.0 / std::sqrt(sum_sq * inv_dim + eps_eff));
            }

            int32_t j = 0;
#if KIRINKI_NN_NEON
            const float32x4_t vs = vdupq_n_f32(scale);
            for (; j + 16 <= dim; j += 16) {
                vst1q_f32(yr + j,      vmulq_f32(vmulq_f32(vld1q_f32(xr + j),      vs), vld1q_f32(w + j)));
                vst1q_f32(yr + j + 4,  vmulq_f32(vmulq_f32(vld1q_f32(xr + j + 4),  vs), vld1q_f32(w + j + 4)));
                vst1q_f32(yr + j + 8,  vmulq_f32(vmulq_f32(vld1q_f32(xr + j + 8),  vs), vld1q_f32(w + j + 8)));
                vst1q_f32(yr + j + 12, vmulq_f32(vmulq_f32(vld1q_f32(xr + j + 12), vs), vld1q_f32(w + j + 12)));
            }
            for (; j + 4 <= dim; j += 4) {
                vst1q_f32(yr + j, vmulq_f32(vmulq_f32(vld1q_f32(xr + j), vs), vld1q_f32(w + j)));
            }
#endif
            for (; j < dim; ++j) {
                yr[j] = xr[j] * scale * w[j];
            }
        }
    });
}

void rms_norm_heads_inplace(
    float*            x,
    const TensorView& weight,
    int32_t           T,
    int32_t           num_heads,
    int32_t           head_dim,
    float             eps,
    bool              fp16_safe,
    ThreadPool*       pool
) noexcept {
    rms_norm(x, weight, x, T * num_heads, head_dim, eps, fp16_safe, pool);
}

void layer_norm(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    float*            y,
    int32_t           rows,
    int32_t           dim,
    float             eps,
    ThreadPool*       pool
) noexcept {
    if (!x || !y || !weight.valid() || rows <= 0 || dim <= 0) return;

    alignas(64) float w_stack[4096];
    alignas(64) float b_stack[4096];
    std::vector<float> w_heap, b_heap;
    float* w = w_stack;
    float* b = b_stack;
    if (dim > 4096) {
        w_heap.resize(static_cast<size_t>(dim));
        b_heap.resize(static_cast<size_t>(dim));
        w = w_heap.data();
        b = b_heap.data();
    }
    load_tensor_to_f32(weight, w, static_cast<size_t>(dim));
    const bool has_bias = (bias != nullptr && bias->valid());
    if (has_bias) {
        load_tensor_to_f32(*bias, b, static_cast<size_t>(dim));
    }

    const double inv_dim = 1.0 / static_cast<double>(dim);
    const double eps_d   = static_cast<double>(eps);
    const bool use_pool = (pool && pool->num_threads() > 1 &&
                           static_cast<int64_t>(rows) * dim >= 32768 && rows >= 8);
    const int64_t min_chunk = std::max<int64_t>(1, (static_cast<int64_t>(rows) + 7) / 8);

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(rows), min_chunk,
                 [&](int64_t r_begin, int64_t r_end, int32_t) {
        for (int64_t ri = r_begin; ri < r_end; ++ri) {
            const float* xr = x + static_cast<size_t>(ri) * dim;
            float* yr = y + static_cast<size_t>(ri) * dim;

            // Pass 1: mean via 4-way unrolled NEON FP32
            double sum = 0.0;
            int32_t j = 0;
#if KIRINKI_NN_NEON
            float32x4_t m0 = vdupq_n_f32(0.0f);
            float32x4_t m1 = vdupq_n_f32(0.0f);
            float32x4_t m2 = vdupq_n_f32(0.0f);
            float32x4_t m3 = vdupq_n_f32(0.0f);
            for (; j + 16 <= dim; j += 16) {
                m0 = vaddq_f32(m0, vld1q_f32(xr + j));
                m1 = vaddq_f32(m1, vld1q_f32(xr + j + 4));
                m2 = vaddq_f32(m2, vld1q_f32(xr + j + 8));
                m3 = vaddq_f32(m3, vld1q_f32(xr + j + 12));
            }
            for (; j + 4 <= dim; j += 4) {
                m0 = vaddq_f32(m0, vld1q_f32(xr + j));
            }
            sum = static_cast<double>(vaddvq_f32(vaddq_f32(vaddq_f32(m0, m1), vaddq_f32(m2, m3))));
#endif
            for (; j < dim; ++j) sum += static_cast<double>(xr[j]);
            const float mean_f = static_cast<float>(sum * inv_dim);

            // Pass 2: centered variance via 4-way unrolled NEON FP32
            double var_sum = 0.0;
            j = 0;
#if KIRINKI_NN_NEON
            const float32x4_t vmean = vdupq_n_f32(mean_f);
            float32x4_t v0 = vdupq_n_f32(0.0f);
            float32x4_t v1 = vdupq_n_f32(0.0f);
            float32x4_t v2 = vdupq_n_f32(0.0f);
            float32x4_t v3 = vdupq_n_f32(0.0f);
            for (; j + 16 <= dim; j += 16) {
                const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + j),      vmean);
                const float32x4_t d1 = vsubq_f32(vld1q_f32(xr + j + 4),  vmean);
                const float32x4_t d2 = vsubq_f32(vld1q_f32(xr + j + 8),  vmean);
                const float32x4_t d3 = vsubq_f32(vld1q_f32(xr + j + 12), vmean);
                v0 = vfmaq_f32(v0, d0, d0);
                v1 = vfmaq_f32(v1, d1, d1);
                v2 = vfmaq_f32(v2, d2, d2);
                v3 = vfmaq_f32(v3, d3, d3);
            }
            for (; j + 4 <= dim; j += 4) {
                const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + j), vmean);
                v0 = vfmaq_f32(v0, d0, d0);
            }
            var_sum = static_cast<double>(vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3))));
#endif
            for (; j < dim; ++j) {
                const float d = xr[j] - mean_f;
                var_sum += static_cast<double>(d * d);
            }
            const float inv_std = static_cast<float>(1.0 / std::sqrt(var_sum * inv_dim + eps_d));

            // Pass 3: affine output
            j = 0;
#if KIRINKI_NN_NEON
            const float32x4_t vistd = vdupq_n_f32(inv_std);
            if (has_bias) {
                for (; j + 16 <= dim; j += 16) {
                    const float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j),      vmean), vistd);
                    const float32x4_t n1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j + 4),  vmean), vistd);
                    const float32x4_t n2 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j + 8),  vmean), vistd);
                    const float32x4_t n3 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j + 12), vmean), vistd);
                    vst1q_f32(yr + j,      vfmaq_f32(vld1q_f32(b + j),      n0, vld1q_f32(w + j)));
                    vst1q_f32(yr + j + 4,  vfmaq_f32(vld1q_f32(b + j + 4),  n1, vld1q_f32(w + j + 4)));
                    vst1q_f32(yr + j + 8,  vfmaq_f32(vld1q_f32(b + j + 8),  n2, vld1q_f32(w + j + 8)));
                    vst1q_f32(yr + j + 12, vfmaq_f32(vld1q_f32(b + j + 12), n3, vld1q_f32(w + j + 12)));
                }
                for (; j + 4 <= dim; j += 4) {
                    const float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j), vmean), vistd);
                    vst1q_f32(yr + j, vfmaq_f32(vld1q_f32(b + j), n0, vld1q_f32(w + j)));
                }
            } else {
                for (; j + 16 <= dim; j += 16) {
                    const float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j),      vmean), vistd);
                    const float32x4_t n1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j + 4),  vmean), vistd);
                    const float32x4_t n2 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j + 8),  vmean), vistd);
                    const float32x4_t n3 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j + 12), vmean), vistd);
                    vst1q_f32(yr + j,      vmulq_f32(n0, vld1q_f32(w + j)));
                    vst1q_f32(yr + j + 4,  vmulq_f32(n1, vld1q_f32(w + j + 4)));
                    vst1q_f32(yr + j + 8,  vmulq_f32(n2, vld1q_f32(w + j + 8)));
                    vst1q_f32(yr + j + 12, vmulq_f32(n3, vld1q_f32(w + j + 12)));
                }
                for (; j + 4 <= dim; j += 4) {
                    const float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + j), vmean), vistd);
                    vst1q_f32(yr + j, vmulq_f32(n0, vld1q_f32(w + j)));
                }
            }
#endif
            if (has_bias) {
                for (; j < dim; ++j) {
                    yr[j] = (xr[j] - mean_f) * inv_std * w[j] + b[j];
                }
            } else {
                for (; j < dim; ++j) {
                    yr[j] = (xr[j] - mean_f) * inv_std * w[j];
                }
            }
        }
    });
}

/* ========================================================================== */
/* 2D Convolution & 5-Conv2d FastConformer Subsampler                         */
/* ========================================================================== */

void conv2d_depthwise_3x3_s2_p1(
    const float*      in,
    const TensorView& weight,
    const TensorView* bias,
    float*            out,
    int32_t           C,
    int32_t           H,
    int32_t           W,
    ThreadPool*       pool
) {
    if (!in || !out || !weight.valid() || C <= 0 || H <= 0 || W <= 0) return;
    conv2d_dw_3x3_s2_p1_masked(in, weight, bias, out, C, H, W, nullptr, pool);
}

void conv2d_pointwise_1x1(
    const float*      in,
    const TensorView& weight,
    const TensorView* bias,
    float*            out,
    int32_t           C_in,
    int32_t           H,
    int32_t           W,
    float*            scratch_hwc,
    ThreadPool*       pool,
    uint32_t          isa_flags
) {
    if (!in || !out || !weight.valid() || C_in <= 0 || H <= 0 || W <= 0) return;
    const int32_t C_out = static_cast<int32_t>(weight.rows());
    const int32_t HW    = H * W;

    std::vector<float> tmp_buf;
    float* x_hwc = scratch_hwc;
    if (!x_hwc) {
        tmp_buf.resize(static_cast<size_t>(HW) * static_cast<size_t>(C_in + C_out));
        x_hwc = tmp_buf.data();
    }
    float* y_hwc = x_hwc + static_cast<size_t>(HW) * static_cast<size_t>(C_in);

    // Parallel NEON-tiled transpose [C_in, HW] -> [HW, C_in]
    transpose_2d_f32(in, x_hwc, C_in, HW, pool);

    linear(x_hwc, weight, bias, y_hwc, HW, pool, isa_flags, false);

    // Parallel NEON-tiled transpose [HW, C_out] -> [C_out, HW]
    transpose_2d_f32(y_hwc, out, HW, C_out, pool);
}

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
    ThreadPool*       pool,
    uint32_t          isa_flags
) {
    if (!in || !out || !weight.valid() || C_in <= 0 || H_in <= 0 || W_in <= 0 || groups <= 0) return;

    const int32_t C_out   = static_cast<int32_t>(weight.shape(0));
    const int32_t C_per_g = static_cast<int32_t>(weight.shape(1));
    const int32_t kH      = static_cast<int32_t>(weight.shape(2));
    const int32_t kW      = static_cast<int32_t>(weight.shape(3));

    if (kH == 1 && kW == 1 && stride_h == 1 && stride_w == 1 && pad_h == 0 && pad_w == 0 && groups == 1) {
        conv2d_pointwise_1x1(in, weight, bias, out, C_in, H_in, W_in, nullptr, pool, isa_flags);
        return;
    }
    if (kH == 3 && kW == 3 && stride_h == 2 && stride_w == 2 && pad_h == 1 && pad_w == 1) {
        if (groups == C_in && C_out == C_in && C_per_g == 1) {
            conv2d_dw_3x3_s2_p1_masked(in, weight, bias, out, C_in, H_in, W_in, nullptr, pool);
            return;
        }
        if (groups == 1 && C_in == 1 && C_per_g == 1) {
            conv2d_c0_3x3_s2_p1_impl<0>(in, weight, bias, out, H_in, W_in, nullptr, pool, isa_flags);
            return;
        }
    }

    const int32_t H_out = (H_in + 2 * pad_h - kH) / stride_h + 1;
    const int32_t W_out = (W_in + 2 * pad_w - kW) / stride_w + 1;
    if (H_out <= 0 || W_out <= 0) return;

    const int32_t C_out_per_g = C_out / groups;
    const bool has_bias = (bias != nullptr && bias->valid());

    parallel_for(pool, static_cast<int64_t>(C_out), 8, [&](int64_t co_begin, int64_t co_end, int32_t) {
        const size_t k_elems = static_cast<size_t>(C_per_g) * kH * kW;
        std::vector<float> w_row(k_elems);

        for (int64_t coi = co_begin; coi < co_end; ++coi) {
            const int32_t co = static_cast<int32_t>(coi);
            const int32_t g  = co / C_out_per_g;
            const int32_t ci_base = g * C_per_g;
            const float b_val = has_bias ? load_scalar_tensor_elem(*bias, static_cast<size_t>(co)) : 0.0f;

            dequantize_row_f32(weight, static_cast<uint32_t>(co), w_row.data(), isa_flags);
            float* out_c = out + static_cast<size_t>(co) * H_out * W_out;

            for (int32_t oh = 0; oh < H_out; ++oh) {
                const int32_t ih_base = oh * stride_h - pad_h;
                float* out_row = out_c + static_cast<size_t>(oh) * W_out;
                for (int32_t ow = 0; ow < W_out; ++ow) {
                    const int32_t iw_base = ow * stride_w - pad_w;
                    float sum = b_val;
                    for (int32_t ci = 0; ci < C_per_g; ++ci) {
                        const float* in_c = in + static_cast<size_t>(ci_base + ci) * H_in * W_in;
                        const float* w_ci = w_row.data() + static_cast<size_t>(ci) * kH * kW;
                        for (int32_t kh = 0; kh < kH; ++kh) {
                            const int32_t ih = ih_base + kh;
                            if (ih < 0 || ih >= H_in) continue;
                            const float* in_row = in_c + static_cast<size_t>(ih) * W_in;
                            const float* w_kh   = w_ci + static_cast<size_t>(kh) * kW;
                            for (int32_t kw = 0; kw < kW; ++kw) {
                                const int32_t iw = iw_base + kw;
                                if (iw >= 0 && iw < W_in) {
                                    sum += in_row[iw] * w_kh[kw];
                                }
                            }
                        }
                    }
                    out_row[ow] = sum;
                }
            }
        }
    });
}

size_t fastconformer_subsampler_scratch_floats(
    int32_t t_mel,
    int32_t n_mels,
    int32_t conv_channels
) noexcept {
    if (t_mel <= 0 || n_mels <= 0 || conv_channels <= 0) return 0u;
    const int32_t t1 = (t_mel - 1) / 2 + 1;
    const int32_t f1 = (n_mels - 1) / 2 + 1;
    const int32_t t2 = (t1 - 1) / 2 + 1;
    const int32_t f2 = (f1 - 1) / 2 + 1;
    const int32_t t3 = (t2 - 1) / 2 + 1;
    const int32_t f3 = (f2 - 1) / 2 + 1;

    const size_t s_in0  = static_cast<size_t>(t_mel) * n_mels;
    const size_t s_buf0 = std::max(
        static_cast<size_t>(conv_channels) * t1 * f1,
        static_cast<size_t>(2) * conv_channels * t2 * f2);
    const size_t s_buf1 = std::max(
        static_cast<size_t>(conv_channels) * t2 * f2,
        static_cast<size_t>(2) * conv_channels * t3 * f3);
    const size_t s_masks = static_cast<size_t>(t1 + t2 + t3);
    return s_in0 + s_buf0 + s_buf1 + s_masks;
}

void fastconformer_subsampler(
    const float*                          mel,
    const float*                          mel_mask,
    const FastConformerSubsamplerWeights& weights,
    int32_t                               t_mel,
    int32_t                               n_mels,
    float*                                out,
    float*                                out_mask,
    float*                                scratch,
    ThreadPool*                           pool,
    uint32_t                              isa_flags
) {
    if (!mel || !out || t_mel <= 0 || n_mels <= 0) return;

    const int32_t C  = static_cast<int32_t>(weights.c0_w.shape(0));
    const int32_t t1 = (t_mel - 1) / 2 + 1;
    const int32_t f1 = (n_mels - 1) / 2 + 1;
    const int32_t t2 = (t1 - 1) / 2 + 1;
    const int32_t f2 = (f1 - 1) / 2 + 1;
    const int32_t t3 = (t2 - 1) / 2 + 1;
    const int32_t f3 = (f2 - 1) / 2 + 1;

    const size_t s_in0  = static_cast<size_t>(t_mel) * n_mels;
    const size_t s_buf0 = std::max(
        static_cast<size_t>(C) * t1 * f1,
        static_cast<size_t>(2) * C * t2 * f2);
    const size_t s_buf1 = std::max(
        static_cast<size_t>(C) * t2 * f2,
        static_cast<size_t>(2) * C * t3 * f3);
    const size_t total_scratch = s_in0 + s_buf0 + s_buf1 + static_cast<size_t>(t1 + t2 + t3);

    std::vector<float> local_scratch;
    if (!scratch) {
        local_scratch.resize(total_scratch);
        scratch = local_scratch.data();
    }

    float* in0  = scratch;
    float* buf0 = in0 + s_in0;
    float* buf1 = buf0 + s_buf0;
    float* m1   = buf1 + s_buf1;
    float* m2   = m1 + t1;
    float* m3   = m2 + t2;

    const bool do_mask   = (mel_mask != nullptr);
    const bool mask_conv = do_mask && weights.mask_after_all_conv;

    if (do_mask) {
        for (int32_t i = 0; i < t1; ++i) m1[i] = mel_mask[i * 2];
        for (int32_t i = 0; i < t2; ++i) m2[i] = m1[i * 2];
        for (int32_t i = 0; i < t3; ++i) m3[i] = m2[i * 2];
    } else {
        std::fill(m1, m1 + t1, 1.0f);
        std::fill(m2, m2 + t2, 1.0f);
        std::fill(m3, m3 + t3, 1.0f);
    }
    if (out_mask) {
        std::memcpy(out_mask, m3, static_cast<size_t>(t3) * sizeof(float));
    }

    const float* c0_in = mel;
    if (mask_conv) {
        bool any_masked = false;
        for (int32_t t = 0; t < t_mel; ++t) {
            if (mel_mask[t] != 1.0f) {
                any_masked = true;
                break;
            }
        }
        if (any_masked) {
            for (int32_t t = 0; t < t_mel; ++t) {
                const float m = mel_mask[t];
                const float* src = mel + static_cast<size_t>(t) * n_mels;
                float* dst = in0 + static_cast<size_t>(t) * n_mels;
                if (m == 0.0f) {
                    std::memset(dst, 0, static_cast<size_t>(n_mels) * sizeof(float));
                } else if (m == 1.0f) {
                    std::memcpy(dst, src, static_cast<size_t>(n_mels) * sizeof(float));
                } else {
                    for (int32_t f = 0; f < n_mels; ++f) dst[f] = src[f] * m;
                }
            }
            c0_in = in0;
        }
    }

    const float* m1_ptr = mask_conv ? m1 : nullptr;
    const float* m2_ptr = mask_conv ? m2 : nullptr;
    const float* m3_ptr = mask_conv ? m3 : nullptr;
    const bool is_silu  = (weights.activation == SubsamplerAct::SiLU);

    // 1. Conv0: [1, t_mel, n_mels] -> [C, t1, f1] with fused mask + SiLU/ReLU in registers
    if (is_silu) {
        conv2d_c0_3x3_s2_p1_impl<1>(c0_in, weights.c0_w, &weights.c0_b, buf0, t_mel, n_mels, m1_ptr, pool, isa_flags);
    } else {
        conv2d_c0_3x3_s2_p1_impl<2>(c0_in, weights.c0_w, &weights.c0_b, buf0, t_mel, n_mels, m1_ptr, pool, isa_flags);
    }

    // 2. DW1: [C, t1, f1] -> [C, t2, f2] with fused mask
    conv2d_dw_3x3_s2_p1_masked(buf0, weights.dw1_w, &weights.dw1_b, buf1, C, t1, f1, m2_ptr, pool);

    // 3. PW1: [C, t2, f2] -> [C, t2, f2] with fused output transpose + mask + SiLU/ReLU (uses buf0 as HWC scratch)
    {
        const int32_t hw2 = t2 * f2;
        float* x_hwc = buf0;
        float* y_hwc = buf0 + static_cast<size_t>(hw2) * C;
        transpose_2d_f32(buf1, x_hwc, C, hw2, pool);
        linear(x_hwc, weights.pw1_w, &weights.pw1_b, y_hwc, hw2, pool, isa_flags, false);
        if (is_silu) {
            transpose_hwc_to_chw_masked_act_impl<1>(y_hwc, buf1, t2, f2, C, m2_ptr, pool);
        } else {
            transpose_hwc_to_chw_masked_act_impl<2>(y_hwc, buf1, t2, f2, C, m2_ptr, pool);
        }
    }

    // 4. DW2: [C, t2, f2] -> [C, t3, f3] with fused mask
    conv2d_dw_3x3_s2_p1_masked(buf1, weights.dw2_w, &weights.dw2_b, buf0, C, t2, f2, m3_ptr, pool);

    // 5 & 6. PW2 + direct [t3, f3, C] -> [t3, C, f3] transpose with fused mask + SiLU/ReLU into buf0
    {
        const int32_t hw3 = t3 * f3;
        float* x_hwc = buf1;
        float* y_hwc = buf1 + static_cast<size_t>(hw3) * C;
        transpose_2d_f32(buf0, x_hwc, C, hw3, pool);
        linear(x_hwc, weights.pw2_w, &weights.pw2_b, y_hwc, hw3, pool, isa_flags, false);
        if (is_silu) {
            transpose_tfc_to_tcf_masked_act_impl<1>(y_hwc, buf0, t3, f3, C, m3_ptr, pool);
        } else {
            transpose_tfc_to_tcf_masked_act_impl<2>(y_hwc, buf0, t3, f3, C, m3_ptr, pool);
        }
    }

    // 7. Linear out: [t3, C * f3] -> [t3, D_out]
    linear(buf0, weights.out_w, &weights.out_b, out, t3, pool, isa_flags, false);
}

/* ========================================================================== */
/* 1D Depthwise Convolution (Conformer ConvModule, k=9, BN-folded)            */
/* ========================================================================== */

void conv1d_depthwise_time_major(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    float*            y,
    int32_t           T,
    int32_t           C,
    int32_t           kernel_size,
    bool              apply_silu,
    ThreadPool*       pool
) {
    if (!x || !y || !weight.valid() || T <= 0 || C <= 0 || kernel_size <= 0) return;

    const int32_t pad = kernel_size / 2;
    const size_t ck   = static_cast<size_t>(C) * kernel_size;

    // Stack-allocated fast buffers for common Conformer dimensions (C <= 1024, K = 9 -> 36 KiB).
    alignas(64) float w_kc_stack[9 * 1024];
    alignas(64) float b_stack[4096];
    std::vector<float> w_kc_heap, b_heap;

    float* w_kc = w_kc_stack;
    if (ck > 9u * 1024u) {
        w_kc_heap.resize(ck);
        w_kc = w_kc_heap.data();
    }

    // Direct transpose [C, K] -> [K, C] (NEON 4x4 FP16->FP32 path for common Conformer weights).
    if (weight.dtype() == KBIN_DTYPE_FP16) {
        const uint16_t* w16 = weight.fp16();
        int32_t c = 0;
#if KIRINKI_NN_NEON
        for (; c + 4 <= C; c += 4) {
            const uint16_t* s0 = w16 + static_cast<size_t>(c)     * kernel_size;
            const uint16_t* s1 = s0 + kernel_size;
            const uint16_t* s2 = s1 + kernel_size;
            const uint16_t* s3 = s2 + kernel_size;
            int32_t k = 0;
            for (; k + 4 <= kernel_size; k += 4) {
                float32x4_t r0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s0 + k)));
                float32x4_t r1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s1 + k)));
                float32x4_t r2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s2 + k)));
                float32x4_t r3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s3 + k)));
                transpose4x4_f32(r0, r1, r2, r3);
                vst1q_f32(w_kc + static_cast<size_t>(k)     * C + c, r0);
                vst1q_f32(w_kc + static_cast<size_t>(k + 1) * C + c, r1);
                vst1q_f32(w_kc + static_cast<size_t>(k + 2) * C + c, r2);
                vst1q_f32(w_kc + static_cast<size_t>(k + 3) * C + c, r3);
            }
            for (; k < kernel_size; ++k) {
                float* dk = w_kc + static_cast<size_t>(k) * C + c;
                dk[0] = fp16_to_f32(s0[k]);
                dk[1] = fp16_to_f32(s1[k]);
                dk[2] = fp16_to_f32(s2[k]);
                dk[3] = fp16_to_f32(s3[k]);
            }
        }
#endif
        for (; c < C; ++c) {
            const uint16_t* sc = w16 + static_cast<size_t>(c) * kernel_size;
            for (int32_t k = 0; k < kernel_size; ++k) {
                w_kc[static_cast<size_t>(k) * C + c] = fp16_to_f32(sc[k]);
            }
        }
    } else if (weight.dtype() == KBIN_DTYPE_FP32) {
        transpose_2d_f32(weight.fp32(), w_kc, C, kernel_size, nullptr);
    } else {
        std::memset(w_kc, 0, ck * sizeof(float));
    }

    float* b_f32 = b_stack;
    if (C > 4096) {
        b_heap.resize(static_cast<size_t>(C));
        b_f32 = b_heap.data();
    }
    if (bias && bias->valid()) {
        load_tensor_to_f32(*bias, b_f32, static_cast<size_t>(C));
    } else {
        std::memset(b_f32, 0, static_cast<size_t>(C) * sizeof(float));
    }

    const bool use_pool = (pool && pool->num_threads() > 1 && static_cast<int64_t>(T) * C >= 16384 && T >= 4);
    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(T), 8,
                 [&](int64_t t_begin, int64_t t_end, int32_t) {
        for (int64_t ti = t_begin; ti < t_end; ++ti) {
            const int32_t t = static_cast<int32_t>(ti);
            float* yt = y + static_cast<size_t>(t) * C;

            // Specialized register-accumulated fast path for interior k=9 Conformer ConvModule.
            if (kernel_size == 9 && t >= 4 && t + 4 < T) {
                const float* x0 = x + static_cast<size_t>(t - 4) * C;
                const float* x1 = x0 + C;
                const float* x2 = x1 + C;
                const float* x3 = x2 + C;
                const float* x4 = x3 + C;
                const float* x5 = x4 + C;
                const float* x6 = x5 + C;
                const float* x7 = x6 + C;
                const float* x8 = x7 + C;

                const float* w0 = w_kc;
                const float* w1 = w0 + C;
                const float* w2 = w1 + C;
                const float* w3 = w2 + C;
                const float* w4 = w3 + C;
                const float* w5 = w4 + C;
                const float* w6 = w5 + C;
                const float* w7 = w6 + C;
                const float* w8 = w7 + C;

                int32_t c = 0;
#if KIRINKI_NN_NEON
                for (; c + 8 <= C; c += 8) {
                    float32x4_t a0 = vld1q_f32(b_f32 + c);
                    float32x4_t a1 = vld1q_f32(b_f32 + c + 4);
                    a0 = vfmaq_f32(a0, vld1q_f32(x0 + c),     vld1q_f32(w0 + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(x0 + c + 4), vld1q_f32(w0 + c + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(x1 + c),     vld1q_f32(w1 + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(x1 + c + 4), vld1q_f32(w1 + c + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(x2 + c),     vld1q_f32(w2 + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(x2 + c + 4), vld1q_f32(w2 + c + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(x3 + c),     vld1q_f32(w3 + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(x3 + c + 4), vld1q_f32(w3 + c + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(x4 + c),     vld1q_f32(w4 + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(x4 + c + 4), vld1q_f32(w4 + c + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(x5 + c),     vld1q_f32(w5 + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(x5 + c + 4), vld1q_f32(w5 + c + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(x6 + c),     vld1q_f32(w6 + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(x6 + c + 4), vld1q_f32(w6 + c + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(x7 + c),     vld1q_f32(w7 + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(x7 + c + 4), vld1q_f32(w7 + c + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(x8 + c),     vld1q_f32(w8 + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(x8 + c + 4), vld1q_f32(w8 + c + 4));
                    if (apply_silu) {
                        a0 = silu_ps_neon(a0);
                        a1 = silu_ps_neon(a1);
                    }
                    vst1q_f32(yt + c,     a0);
                    vst1q_f32(yt + c + 4, a1);
                }
                for (; c + 4 <= C; c += 4) {
                    float32x4_t a0 = vld1q_f32(b_f32 + c);
                    a0 = vfmaq_f32(a0, vld1q_f32(x0 + c), vld1q_f32(w0 + c));
                    a0 = vfmaq_f32(a0, vld1q_f32(x1 + c), vld1q_f32(w1 + c));
                    a0 = vfmaq_f32(a0, vld1q_f32(x2 + c), vld1q_f32(w2 + c));
                    a0 = vfmaq_f32(a0, vld1q_f32(x3 + c), vld1q_f32(w3 + c));
                    a0 = vfmaq_f32(a0, vld1q_f32(x4 + c), vld1q_f32(w4 + c));
                    a0 = vfmaq_f32(a0, vld1q_f32(x5 + c), vld1q_f32(w5 + c));
                    a0 = vfmaq_f32(a0, vld1q_f32(x6 + c), vld1q_f32(w6 + c));
                    a0 = vfmaq_f32(a0, vld1q_f32(x7 + c), vld1q_f32(w7 + c));
                    a0 = vfmaq_f32(a0, vld1q_f32(x8 + c), vld1q_f32(w8 + c));
                    if (apply_silu) a0 = silu_ps_neon(a0);
                    vst1q_f32(yt + c, a0);
                }
#endif
                for (; c < C; ++c) {
                    float s = b_f32[c]
                        + x0[c] * w0[c] + x1[c] * w1[c] + x2[c] * w2[c]
                        + x3[c] * w3[c] + x4[c] * w4[c] + x5[c] * w5[c]
                        + x6[c] * w6[c] + x7[c] * w7[c] + x8[c] * w8[c];
                    if (apply_silu) s *= fast_sigmoid(s);
                    yt[c] = s;
                }
                continue;
            }

            // General / boundary frame path
            const int32_t k_lo = std::max(0, pad - t);
            const int32_t k_hi = std::min(kernel_size, T + pad - t);
            int32_t c = 0;
#if KIRINKI_NN_NEON
            for (; c + 8 <= C; c += 8) {
                float32x4_t a0 = vld1q_f32(b_f32 + c);
                float32x4_t a1 = vld1q_f32(b_f32 + c + 4);
                for (int32_t k = k_lo; k < k_hi; ++k) {
                    const float* xt = x + static_cast<size_t>(t + k - pad) * C;
                    const float* wk = w_kc + static_cast<size_t>(k) * C;
                    a0 = vfmaq_f32(a0, vld1q_f32(xt + c),     vld1q_f32(wk + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(xt + c + 4), vld1q_f32(wk + c + 4));
                }
                if (apply_silu) {
                    a0 = silu_ps_neon(a0);
                    a1 = silu_ps_neon(a1);
                }
                vst1q_f32(yt + c,     a0);
                vst1q_f32(yt + c + 4, a1);
            }
            for (; c + 4 <= C; c += 4) {
                float32x4_t a0 = vld1q_f32(b_f32 + c);
                for (int32_t k = k_lo; k < k_hi; ++k) {
                    const float* xt = x + static_cast<size_t>(t + k - pad) * C;
                    const float* wk = w_kc + static_cast<size_t>(k) * C;
                    a0 = vfmaq_f32(a0, vld1q_f32(xt + c), vld1q_f32(wk + c));
                }
                if (apply_silu) a0 = silu_ps_neon(a0);
                vst1q_f32(yt + c, a0);
            }
#endif
            for (; c < C; ++c) {
                float s = b_f32[c];
                for (int32_t k = k_lo; k < k_hi; ++k) {
                    const float* xt = x + static_cast<size_t>(t + k - pad) * C;
                    const float* wk = w_kc + static_cast<size_t>(k) * C;
                    s += xt[c] * wk[c];
                }
                if (apply_silu) s *= fast_sigmoid(s);
                yt[c] = s;
            }
        }
    });
}

/* ========================================================================== */
/* Rotary Position Embedding (Split-Half RoPE)                                */
/* ========================================================================== */

void rope_build_cache(
    int32_t max_pos,
    int32_t head_dim,
    float   theta,
    float*  cos_half,
    float*  sin_half
) noexcept {
    if (!cos_half || !sin_half || max_pos <= 0 || head_dim <= 0) return;
    const int32_t half = head_dim / 2;
    std::vector<double> inv_freq(static_cast<size_t>(half));
    for (int32_t d = 0; d < half; ++d) {
        inv_freq[static_cast<size_t>(d)] =
            1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * d) / static_cast<double>(head_dim));
    }
    for (int32_t pos = 0; pos < max_pos; ++pos) {
        float* cp = cos_half + static_cast<size_t>(pos) * half;
        float* sp = sin_half + static_cast<size_t>(pos) * half;
        for (int32_t d = 0; d < half; ++d) {
            const double ang = static_cast<double>(pos) * inv_freq[static_cast<size_t>(d)];
            cp[d] = static_cast<float>(std::cos(ang));
            sp[d] = static_cast<float>(std::sin(ang));
        }
    }
}

void rope_apply_inplace(
    float*       x,
    int32_t      seq_len,
    int32_t      num_heads,
    int32_t      head_dim,
    int32_t      start_pos,
    const float* cos_half,
    const float* sin_half,
    ThreadPool*  pool
) noexcept {
    if (!x || !cos_half || !sin_half || seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return;
    const int32_t half = head_dim / 2;
    const bool use_pool = (pool && pool->num_threads() > 1 &&
                           static_cast<int64_t>(seq_len) * num_heads * head_dim >= 131072 && seq_len >= 8);

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(seq_len), 16,
                 [&](int64_t s_begin, int64_t s_end, int32_t) {
        for (int64_t si = s_begin; si < s_end; ++si) {
            const int32_t s   = static_cast<int32_t>(si);
            const int32_t pos = start_pos + s;
            const float* cp = cos_half + static_cast<size_t>(pos) * half;
            const float* sp = sin_half + static_cast<size_t>(pos) * half;
            for (int32_t h = 0; h < num_heads; ++h) {
                float* x0 = x + (static_cast<size_t>(s) * num_heads + h) * head_dim;
                float* x1 = x0 + half;
                int32_t d = 0;
#if KIRINKI_NN_NEON
                for (; d + 8 <= half; d += 8) {
                    const float32x4_t a0  = vld1q_f32(x0 + d);
                    const float32x4_t b0  = vld1q_f32(x1 + d);
                    const float32x4_t c0  = vld1q_f32(cp + d);
                    const float32x4_t sn0 = vld1q_f32(sp + d);
                    const float32x4_t a1  = vld1q_f32(x0 + d + 4);
                    const float32x4_t b1  = vld1q_f32(x1 + d + 4);
                    const float32x4_t c1  = vld1q_f32(cp + d + 4);
                    const float32x4_t sn1 = vld1q_f32(sp + d + 4);
                    vst1q_f32(x0 + d,     vfmsq_f32(vmulq_f32(a0, c0), b0, sn0));
                    vst1q_f32(x1 + d,     vfmaq_f32(vmulq_f32(b0, c0), a0, sn0));
                    vst1q_f32(x0 + d + 4, vfmsq_f32(vmulq_f32(a1, c1), b1, sn1));
                    vst1q_f32(x1 + d + 4, vfmaq_f32(vmulq_f32(b1, c1), a1, sn1));
                }
                for (; d + 4 <= half; d += 4) {
                    const float32x4_t a  = vld1q_f32(x0 + d);
                    const float32x4_t b  = vld1q_f32(x1 + d);
                    const float32x4_t vc = vld1q_f32(cp + d);
                    const float32x4_t vs = vld1q_f32(sp + d);
                    vst1q_f32(x0 + d, vfmsq_f32(vmulq_f32(a, vc), b, vs));
                    vst1q_f32(x1 + d, vfmaq_f32(vmulq_f32(b, vc), a, vs));
                }
#endif
                for (; d < half; ++d) {
                    const float a = x0[d];
                    const float b = x1[d];
                    const float c = cp[d];
                    const float sn = sp[d];
                    x0[d] = a * c - b * sn;
                    x1[d] = b * c + a * sn;
                }
            }
        }
    });
}

/* ========================================================================== */
/* Attention Kernels                                                          */
/* ========================================================================== */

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
    ThreadPool*  pool
) {
    if (!q || !k || !v || !out || T_q <= 0 || T_kv <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
        return;
    }

    // Compact valid key indices once (zero mask branches inside O(T_q * N_valid) inner loops).
    int32_t valid_stack[512];
    std::vector<int32_t> valid_heap;
    int32_t* valid_idx = valid_stack;
    int32_t n_valid = T_kv;
    bool all_valid = (key_mask == nullptr);
    if (key_mask) {
        if (T_kv > 512) {
            valid_heap.resize(static_cast<size_t>(T_kv));
            valid_idx = valid_heap.data();
        }
        n_valid = 0;
        for (int32_t j = 0; j < T_kv; ++j) {
            if (key_mask[j] > 0.5f) {
                valid_idx[n_valid++] = j;
            }
        }
        all_valid = (n_valid == T_kv);
    }

    if (n_valid == 0) {
        std::memset(out, 0, static_cast<size_t>(T_q) * num_heads * head_dim * sizeof(float));
        return;
    }

    const int32_t gqa_group = std::max(1, num_heads / num_kv_heads);
    const size_t kv_stride  = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t q_stride   = static_cast<size_t>(num_heads) * head_dim;
    const size_t d_bytes    = static_cast<size_t>(head_dim) * sizeof(float);
    const int32_t n_threads = (pool && pool->num_threads() > 1) ? pool->num_threads() : 1;
    const bool use_pool     = (n_threads > 1 && num_heads > 1 &&
                               static_cast<int64_t>(T_q) * n_valid * num_heads * head_dim >= 131072);

    // Split each head across `q_splits` query strips when num_heads is not divisible by n_threads
    // (e.g., 12 heads on 5 P-cores -> 60 strips = 12/core instead of 3 vs 2 heads!).
    const int32_t q_splits = (use_pool && (num_heads % n_threads) != 0 && T_q >= n_threads * 16)
        ? n_threads : 1;
    const int32_t total_tasks = num_heads * q_splits;
    int32_t packed_kh_by_tid[64];
    for (int i = 0; i < 64; ++i) packed_kh_by_tid[i] = -1;

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(total_tasks), 1,
                 [&](int64_t task_begin, int64_t task_end, int32_t tid) {
        std::vector<float> kv_heap;
        const size_t kv_need = static_cast<size_t>(2) * n_valid * head_dim;
        float* kv_buf = acquire_tls_scratch(kv_heap, kv_need);
        float* kh_pack = kv_buf;
        float* vh_pack = kv_buf + static_cast<size_t>(n_valid) * head_dim;

        alignas(64) float s_stack[4 * 512];
        std::vector<float> s_heap;
        const int32_t s_stride = (n_valid + 3) & ~3;
        float* s_buf = s_stack;
        if (s_stride > 512) {
            s_heap.resize(static_cast<size_t>(4) * s_stride);
            s_buf = s_heap.data();
        }
        float* s0 = s_buf;
        float* s1 = s0 + s_stride;
        float* s2 = s1 + s_stride;
        float* s3 = s2 + s_stride;

        int32_t fallback_packed = -1;
        int32_t& packed_kh = (tid >= 0 && tid < 64) ? packed_kh_by_tid[tid] : fallback_packed;
        if (!kv_heap.empty()) packed_kh = -1;

        for (int64_t task = task_begin; task < task_end; ++task) {
            const int32_t h   = static_cast<int32_t>(task) / q_splits;
            const int32_t sp  = static_cast<int32_t>(task) % q_splits;
            const int32_t kh  = h / gqa_group;
            const int32_t i_begin = (T_q * sp) / q_splits;
            const int32_t i_end   = (T_q * (sp + 1)) / q_splits;
            if (i_begin >= i_end) continue;

            // Pack contiguous K_h [n_valid, D] and V_h [n_valid, D] once per KV head per thread.
            if (kh != packed_kh) {
                const float* k_base = k + static_cast<size_t>(kh) * head_dim;
                const float* v_base = v + static_cast<size_t>(kh) * head_dim;
                if (all_valid) {
                    for (int32_t j = 0; j < n_valid; ++j) {
                        std::memcpy(kh_pack + static_cast<size_t>(j) * head_dim,
                                    k_base + static_cast<size_t>(j) * kv_stride, d_bytes);
                        std::memcpy(vh_pack + static_cast<size_t>(j) * head_dim,
                                    v_base + static_cast<size_t>(j) * kv_stride, d_bytes);
                    }
                } else {
                    for (int32_t j = 0; j < n_valid; ++j) {
                        const size_t src_j = static_cast<size_t>(valid_idx[j]) * kv_stride;
                        std::memcpy(kh_pack + static_cast<size_t>(j) * head_dim, k_base + src_j, d_bytes);
                        std::memcpy(vh_pack + static_cast<size_t>(j) * head_dim, v_base + src_j, d_bytes);
                    }
                }
                packed_kh = kh;
            }

            int32_t i = i_begin;
            for (; i + 4 <= i_end; i += 4) {
                const float* q_ptrs[4] = {
                    q + static_cast<size_t>(i)     * q_stride + static_cast<size_t>(h) * head_dim,
                    q + static_cast<size_t>(i + 1) * q_stride + static_cast<size_t>(h) * head_dim,
                    q + static_cast<size_t>(i + 2) * q_stride + static_cast<size_t>(h) * head_dim,
                    q + static_cast<size_t>(i + 3) * q_stride + static_cast<size_t>(h) * head_dim,
                };
                float* o_ptrs[4] = {
                    out + static_cast<size_t>(i)     * q_stride + static_cast<size_t>(h) * head_dim,
                    out + static_cast<size_t>(i + 1) * q_stride + static_cast<size_t>(h) * head_dim,
                    out + static_cast<size_t>(i + 2) * q_stride + static_cast<size_t>(h) * head_dim,
                    out + static_cast<size_t>(i + 3) * q_stride + static_cast<size_t>(h) * head_dim,
                };

                attn_scores_4xN_f32(q_ptrs, kh_pack, s0, s1, s2, s3, n_valid, head_dim, scale);
                const float inv_sum[4] = {
                    softmax_unnorm_row(s0, n_valid),
                    softmax_unnorm_row(s1, n_valid),
                    softmax_unnorm_row(s2, n_valid),
                    softmax_unnorm_row(s3, n_valid),
                };
                attn_pv_4xN_f32(s0, s1, s2, s3, vh_pack, o_ptrs, n_valid, head_dim, inv_sum);
            }
            for (; i < i_end; ++i) {
                const float* qi = q + static_cast<size_t>(i) * q_stride + static_cast<size_t>(h) * head_dim;
                float* out_i = out + static_cast<size_t>(i) * q_stride + static_cast<size_t>(h) * head_dim;
                attn_scores_1xN_f32(qi, kh_pack, s0, n_valid, head_dim, scale);
                const float inv_sum = softmax_unnorm_row(s0, n_valid);
                attn_pv_1xN_f32(s0, vh_pack, out_i, n_valid, head_dim, inv_sum);
            }
        }
    });
}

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
    ThreadPool*  pool
) {
    if (!q || !k_new || !v_new || !k_cache || !v_cache || !out ||
        S <= 0 || start_pos < 0 || start_pos + S > max_cache_len ||
        num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
        return;
    }

    // 1. Append k_new / v_new into head-major KV cache [num_kv_heads, max_cache_len, head_dim].
    const size_t d_bytes = static_cast<size_t>(head_dim) * sizeof(float);
    for (int32_t s = 0; s < S; ++s) {
        const int32_t pos = start_pos + s;
        for (int32_t kh = 0; kh < num_kv_heads; ++kh) {
            const size_t src_off = (static_cast<size_t>(s) * num_kv_heads + kh) * head_dim;
            const size_t dst_off = (static_cast<size_t>(kh) * max_cache_len + pos) * head_dim;
            std::memcpy(k_cache + dst_off, k_new + src_off, d_bytes);
            std::memcpy(v_cache + dst_off, v_new + src_off, d_bytes);
        }
    }

    // 2. Causal GQA attention over [0 .. start_pos + s].
    // Avoid thread-pool wake penalty for tiny S=1 steps where single-threaded NEON finishes in ~1-3 us.
    const int32_t gqa_group = std::max(1, num_heads / num_kv_heads);
    const int32_t total_len = start_pos + S;
    const int64_t work = static_cast<int64_t>(S) * num_heads * total_len * head_dim;
    const bool use_pool = (pool && pool->num_threads() > 1 && num_heads > 1 && work >= 262144);

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(num_heads), 1,
                 [&](int64_t h_begin, int64_t h_end, int32_t) {
        alignas(64) float scores_stack[512];
        std::vector<float> scores_heap;
        float* scores = scores_stack;
        if (total_len > 512) {
            scores_heap.resize(static_cast<size_t>(total_len));
            scores = scores_heap.data();
        }

        for (int64_t hi = h_begin; hi < h_end; ++hi) {
            const int32_t h  = static_cast<int32_t>(hi);
            const int32_t kh = h / gqa_group;
            const float* kc_h = k_cache + static_cast<size_t>(kh) * max_cache_len * head_dim;
            const float* vc_h = v_cache + static_cast<size_t>(kh) * max_cache_len * head_dim;

            for (int32_t s = 0; s < S; ++s) {
                const int32_t kv_len = start_pos + s + 1;
                const float* qs = q + (static_cast<size_t>(s) * num_heads + h) * head_dim;
                float* out_s = out + (static_cast<size_t>(s) * num_heads + h) * head_dim;

                attn_scores_1xN_f32(qs, kc_h, scores, kv_len, head_dim, scale);
                const float inv_sum = softmax_unnorm_row(scores, kv_len);
                attn_pv_1xN_f32(scores, vc_h, out_s, kv_len, head_dim, inv_sum);
            }
        }
    });
}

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
    ThreadPool*  pool
) {
    if (!q || !cross_k || !cross_v || !out || S <= 0 || T_enc <= 0 || num_heads <= 0 || head_dim <= 0) {
        return;
    }

    int32_t prefix_len = T_enc;
    const bool is_prefix = is_prefix_mask(enc_mask, T_enc, prefix_len);
    if (is_prefix && prefix_len == 0) {
        std::memset(out, 0, static_cast<size_t>(S) * num_heads * head_dim * sizeof(float));
        return;
    }

    const int32_t eff_len = is_prefix ? prefix_len : T_enc;
    const int64_t work = static_cast<int64_t>(S) * num_heads * eff_len * head_dim;
    const bool use_pool = (pool && pool->num_threads() > 1 && num_heads > 1 && work >= 262144);

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(num_heads), 1,
                 [&](int64_t h_begin, int64_t h_end, int32_t) {
        alignas(64) float scores_stack[512];
        std::vector<float> scores_heap;
        float* scores = scores_stack;
        if (eff_len > 512) {
            scores_heap.resize(static_cast<size_t>(eff_len));
            scores = scores_heap.data();
        }

        for (int64_t hi = h_begin; hi < h_end; ++hi) {
            const int32_t h = static_cast<int32_t>(hi);
            const float* ck_h = cross_k + static_cast<size_t>(h) * T_enc * head_dim;
            const float* cv_h = cross_v + static_cast<size_t>(h) * T_enc * head_dim;

            for (int32_t s = 0; s < S; ++s) {
                const float* qs = q + (static_cast<size_t>(s) * num_heads + h) * head_dim;
                float* out_s = out + (static_cast<size_t>(s) * num_heads + h) * head_dim;

                if (is_prefix) {
                    attn_scores_1xN_f32(qs, ck_h, scores, prefix_len, head_dim, scale);
                    const float inv_sum = softmax_unnorm_row(scores, prefix_len);
                    attn_pv_1xN_f32(scores, cv_h, out_s, prefix_len, head_dim, inv_sum);
                } else {
                    attn_scores_1xN_f32(qs, ck_h, scores, T_enc, head_dim, scale);
                    for (int32_t t = 0; t < T_enc; ++t) {
                        if (enc_mask[t] <= 0.5f) scores[t] = -std::numeric_limits<float>::infinity();
                    }
                    const float inv_sum = softmax_unnorm_row(scores, T_enc);
                    attn_pv_1xN_f32(scores, cv_h, out_s, T_enc, head_dim, inv_sum);
                }
            }
        }
    });
}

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
    ThreadPool*       pool
) {
    if (!q || !k || !v || !out || !pos_bias_u.valid() || !pos_bias_v.valid() || !pos_proj.valid() ||
        T <= 0 || num_heads <= 0 || head_dim <= 0) {
        return;
    }

    const int32_t pos_proj_len = static_cast<int32_t>(pos_proj.shape(2));
    const int32_t center       = pos_proj_len / 2; // 187 for pos_proj_len = 375
    const int32_t rel_len      = 2 * T - 1;
    const int32_t slice_start  = center - (T - 1);
    const bool    pos_in_range = (slice_start >= 0 && slice_start + rel_len <= pos_proj_len);
    const float   inv_sqrt_d   = 1.0f / std::sqrt(static_cast<float>(head_dim));

    int32_t prefix_len = T;
    const bool is_prefix = is_prefix_mask(valid_mask, T, prefix_len);
    const int32_t T_eff = is_prefix ? prefix_len : T;
    if (T_eff == 0) {
        std::memset(out, 0, static_cast<size_t>(T) * num_heads * head_dim * sizeof(float));
        return;
    }

    const size_t hd_total = static_cast<size_t>(num_heads) * head_dim;
    alignas(64) float bu_stack[4096];
    alignas(64) float bv_stack[4096];
    std::vector<float> bu_heap, bv_heap;
    float* bias_u = bu_stack;
    float* bias_v = bv_stack;
    if (hd_total > 4096u) {
        bu_heap.resize(hd_total);
        bv_heap.resize(hd_total);
        bias_u = bu_heap.data();
        bias_v = bv_heap.data();
    }
    load_tensor_to_f32(pos_bias_u, bias_u, hd_total);
    load_tensor_to_f32(pos_bias_v, bias_v, hd_total);

    const size_t qkv_stride = static_cast<size_t>(num_heads) * head_dim;
    const size_t d_bytes    = static_cast<size_t>(head_dim) * sizeof(float);
    const int32_t n_threads = (pool && pool->num_threads() > 1) ? pool->num_threads() : 1;
    const bool use_pool     = (n_threads > 1 && num_heads > 1);
    const int32_t q_splits  = (use_pool && (num_heads % n_threads) != 0 && T_eff >= n_threads * 16)
        ? n_threads : 1;
    const int32_t total_tasks = num_heads * q_splits;
    int32_t packed_h_by_tid[64];
    for (int i = 0; i < 64; ++i) packed_h_by_tid[i] = -1;

    parallel_for(use_pool ? pool : nullptr, static_cast<int64_t>(total_tasks), 1,
                 [&](int64_t task_begin, int64_t task_end, int32_t tid) {
        // Reusable per-thread buffer for pos_h [rel_len, D], K_h [T_eff, D], V_h [T_eff, D].
        std::vector<float> tls_heap;
        const size_t pos_elems = static_cast<size_t>(rel_len) * head_dim;
        const size_t kv_elems  = static_cast<size_t>(T_eff) * head_dim;
        float* work_buf = acquire_tls_scratch(tls_heap, pos_elems + 2u * kv_elems);
        float* pos_h    = work_buf;
        float* kh_pack  = pos_h + pos_elems;
        float* vh_pack  = kh_pack + kv_elems;

        // Stack buffers for 4-query tiled AC & BD scores (8 KiB total on stack for T <= 500).
        alignas(64) float ac_stack[4 * 512];
        alignas(64) float bd_stack[4 * 516];
        std::vector<float> ac_heap, bd_heap;
        const int32_t ac_stride = (T_eff + 3) & ~3;
        const int32_t bd_stride = (T_eff + 3 + 3) & ~3;
        float* ac_buf = ac_stack;
        float* bd_buf = bd_stack;
        if (ac_stride > 512 || bd_stride > 516) {
            ac_heap.resize(static_cast<size_t>(4) * ac_stride);
            bd_heap.resize(static_cast<size_t>(4) * bd_stride);
            ac_buf = ac_heap.data();
            bd_buf = bd_heap.data();
        }
        float* ac[4] = {ac_buf, ac_buf + ac_stride, ac_buf + 2 * ac_stride, ac_buf + 3 * ac_stride};
        float* bd[4] = {bd_buf, bd_buf + bd_stride, bd_buf + 2 * bd_stride, bd_buf + 3 * bd_stride};

        // Stack buffers for 4-query biased QU/QV [4, head_dim]
        alignas(64) float qu_stack[4 * 256];
        alignas(64) float qv_stack[4 * 256];
        std::vector<float> qu_heap, qv_heap;
        float* qu_buf = qu_stack;
        float* qv_buf = qv_stack;
        if (head_dim > 256) {
            qu_heap.resize(static_cast<size_t>(4) * head_dim);
            qv_heap.resize(static_cast<size_t>(4) * head_dim);
            qu_buf = qu_heap.data();
            qv_buf = qv_heap.data();
        }

        const kbin_dtype_t pos_dt = pos_proj.dtype();
        int32_t fallback_packed = -1;
        int32_t& packed_h = (tid >= 0 && tid < 64) ? packed_h_by_tid[tid] : fallback_packed;
        if (!tls_heap.empty()) packed_h = -1;

        for (int64_t task = task_begin; task < task_end; ++task) {
            const int32_t h  = static_cast<int32_t>(task) / q_splits;
            const int32_t sp = static_cast<int32_t>(task) % q_splits;
            const int32_t i_begin = (T_eff * sp) / q_splits;
            const int32_t i_end   = (T_eff * (sp + 1)) / q_splits;
            const float* uh = bias_u + static_cast<size_t>(h) * head_dim;
            const float* vh = bias_v + static_cast<size_t>(h) * head_dim;

            if (h != packed_h && i_begin < i_end) {
                // 1. Vectorized FP16/FP32 slice & 4x4 NEON transpose of pos_proj [H, D, P] -> pos_h [rel_len, D]
                if (pos_in_range && pos_dt == KBIN_DTYPE_FP16) {
                    const uint16_t* ph16 = pos_proj.fp16() + static_cast<size_t>(h) * head_dim * pos_proj_len + slice_start;
                    int32_t d = 0;
#if KIRINKI_NN_NEON
                    for (; d + 4 <= head_dim; d += 4) {
                        const uint16_t* s0 = ph16 + static_cast<size_t>(d)     * pos_proj_len;
                        const uint16_t* s1 = s0 + pos_proj_len;
                        const uint16_t* s2 = s1 + pos_proj_len;
                        const uint16_t* s3 = s2 + pos_proj_len;
                        int32_t p = 0;
                        for (; p + 4 <= rel_len; p += 4) {
                            float32x4_t r0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s0 + p)));
                            float32x4_t r1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s1 + p)));
                            float32x4_t r2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s2 + p)));
                            float32x4_t r3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s3 + p)));
                            transpose4x4_f32(r0, r1, r2, r3);
                            vst1q_f32(pos_h + static_cast<size_t>(p)     * head_dim + d, r0);
                            vst1q_f32(pos_h + static_cast<size_t>(p + 1) * head_dim + d, r1);
                            vst1q_f32(pos_h + static_cast<size_t>(p + 2) * head_dim + d, r2);
                            vst1q_f32(pos_h + static_cast<size_t>(p + 3) * head_dim + d, r3);
                        }
                        for (; p < rel_len; ++p) {
                            float* dp = pos_h + static_cast<size_t>(p) * head_dim + d;
                            dp[0] = fp16_to_f32(s0[p]);
                            dp[1] = fp16_to_f32(s1[p]);
                            dp[2] = fp16_to_f32(s2[p]);
                            dp[3] = fp16_to_f32(s3[p]);
                        }
                    }
#endif
                    for (; d < head_dim; ++d) {
                        const uint16_t* sd = ph16 + static_cast<size_t>(d) * pos_proj_len;
                        for (int32_t p = 0; p < rel_len; ++p) {
                            pos_h[static_cast<size_t>(p) * head_dim + d] = fp16_to_f32(sd[p]);
                        }
                    }
                } else if (pos_in_range && pos_dt == KBIN_DTYPE_FP32) {
                    const float* ph32 = pos_proj.fp32() + static_cast<size_t>(h) * head_dim * pos_proj_len + slice_start;
                    int32_t d = 0;
#if KIRINKI_NN_NEON
                    for (; d + 4 <= head_dim; d += 4) {
                        const float* s0 = ph32 + static_cast<size_t>(d) * pos_proj_len;
                        const float* s1 = s0 + pos_proj_len;
                        const float* s2 = s1 + pos_proj_len;
                        const float* s3 = s2 + pos_proj_len;
                        int32_t p = 0;
                        for (; p + 4 <= rel_len; p += 4) {
                            float32x4_t r0 = vld1q_f32(s0 + p);
                            float32x4_t r1 = vld1q_f32(s1 + p);
                            float32x4_t r2 = vld1q_f32(s2 + p);
                            float32x4_t r3 = vld1q_f32(s3 + p);
                            transpose4x4_f32(r0, r1, r2, r3);
                            vst1q_f32(pos_h + static_cast<size_t>(p)     * head_dim + d, r0);
                            vst1q_f32(pos_h + static_cast<size_t>(p + 1) * head_dim + d, r1);
                            vst1q_f32(pos_h + static_cast<size_t>(p + 2) * head_dim + d, r2);
                            vst1q_f32(pos_h + static_cast<size_t>(p + 3) * head_dim + d, r3);
                        }
                        for (; p < rel_len; ++p) {
                            float* dp = pos_h + static_cast<size_t>(p) * head_dim + d;
                            dp[0] = s0[p]; dp[1] = s1[p]; dp[2] = s2[p]; dp[3] = s3[p];
                        }
                    }
#endif
                    for (; d < head_dim; ++d) {
                        const float* sd = ph32 + static_cast<size_t>(d) * pos_proj_len;
                        for (int32_t p = 0; p < rel_len; ++p) {
                            pos_h[static_cast<size_t>(p) * head_dim + d] = sd[p];
                        }
                    }
                } else {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        const size_t base = (static_cast<size_t>(h) * head_dim + d) * pos_proj_len;
                        for (int32_t p = 0; p < rel_len; ++p) {
                            const int32_t src_col = std::clamp(slice_start + p, 0, pos_proj_len - 1);
                            pos_h[static_cast<size_t>(p) * head_dim + d] =
                                load_scalar_tensor_elem(pos_proj, base + static_cast<size_t>(src_col));
                        }
                    }
                }

                // 2. Pack contiguous K_h [T_eff, D] and V_h [T_eff, D] for head h
                const float* k_base = k + static_cast<size_t>(h) * head_dim;
                const float* v_base = v + static_cast<size_t>(h) * head_dim;
                for (int32_t j = 0; j < T_eff; ++j) {
                    std::memcpy(kh_pack + static_cast<size_t>(j) * head_dim,
                                k_base + static_cast<size_t>(j) * qkv_stride, d_bytes);
                    std::memcpy(vh_pack + static_cast<size_t>(j) * head_dim,
                                v_base + static_cast<size_t>(j) * qkv_stride, d_bytes);
                }
                packed_h = h;
            }

            auto fill_qu_qv = [&](int32_t i_idx, float* dst_u, float* dst_v) {
                const float* qi = q + static_cast<size_t>(i_idx) * qkv_stride + static_cast<size_t>(h) * head_dim;
                int32_t d = 0;
#if KIRINKI_NN_NEON
                for (; d + 8 <= head_dim; d += 8) {
                    const float32x4_t q0 = vld1q_f32(qi + d);
                    const float32x4_t q1 = vld1q_f32(qi + d + 4);
                    vst1q_f32(dst_u + d,     vaddq_f32(q0, vld1q_f32(uh + d)));
                    vst1q_f32(dst_u + d + 4, vaddq_f32(q1, vld1q_f32(uh + d + 4)));
                    vst1q_f32(dst_v + d,     vaddq_f32(q0, vld1q_f32(vh + d)));
                    vst1q_f32(dst_v + d + 4, vaddq_f32(q1, vld1q_f32(vh + d + 4)));
                }
                for (; d + 4 <= head_dim; d += 4) {
                    const float32x4_t q0 = vld1q_f32(qi + d);
                    vst1q_f32(dst_u + d, vaddq_f32(q0, vld1q_f32(uh + d)));
                    vst1q_f32(dst_v + d, vaddq_f32(q0, vld1q_f32(vh + d)));
                }
#endif
                for (; d < head_dim; ++d) {
                    dst_u[d] = qi[d] + uh[d];
                    dst_v[d] = qi[d] + vh[d];
                }
            };

            // 3. Process 4 queries at a time using 4x4 NEON microkernels for BOTH AC and BD!
            int32_t i = i_begin;
            for (; i + 4 <= i_end; i += 4) {
                const float* qu_ptrs[4] = {
                    qu_buf, qu_buf + head_dim, qu_buf + 2 * head_dim, qu_buf + 3 * head_dim
                };
                const float* qv_ptrs[4] = {
                    qv_buf, qv_buf + head_dim, qv_buf + 2 * head_dim, qv_buf + 3 * head_dim
                };
                float* o_ptrs[4] = {
                    out + static_cast<size_t>(i)     * qkv_stride + static_cast<size_t>(h) * head_dim,
                    out + static_cast<size_t>(i + 1) * qkv_stride + static_cast<size_t>(h) * head_dim,
                    out + static_cast<size_t>(i + 2) * qkv_stride + static_cast<size_t>(h) * head_dim,
                    out + static_cast<size_t>(i + 3) * qkv_stride + static_cast<size_t>(h) * head_dim,
                };
                for (int r = 0; r < 4; ++r) {
                    fill_qu_qv(i + r, qu_buf + static_cast<size_t>(r) * head_dim,
                               qv_buf + static_cast<size_t>(r) * head_dim);
                }

                // AC: [4, D] @ K_h[T_eff, D]^T
                attn_scores_4xN_f32(qu_ptrs, kh_pack, ac[0], ac[1], ac[2], ac[3], T_eff, head_dim, 1.0f);

                // BD: [4, D] @ pos_h[p_base .. p_base + T_eff + 2, D]^T
                // Exact shift identity: for query i+r and key j, p = (T-1) + j - (i+r) = p_base + j + (3 - r).
                const int32_t p_base = (T - 1) - (i + 3);
                attn_scores_4xN_f32(qv_ptrs, pos_h + static_cast<size_t>(p_base) * head_dim,
                                    bd[0], bd[1], bd[2], bd[3], T_eff + 3, head_dim, 1.0f);

                float inv_sum[4];
                for (int r = 0; r < 4; ++r) {
                    if (!is_prefix && valid_mask[i + r] <= 0.5f) {
                        std::memset(ac[r], 0, static_cast<size_t>(T_eff) * sizeof(float));
                        inv_sum[r] = 0.0f;
                        continue;
                    }
                    const float* bd_r = bd[r] + (3 - r);
                    int32_t j = 0;
#if KIRINKI_NN_NEON
                    const float32x4_t vs = vdupq_n_f32(inv_sqrt_d);
                    for (; j + 4 <= T_eff; j += 4) {
                        vst1q_f32(ac[r] + j, vmulq_f32(vaddq_f32(vld1q_f32(ac[r] + j), vld1q_f32(bd_r + j)), vs));
                    }
#endif
                    for (; j < T_eff; ++j) {
                        ac[r][j] = (ac[r][j] + bd_r[j]) * inv_sqrt_d;
                    }
                    if (!is_prefix) {
                        for (int32_t jj = 0; jj < T_eff; ++jj) {
                            if (valid_mask[jj] <= 0.5f) ac[r][jj] = -std::numeric_limits<float>::infinity();
                        }
                    }
                    inv_sum[r] = softmax_unnorm_row(ac[r], T_eff);
                }

                attn_pv_4xN_f32(ac[0], ac[1], ac[2], ac[3], vh_pack, o_ptrs, T_eff, head_dim, inv_sum);
            }

            // Remaining 0..3 queries in this strip
            for (; i < i_end; ++i) {
                float* out_i = out + static_cast<size_t>(i) * qkv_stride + static_cast<size_t>(h) * head_dim;
                if (!is_prefix && valid_mask[i] <= 0.5f) {
                    std::memset(out_i, 0, d_bytes);
                    continue;
                }
                fill_qu_qv(i, qu_buf, qv_buf);
                attn_scores_1xN_f32(qu_buf, kh_pack, ac[0], T_eff, head_dim, 1.0f);
                const int32_t p0 = (T - 1) - i;
                attn_scores_1xN_f32(qv_buf, pos_h + static_cast<size_t>(p0) * head_dim, bd[0], T_eff, head_dim, 1.0f);

                int32_t j = 0;
#if KIRINKI_NN_NEON
                const float32x4_t vs = vdupq_n_f32(inv_sqrt_d);
                for (; j + 4 <= T_eff; j += 4) {
                    vst1q_f32(ac[0] + j, vmulq_f32(vaddq_f32(vld1q_f32(ac[0] + j), vld1q_f32(bd[0] + j)), vs));
                }
#endif
                for (; j < T_eff; ++j) {
                    ac[0][j] = (ac[0][j] + bd[0][j]) * inv_sqrt_d;
                }
                if (!is_prefix) {
                    for (int32_t jj = 0; jj < T_eff; ++jj) {
                        if (valid_mask[jj] <= 0.5f) ac[0][jj] = -std::numeric_limits<float>::infinity();
                    }
                }
                const float inv_sum = softmax_unnorm_row(ac[0], T_eff);
                attn_pv_1xN_f32(ac[0], vh_pack, out_i, T_eff, head_dim, inv_sum);
            }

            // Zero padded suffix rows [T_eff .. T) once per head (on last strip)
            if (sp == q_splits - 1) {
                for (int32_t ti = T_eff; ti < T; ++ti) {
                    std::memset(out + static_cast<size_t>(ti) * qkv_stride + static_cast<size_t>(h) * head_dim, 0, d_bytes);
                }
            }
        }
    });
}

/* ========================================================================== */
/* 1-Layer LSTM (Canonical [i, f, g, o] Gate Order + Folded Bias)             */
/* ========================================================================== */

void lstm_step_ifgo(
    const float*      x,
    const float*      h_prev,
    const float*      c_prev,
    const TensorView& weight_ih,
    const TensorView& weight_hh,
    const TensorView& bias,
    float*            h_out,
    float*            c_out,
    float*            scratch_4h,
    ThreadPool*       pool,
    uint32_t          isa_flags
) {
    if (!x || !h_prev || !c_prev || !h_out || !c_out ||
        !weight_ih.valid() || !weight_hh.valid() || (weight_hh.rows() % 4u) != 0u) {
        return;
    }

    const uint32_t gates_dim = weight_hh.rows();
    const uint32_t H = gates_dim / 4u;

    alignas(64) float stack_buf[4096];
    std::vector<float> heap_buf;
    float* gates = scratch_4h;
    if (!gates) {
        if (gates_dim <= 4096u) {
            gates = stack_buf;
        } else {
            heap_buf.resize(gates_dim);
            gates = heap_buf.data();
        }
    }

    // gates = W_ih @ x + bias + W_hh @ h_prev
    const TensorView* b_ptr = bias.valid() ? &bias : nullptr;
    linear(x, weight_ih, b_ptr, gates, 1, pool, isa_flags, /*accumulate=*/false);
    linear(h_prev, weight_hh, nullptr, gates, 1, pool, isa_flags, /*accumulate=*/true);

    // Canonical [i, f, g, o] update (vectorized NEON sigmoid + tanh)
    const float* gi = gates;
    const float* gf = gates + H;
    const float* gg = gates + 2u * H;
    const float* go = gates + 3u * H;
    uint32_t j = 0;
#if KIRINKI_NN_NEON
    for (; j + 4 <= H; j += 4) {
        const float32x4_t ig = sigmoid_ps_neon(vld1q_f32(gi + j));
        const float32x4_t fg = sigmoid_ps_neon(vld1q_f32(gf + j));
        const float32x4_t g  = tanh_ps_neon(vld1q_f32(gg + j));
        const float32x4_t og = sigmoid_ps_neon(vld1q_f32(go + j));
        const float32x4_t c  = vfmaq_f32(vmulq_f32(fg, vld1q_f32(c_prev + j)), ig, g);
        vst1q_f32(c_out + j, c);
        vst1q_f32(h_out + j, vmulq_f32(og, tanh_ps_neon(c)));
    }
#endif
    for (; j < H; ++j) {
        const float ig = fast_sigmoid(gi[j]);
        const float fg = fast_sigmoid(gf[j]);
        const float g  = std::tanh(gg[j]);
        const float og = fast_sigmoid(go[j]);
        const float c  = fg * c_prev[j] + ig * g;
        c_out[j] = c;
        h_out[j] = og * std::tanh(c);
    }
}

} // namespace kirinki
