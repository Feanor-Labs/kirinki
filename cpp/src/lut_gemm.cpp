/*
 * lut_gemm.cpp — Zero-dequantization-in-RAM pgc16 LUT / INT8 / FP16 GEMM, GEMV & Embedding kernels
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "lut_gemm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define KIRINKI_HAS_NEON 1
#if defined(__clang__) || defined(__GNUC__)
#define KIRINKI_NOINLINE __attribute__((noinline))
#else
#define KIRINKI_NOINLINE
#endif
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)
#define KIRINKI_HAS_NEON_FP16_TARGET 1
#define KIRINKI_FP16_TARGET __attribute__((target("arch=armv8.2-a+fp16")))
#else
#define KIRINKI_HAS_NEON_FP16_TARGET 0
#endif
#if defined(__ARM_FEATURE_DOTPROD) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)
#define KIRINKI_HAS_NEON_DOTPROD_TARGET 1
#define KIRINKI_DOTPROD_TARGET __attribute__((target("arch=armv8.2-a+dotprod")))
#else
#define KIRINKI_HAS_NEON_DOTPROD_TARGET 0
#endif
#else
#define KIRINKI_HAS_NEON 0
#define KIRINKI_HAS_NEON_FP16_TARGET 0
#define KIRINKI_HAS_NEON_DOTPROD_TARGET 0
#endif

namespace kirinki {

/* ========================================================================== */
/* IEEE-754 binary16 <-> binary32 Conversion                                  */
/* ========================================================================== */

namespace {

inline float fp16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal half -> normalized float32
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_fp16_scalar(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp  = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 255u) {
        // Inf / NaN
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        const uint32_t nan_m = (mant >> 13u) | 1u;
        return static_cast<uint16_t>(sign | 0x7C00u | (nan_m & 0x03FFu));
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign); // Underflow -> +/- 0
    }
    if (unbiased < -14) {
        // Subnormal half (round-to-nearest-even)
        const uint32_t full_m = mant | 0x00800000u;
        const uint32_t shift  = static_cast<uint32_t>(-14 - unbiased + 13);
        const uint32_t half_bit = uint32_t{1u} << (shift - 1u);
        const uint32_t sticky = full_m & (half_bit - 1u);
        uint32_t rounded = full_m >> shift;
        if ((full_m & half_bit) != 0u && (sticky != 0u || (rounded & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    // Normal half (round-to-nearest-even)
    uint32_t h_exp  = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_mant = mant >> 13u;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10u) | h_mant);
}

inline uint32_t resolve_isa(uint32_t isa_flags) noexcept {
    if (isa_flags == 0u) return active_isa_flags(0u);
    if ((isa_flags & KIRINKI_ISA_FORCE_SCALAR) != 0u) return KIRINKI_ISA_SCALAR;
    return isa_flags & compiled_isa_flags() & detected_isa_flags();
}

inline float load_bias_elem(const TensorView* bias, const float* bias_f32, uint32_t idx) noexcept {
    if (bias_f32) return bias_f32[idx];
    if (!bias || !bias->valid()) return 0.0f;
    if (bias->dtype() == KBIN_DTYPE_FP16) return fp16_to_f32(bias->fp16()[idx]);
    if (bias->dtype() == KBIN_DTYPE_FP32) return bias->fp32()[idx];
    return 0.0f;
}

/* ========================================================================== */
/* Scalar Reference Helpers                                                   */
/* ========================================================================== */

inline void dequant_row_lut_f16_scalar(
    const TensorView& weight,
    uint32_t          row_idx,
    uint16_t*         out_fp16
) noexcept {
    const uint32_t C = weight.cols();
    const uint8_t* row_packed = weight.aux + static_cast<size_t>(row_idx) * weight.row_stride_bytes();
    (void)kbin_dequantize_row_lut_fp16_bits(
        static_cast<uint16_t>(weight.dtype()),
        weight.group_size(),
        weight.data,
        row_packed,
        row_idx,
        C,
        out_fp16);
}

inline void dequant_row_f32_scalar(
    const TensorView& weight,
    uint32_t          row_idx,
    float*            out_f32
) noexcept {
    const uint32_t C = weight.cols();
    const kbin_dtype_t dt = weight.dtype();
    if (dt == KBIN_DTYPE_FP32) {
        std::memcpy(out_f32, weight.fp32() + static_cast<size_t>(row_idx) * C, C * sizeof(float));
        return;
    }
    if (dt == KBIN_DTYPE_FP16) {
        const uint16_t* src = weight.fp16() + static_cast<size_t>(row_idx) * C;
        for (uint32_t c = 0; c < C; ++c) out_f32[c] = fp16_to_f32_scalar(src[c]);
        return;
    }
    if (dt == KBIN_DTYPE_INT8_SYM_PC) {
        const float scale = fp16_to_f32_scalar(weight.i8_scales()[row_idx]);
        const int8_t* q = weight.i8_weights() + static_cast<size_t>(row_idx) * C;
        for (uint32_t c = 0; c < C; ++c) out_f32[c] = scale * static_cast<float>(q[c]);
        return;
    }
    if (kbin_dtype_is_lut(static_cast<uint16_t>(dt))) {
        const uint16_t bits = weight.lut_bits();
        const uint32_t k_entries = 1u << bits;
        const uint32_t g = row_idx / weight.group_size();
        const uint8_t* lut_lo = weight.data + static_cast<size_t>(g) * (2u * k_entries);
        const uint8_t* lut_hi = lut_lo + k_entries;
        const uint32_t b_elems = kbin_dtype_block_elems(static_cast<uint16_t>(dt));
        const uint32_t b_bytes = kbin_dtype_block_bytes(static_cast<uint16_t>(dt));
        const uint32_t n_blk = C / b_elems;
        const uint32_t rem   = C % b_elems;
        const uint8_t* src = weight.aux + static_cast<size_t>(row_idx) * weight.row_stride_bytes();
        uint8_t idx_buf[128];
        uint32_t dst_off = 0u;

        for (uint32_t b = 0; b < n_blk; ++b, src += b_bytes) {
            (void)kbin_unpack_row_indices(static_cast<uint16_t>(dt), src, b_elems, idx_buf);
            for (uint32_t i = 0; i < b_elems; ++i) {
                const uint8_t idx = idx_buf[i];
                const uint16_t h = static_cast<uint16_t>(
                    static_cast<uint16_t>(lut_lo[idx]) | (static_cast<uint16_t>(lut_hi[idx]) << 8u));
                out_f32[dst_off++] = fp16_to_f32_scalar(h);
            }
        }
        if (rem > 0u) {
            (void)kbin_unpack_row_indices(static_cast<uint16_t>(dt), src, rem, idx_buf);
            for (uint32_t i = 0; i < rem; ++i) {
                const uint8_t idx = idx_buf[i];
                const uint16_t h = static_cast<uint16_t>(
                    static_cast<uint16_t>(lut_lo[idx]) | (static_cast<uint16_t>(lut_hi[idx]) << 8u));
                out_f32[dst_off++] = fp16_to_f32_scalar(h);
            }
        }
    }
}

float dot_row_scalar(
    const float*      x_row,
    const TensorView& weight,
    uint32_t          row_idx
) noexcept {
    const uint32_t K = weight.cols();
    const kbin_dtype_t dt = weight.dtype();
    float sum = 0.0f;

    if (dt == KBIN_DTYPE_FP32) {
        const float* w = weight.fp32() + static_cast<size_t>(row_idx) * K;
        for (uint32_t k = 0; k < K; ++k) sum += x_row[k] * w[k];
        return sum;
    }
    if (dt == KBIN_DTYPE_FP16) {
        const uint16_t* w = weight.fp16() + static_cast<size_t>(row_idx) * K;
        for (uint32_t k = 0; k < K; ++k) sum += x_row[k] * fp16_to_f32_scalar(w[k]);
        return sum;
    }
    if (dt == KBIN_DTYPE_INT8_SYM_PC) {
        const float scale = fp16_to_f32_scalar(weight.i8_scales()[row_idx]);
        const int8_t* q = weight.i8_weights() + static_cast<size_t>(row_idx) * K;
        for (uint32_t k = 0; k < K; ++k) sum += x_row[k] * static_cast<float>(q[k]);
        return sum * scale;
    }
    if (kbin_dtype_is_lut(static_cast<uint16_t>(dt))) {
        const uint16_t bits = weight.lut_bits();
        const uint32_t k_entries = 1u << bits;
        const uint32_t g = row_idx / weight.group_size();
        const uint8_t* lut_lo = weight.data + static_cast<size_t>(g) * (2u * k_entries);
        const uint8_t* lut_hi = lut_lo + k_entries;
        float lut_f32[64];
        for (uint32_t i = 0; i < k_entries; ++i) {
            const uint16_t h = static_cast<uint16_t>(
                static_cast<uint16_t>(lut_lo[i]) | (static_cast<uint16_t>(lut_hi[i]) << 8u));
            lut_f32[i] = fp16_to_f32_scalar(h);
        }

        const uint32_t b_elems = kbin_dtype_block_elems(static_cast<uint16_t>(dt));
        const uint32_t b_bytes = kbin_dtype_block_bytes(static_cast<uint16_t>(dt));
        const uint32_t n_blk = K / b_elems;
        const uint32_t rem   = K % b_elems;
        const uint8_t* src = weight.aux + static_cast<size_t>(row_idx) * weight.row_stride_bytes();
        uint8_t idx_buf[128];
        uint32_t k = 0u;

        for (uint32_t b = 0; b < n_blk; ++b, src += b_bytes) {
            (void)kbin_unpack_row_indices(static_cast<uint16_t>(dt), src, b_elems, idx_buf);
            for (uint32_t i = 0; i < b_elems; ++i, ++k) {
                sum += x_row[k] * lut_f32[idx_buf[i]];
            }
        }
        if (rem > 0u) {
            (void)kbin_unpack_row_indices(static_cast<uint16_t>(dt), src, rem, idx_buf);
            for (uint32_t i = 0; i < rem; ++i, ++k) {
                sum += x_row[k] * lut_f32[idx_buf[i]];
            }
        }
    }
    return sum;
}

void linear_scalar_impl(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    const float*      bias_f32,
    float*            y,
    int32_t           M,
    ThreadPool*       pool,
    bool              accumulate
) {
    const uint32_t N = weight.rows();
    const uint32_t K = weight.cols();

    parallel_for(pool, static_cast<int64_t>(N), 16, [&](int64_t r_begin, int64_t r_end, int32_t) {
        for (int64_t r = r_begin; r < r_end; ++r) {
            const uint32_t ur = static_cast<uint32_t>(r);
            const float b_val = load_bias_elem(bias, bias_f32, ur);
            for (int32_t m = 0; m < M; ++m) {
                const float acc = dot_row_scalar(x + static_cast<size_t>(m) * K, weight, ur) + b_val;
                float& dst = y[static_cast<size_t>(m) * N + ur];
                dst = accumulate ? (dst + acc) : acc;
            }
        }
    });
}

/* ========================================================================== */
/* ARM64 NEON Kernels (ARMv8.0 Baseline + ARMv8.2 FP16 + ARMv8.2 DotProd)     */
/* ========================================================================== */

#if KIRINKI_HAS_NEON

// Bounded reusable thread_local scratch for calling thread (workers use small stack tiles only).
// M-batching caps x_f16 at <= 1.56 MiB and w_pack_all at <= 512 KiB, preventing dirty RSS bloat
// even on huge subsampler PW1 calls (M=12,000, N=256, K=256).
struct GemmThreadScratch {
    std::vector<uint16_t> x_f16;
    std::vector<float>    x_scales;
    std::vector<uint16_t> w_pack_all;
    std::vector<int8_t>   x_qhi;
    std::vector<int8_t>   x_qlo;
};

static GemmThreadScratch& gemm_tls_scratch() {
    thread_local GemmThreadScratch scratch;
    return scratch;
}

constexpr int32_t kMaxBatchM       = 256;
constexpr size_t  kMaxXPackElems   = 800u * 1024u; // <= 1.56 MiB uint16_t
constexpr size_t  kMaxSmallWPack   = 256u * 1024u; // <= 512 KiB uint16_t
constexpr uint64_t kGemvMinWorkMT  = 65536u;       // Skip ThreadPool for tiny M=1 ops

// Unified 16-element pre-split LUT lookup (LUT2/3/4 share tbl_lo + tbl_hi without extra OR ops).
inline void lut16_lookup_u16(
    uint8x16_t tbl_lo, uint8x16_t tbl_hi, uint8x16_t idx, uint16x8_t& w0, uint16x8_t& w1
) noexcept {
    const uint8x16_t lo = vqtbl1q_u8(tbl_lo, idx);
    const uint8x16_t hi = vqtbl1q_u8(tbl_hi, idx);
    w0 = vreinterpretq_u16_u8(vzip1q_u8(lo, hi));
    w1 = vreinterpretq_u16_u8(vzip2q_u8(lo, hi));
}

// Single-instruction ARMv8.0 NEON BIT: dst = (dst & ~mask) | (src & mask).
// Avoids Clang expanding vbslq_u8(mask, src, dst) into two instructions (AND + ORR)
// when dst has known-zero bits under mask (cuts ~32 SIMD ops per 128-K LUT3/LUT6 block).
inline uint8x16_t neon_bit_u8(uint8x16_t dst, uint8x16_t src, uint8x16_t mask) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    asm("bit %0.16b, %1.16b, %2.16b" : "+w"(dst) : "w"(src), "w"(mask));
    return dst;
#else
    return vbslq_u8(mask, src, dst);
#endif
}

inline void lut6_lookup16_u16(
    uint8x16x4_t tbl_lo, uint8x16x4_t tbl_hi, uint8x16_t idx, uint16x8_t& w0, uint16x8_t& w1
) noexcept {
    const uint8x16_t lo = vqtbl4q_u8(tbl_lo, idx);
    const uint8x16_t hi = vqtbl4q_u8(tbl_hi, idx);
    w0 = vreinterpretq_u16_u8(vzip1q_u8(lo, hi));
    w1 = vreinterpretq_u16_u8(vzip2q_u8(lo, hi));
}

inline uint8x16x4_t load_u8x16x4(const uint8_t* p) noexcept {
    uint8x16x4_t r;
    r.val[0] = vld1q_u8(p);
    r.val[1] = vld1q_u8(p + 16);
    r.val[2] = vld1q_u8(p + 32);
    r.val[3] = vld1q_u8(p + 48);
    return r;
}

// Hoisted LUT registers for one 16-row tile (loaded ONCE per N-tile across all rows & K chunks).
struct GroupLut16 {
    uint8x16_t   tbl_lo{};
    uint8x16_t   tbl_hi{};
    uint8x16x4_t tbl6_lo{};
    uint8x16x4_t tbl6_hi{};
    bool         hoisted = false;
};

inline GroupLut16 load_group_lut16(const TensorView& weight, uint32_t tile_idx) noexcept {
    GroupLut16 gl{};
    const kbin_dtype_t dt = weight.dtype();
    if (!kbin_dtype_is_lut(static_cast<uint16_t>(dt)) || weight.group_size() != 16u) {
        return gl;
    }
    gl.hoisted = true;
    const size_t g = static_cast<size_t>(tile_idx);
    if (dt == KBIN_DTYPE_LUT2_PGC16) {
        gl.tbl_lo = vcombine_u8(vld1_u8(weight.data + g * 8u), vdup_n_u8(0));
        gl.tbl_hi = vextq_u8(gl.tbl_lo, gl.tbl_lo, 4);
    } else if (dt == KBIN_DTYPE_LUT3_PGC16) {
        gl.tbl_lo = vld1q_u8(weight.data + g * 16u);
        gl.tbl_hi = vextq_u8(gl.tbl_lo, gl.tbl_lo, 8);
    } else if (dt == KBIN_DTYPE_LUT4_PGC16) {
        gl.tbl_lo = vld1q_u8(weight.data + g * 32u);
        gl.tbl_hi = vld1q_u8(weight.data + g * 32u + 16u);
    } else if (dt == KBIN_DTYPE_LUT6_PGC16) {
        gl.tbl6_lo = load_u8x16x4(weight.data + g * 128u);
        gl.tbl6_hi = load_u8x16x4(weight.data + g * 128u + 64u);
    }
    return gl;
}

// Bit-exact NEON single-row LUT dequantization to raw IEEE-754 FP16 bits (ARMv8.0 safe).
void dequant_row_lut_f16_neon(
    const TensorView& weight,
    uint32_t          row_idx,
    uint16_t*         out_fp16
) noexcept {
    const kbin_dtype_t dt = weight.dtype();
    const uint32_t C = weight.cols();
    const uint32_t g = row_idx / weight.group_size();
    const uint8_t* src = weight.aux + static_cast<size_t>(row_idx) * weight.row_stride_bytes();
    uint16_t* dst = out_fp16;

    if (dt == KBIN_DTYPE_LUT2_PGC16) {
        // Safe 8-byte load (never reads past last group's 8 bytes).
        const uint8x16_t tbl_lo = vcombine_u8(vld1_u8(weight.data + static_cast<size_t>(g) * 8u), vdup_n_u8(0));
        const uint8x16_t tbl_hi = vextq_u8(tbl_lo, tbl_lo, 4);
        const uint8x16_t m3 = vdupq_n_u8(0x03);
        const uint32_t n_blk = C / 64u;
        for (uint32_t b = 0; b < n_blk; ++b, src += 16, dst += 64) {
            const uint8x16_t v = vld1q_u8(src);
            uint16x8_t w0, w1;
            lut16_lookup_u16(tbl_lo, tbl_hi, vandq_u8(v, m3), w0, w1);
            vst1q_u16(dst, w0); vst1q_u16(dst + 8, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, vandq_u8(vshrq_n_u8(v, 2), m3), w0, w1);
            vst1q_u16(dst + 16, w0); vst1q_u16(dst + 24, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, vandq_u8(vshrq_n_u8(v, 4), m3), w0, w1);
            vst1q_u16(dst + 32, w0); vst1q_u16(dst + 40, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, vshrq_n_u8(v, 6), w0, w1);
            vst1q_u16(dst + 48, w0); vst1q_u16(dst + 56, w1);
        }
        const uint32_t rem = C % 64u;
        if (rem > 0u) {
            uint8_t idx_buf[64];
            (void)kbin_unpack_row_indices(KBIN_DTYPE_LUT2_PGC16, src, rem, idx_buf);
            const uint8_t* lo = weight.data + static_cast<size_t>(g) * 8u;
            const uint8_t* hi = lo + 4;
            for (uint32_t i = 0; i < rem; ++i) {
                dst[i] = static_cast<uint16_t>(lo[idx_buf[i]] | (static_cast<uint16_t>(hi[idx_buf[i]]) << 8u));
            }
        }
    } else if (dt == KBIN_DTYPE_LUT3_PGC16) {
        const uint8x16_t tbl_lo = vld1q_u8(weight.data + static_cast<size_t>(g) * 16u);
        const uint8x16_t tbl_hi = vextq_u8(tbl_lo, tbl_lo, 8);
        const uint8x16_t m3 = vdupq_n_u8(0x03);
        const uint8x16_t m4 = vdupq_n_u8(0x04);
        const uint32_t n_blk = C / 128u;
        for (uint32_t b = 0; b < n_blk; ++b, src += 48, dst += 128) {
            const uint8x16_t a  = vld1q_u8(src);
            const uint8x16_t c  = vld1q_u8(src + 16);
            const uint8x16_t hi = vld1q_u8(src + 32);
            uint16x8_t w0, w1;
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(a, m3), vshlq_n_u8(hi, 2), m4), w0, w1);
            vst1q_u16(dst, w0); vst1q_u16(dst + 8, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(a, 2), m3), vshlq_n_u8(hi, 1), m4), w0, w1);
            vst1q_u16(dst + 16, w0); vst1q_u16(dst + 24, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(a, 4), m3), hi, m4), w0, w1);
            vst1q_u16(dst + 32, w0); vst1q_u16(dst + 40, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(a, 6), vshrq_n_u8(hi, 1), m4), w0, w1);
            vst1q_u16(dst + 48, w0); vst1q_u16(dst + 56, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(c, m3), vshrq_n_u8(hi, 2), m4), w0, w1);
            vst1q_u16(dst + 64, w0); vst1q_u16(dst + 72, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(c, 2), m3), vshrq_n_u8(hi, 3), m4), w0, w1);
            vst1q_u16(dst + 80, w0); vst1q_u16(dst + 88, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(c, 4), m3), vshrq_n_u8(hi, 4), m4), w0, w1);
            vst1q_u16(dst + 96, w0); vst1q_u16(dst + 104, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(c, 6), vshrq_n_u8(hi, 5), m4), w0, w1);
            vst1q_u16(dst + 112, w0); vst1q_u16(dst + 120, w1);
        }
        const uint32_t rem = C % 128u;
        if (rem > 0u) {
            uint8_t idx_buf[128];
            (void)kbin_unpack_row_indices(KBIN_DTYPE_LUT3_PGC16, src, rem, idx_buf);
            const uint8_t* lo = weight.data + static_cast<size_t>(g) * 16u;
            const uint8_t* hi = lo + 8;
            for (uint32_t i = 0; i < rem; ++i) {
                dst[i] = static_cast<uint16_t>(lo[idx_buf[i]] | (static_cast<uint16_t>(hi[idx_buf[i]]) << 8u));
            }
        }
    } else if (dt == KBIN_DTYPE_LUT4_PGC16) {
        const uint8x16_t tbl_lo = vld1q_u8(weight.data + static_cast<size_t>(g) * 32u);
        const uint8x16_t tbl_hi = vld1q_u8(weight.data + static_cast<size_t>(g) * 32u + 16u);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        const uint32_t n_blk = C / 32u;
        for (uint32_t b = 0; b < n_blk; ++b, src += 16, dst += 32) {
            const uint8x16_t v = vld1q_u8(src);
            uint16x8_t w0, w1;
            lut16_lookup_u16(tbl_lo, tbl_hi, vandq_u8(v, m0f), w0, w1);
            vst1q_u16(dst, w0); vst1q_u16(dst + 8, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, vshrq_n_u8(v, 4), w0, w1);
            vst1q_u16(dst + 16, w0); vst1q_u16(dst + 24, w1);
        }
        const uint32_t rem = C % 32u;
        if (rem > 0u) {
            uint8_t idx_buf[32];
            (void)kbin_unpack_row_indices(KBIN_DTYPE_LUT4_PGC16, src, rem, idx_buf);
            const uint8_t* lo = weight.data + static_cast<size_t>(g) * 32u;
            const uint8_t* hi = lo + 16;
            for (uint32_t i = 0; i < rem; ++i) {
                dst[i] = static_cast<uint16_t>(lo[idx_buf[i]] | (static_cast<uint16_t>(hi[idx_buf[i]]) << 8u));
            }
        }
    } else if (dt == KBIN_DTYPE_LUT6_PGC16) {
        const uint8x16x4_t tbl_lo = load_u8x16x4(weight.data + static_cast<size_t>(g) * 128u);
        const uint8x16x4_t tbl_hi = load_u8x16x4(weight.data + static_cast<size_t>(g) * 128u + 64u);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        const uint8x16_t m30 = vdupq_n_u8(0x30);
        const uint32_t n_blk = C / 64u;
        for (uint32_t b = 0; b < n_blk; ++b, src += 48, dst += 64) {
            const uint8x16_t a  = vld1q_u8(src);
            const uint8x16_t c  = vld1q_u8(src + 16);
            const uint8x16_t hi = vld1q_u8(src + 32);
            uint16x8_t w0, w1;
            lut6_lookup16_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(a, m0f), vshlq_n_u8(hi, 4), m30), w0, w1);
            vst1q_u16(dst, w0); vst1q_u16(dst + 8, w1);
            lut6_lookup16_u16(tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(a, 4), vshlq_n_u8(hi, 2), m30), w0, w1);
            vst1q_u16(dst + 16, w0); vst1q_u16(dst + 24, w1);
            lut6_lookup16_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(c, m0f), hi, m30), w0, w1);
            vst1q_u16(dst + 32, w0); vst1q_u16(dst + 40, w1);
            lut6_lookup16_u16(tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(c, 4), vshrq_n_u8(hi, 2), m30), w0, w1);
            vst1q_u16(dst + 48, w0); vst1q_u16(dst + 56, w1);
        }
        const uint32_t rem = C % 64u;
        if (rem > 0u) {
            uint8_t idx_buf[64];
            (void)kbin_unpack_row_indices(KBIN_DTYPE_LUT6_PGC16, src, rem, idx_buf);
            const uint8_t* lo = weight.data + static_cast<size_t>(g) * 128u;
            const uint8_t* hi = lo + 64;
            for (uint32_t i = 0; i < rem; ++i) {
                dst[i] = static_cast<uint16_t>(lo[idx_buf[i]] | (static_cast<uint16_t>(hi[idx_buf[i]]) << 8u));
            }
        }
    }
}

// Fast 8x8 uint16 NEON transpose: writes 8 cols of 8 rows into w_pack[(kk+0..7)*16 + n_off].
inline void transpose_8x8_u16_store(
    const uint16_t* row0, const uint16_t* row1, const uint16_t* row2, const uint16_t* row3,
    const uint16_t* row4, const uint16_t* row5, const uint16_t* row6, const uint16_t* row7,
    uint16_t* dst_col0
) noexcept {
    const uint16x8_t r0 = vld1q_u16(row0);
    const uint16x8_t r1 = vld1q_u16(row1);
    const uint16x8_t r2 = vld1q_u16(row2);
    const uint16x8_t r3 = vld1q_u16(row3);
    const uint16x8_t r4 = vld1q_u16(row4);
    const uint16x8_t r5 = vld1q_u16(row5);
    const uint16x8_t r6 = vld1q_u16(row6);
    const uint16x8_t r7 = vld1q_u16(row7);

    const uint16x8_t t0 = vtrn1q_u16(r0, r1);
    const uint16x8_t t1 = vtrn2q_u16(r0, r1);
    const uint16x8_t t2 = vtrn1q_u16(r2, r3);
    const uint16x8_t t3 = vtrn2q_u16(r2, r3);
    const uint16x8_t t4 = vtrn1q_u16(r4, r5);
    const uint16x8_t t5 = vtrn2q_u16(r4, r5);
    const uint16x8_t t6 = vtrn1q_u16(r6, r7);
    const uint16x8_t t7 = vtrn2q_u16(r6, r7);

    const uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    const uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    const uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    const uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    const uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
    const uint32x4_t u6 = vtrn2q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
    const uint32x4_t u5 = vtrn1q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
    const uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));

    vst1q_u16(dst_col0 + 0u  * 16u, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
    vst1q_u16(dst_col0 + 4u  * 16u, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
    vst1q_u16(dst_col0 + 1u  * 16u, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
    vst1q_u16(dst_col0 + 5u  * 16u, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
    vst1q_u16(dst_col0 + 2u  * 16u, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
    vst1q_u16(dst_col0 + 6u  * 16u, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
    vst1q_u16(dst_col0 + 3u  * 16u, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
    vst1q_u16(dst_col0 + 7u  * 16u, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
}

// Dequantize a 16-row x 128-col K-chunk using hoisted group LUT into row-major w_row[16][128] (u16).
// ARMv8.0 safe (zero FP16 arithmetic). Zero-pads rows [nr..15] when nr < 16.
static void dequant_k128_group_u16_neon(
    const TensorView& weight,
    const GroupLut16& glut,
    uint32_t          r0,
    uint32_t          nr,
    uint32_t          k0,
    uint16_t*         w_row // [16, 128]
) noexcept {
    const kbin_dtype_t dt = weight.dtype();
    const uint32_t stride = weight.row_stride_bytes();

    if (dt == KBIN_DTYPE_LUT2_PGC16) {
        const uint8x16_t m3 = vdupq_n_u8(0x03);
        const uint8_t* base = weight.aux + static_cast<size_t>(r0) * stride + (k0 / 64u) * 16u;
        uint8x16_t tbl_lo = glut.tbl_lo;
        uint8x16_t tbl_hi = glut.tbl_hi;
        for (uint32_t n = 0; n < nr; ++n) {
            if (!glut.hoisted) {
                const uint32_t g = (r0 + n) / weight.group_size();
                tbl_lo = vcombine_u8(vld1_u8(weight.data + static_cast<size_t>(g) * 8u), vdup_n_u8(0));
                tbl_hi = vextq_u8(tbl_lo, tbl_lo, 4);
            }
            const uint8_t* src = base + static_cast<size_t>(n) * stride;
            uint16_t* dst = w_row + static_cast<size_t>(n) * 128u;
            for (int b = 0; b < 2; ++b, src += 16, dst += 64) {
                const uint8x16_t v = vld1q_u8(src);
                uint16x8_t w0, w1;
                lut16_lookup_u16(tbl_lo, tbl_hi, vandq_u8(v, m3), w0, w1);
                vst1q_u16(dst, w0); vst1q_u16(dst + 8, w1);
                lut16_lookup_u16(tbl_lo, tbl_hi, vandq_u8(vshrq_n_u8(v, 2), m3), w0, w1);
                vst1q_u16(dst + 16, w0); vst1q_u16(dst + 24, w1);
                lut16_lookup_u16(tbl_lo, tbl_hi, vandq_u8(vshrq_n_u8(v, 4), m3), w0, w1);
                vst1q_u16(dst + 32, w0); vst1q_u16(dst + 40, w1);
                lut16_lookup_u16(tbl_lo, tbl_hi, vshrq_n_u8(v, 6), w0, w1);
                vst1q_u16(dst + 48, w0); vst1q_u16(dst + 56, w1);
            }
        }
    } else if (dt == KBIN_DTYPE_LUT3_PGC16) {
        const uint8x16_t m3 = vdupq_n_u8(0x03);
        const uint8x16_t m4 = vdupq_n_u8(0x04);
        const uint8_t* base = weight.aux + static_cast<size_t>(r0) * stride + (k0 / 128u) * 48u;
        uint8x16_t tbl_lo = glut.tbl_lo;
        uint8x16_t tbl_hi = glut.tbl_hi;
        for (uint32_t n = 0; n < nr; ++n) {
            if (!glut.hoisted) {
                const uint32_t g = (r0 + n) / weight.group_size();
                tbl_lo = vld1q_u8(weight.data + static_cast<size_t>(g) * 16u);
                tbl_hi = vextq_u8(tbl_lo, tbl_lo, 8);
            }
            const uint8_t* src = base + static_cast<size_t>(n) * stride;
            uint16_t* dst = w_row + static_cast<size_t>(n) * 128u;
            const uint8x16_t a  = vld1q_u8(src);
            const uint8x16_t c  = vld1q_u8(src + 16);
            const uint8x16_t hi = vld1q_u8(src + 32);
            uint16x8_t w0, w1;
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(a, m3), vshlq_n_u8(hi, 2), m4), w0, w1);
            vst1q_u16(dst, w0); vst1q_u16(dst + 8, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(a, 2), m3), vshlq_n_u8(hi, 1), m4), w0, w1);
            vst1q_u16(dst + 16, w0); vst1q_u16(dst + 24, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(a, 4), m3), hi, m4), w0, w1);
            vst1q_u16(dst + 32, w0); vst1q_u16(dst + 40, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(a, 6), vshrq_n_u8(hi, 1), m4), w0, w1);
            vst1q_u16(dst + 48, w0); vst1q_u16(dst + 56, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(c, m3), vshrq_n_u8(hi, 2), m4), w0, w1);
            vst1q_u16(dst + 64, w0); vst1q_u16(dst + 72, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(c, 2), m3), vshrq_n_u8(hi, 3), m4), w0, w1);
            vst1q_u16(dst + 80, w0); vst1q_u16(dst + 88, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(c, 4), m3), vshrq_n_u8(hi, 4), m4), w0, w1);
            vst1q_u16(dst + 96, w0); vst1q_u16(dst + 104, w1);
            lut16_lookup_u16(tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(c, 6), vshrq_n_u8(hi, 5), m4), w0, w1);
            vst1q_u16(dst + 112, w0); vst1q_u16(dst + 120, w1);
        }
    } else if (dt == KBIN_DTYPE_LUT4_PGC16) {
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        const uint8_t* base = weight.aux + static_cast<size_t>(r0) * stride + (k0 / 32u) * 16u;
        uint8x16_t tbl_lo = glut.tbl_lo;
        uint8x16_t tbl_hi = glut.tbl_hi;
        for (uint32_t n = 0; n < nr; ++n) {
            if (!glut.hoisted) {
                const uint32_t g = (r0 + n) / weight.group_size();
                tbl_lo = vld1q_u8(weight.data + static_cast<size_t>(g) * 32u);
                tbl_hi = vld1q_u8(weight.data + static_cast<size_t>(g) * 32u + 16u);
            }
            const uint8_t* src = base + static_cast<size_t>(n) * stride;
            uint16_t* dst = w_row + static_cast<size_t>(n) * 128u;
            for (int b = 0; b < 4; ++b, src += 16, dst += 32) {
                const uint8x16_t v = vld1q_u8(src);
                uint16x8_t w0, w1;
                lut16_lookup_u16(tbl_lo, tbl_hi, vandq_u8(v, m0f), w0, w1);
                vst1q_u16(dst, w0); vst1q_u16(dst + 8, w1);
                lut16_lookup_u16(tbl_lo, tbl_hi, vshrq_n_u8(v, 4), w0, w1);
                vst1q_u16(dst + 16, w0); vst1q_u16(dst + 24, w1);
            }
        }
    } else if (dt == KBIN_DTYPE_LUT6_PGC16) {
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        const uint8x16_t m30 = vdupq_n_u8(0x30);
        const uint8_t* base = weight.aux + static_cast<size_t>(r0) * stride + (k0 / 64u) * 48u;
        uint8x16x4_t tbl_lo = glut.tbl6_lo;
        uint8x16x4_t tbl_hi = glut.tbl6_hi;
        for (uint32_t n = 0; n < nr; ++n) {
            if (!glut.hoisted) {
                const uint32_t g = (r0 + n) / weight.group_size();
                tbl_lo = load_u8x16x4(weight.data + static_cast<size_t>(g) * 128u);
                tbl_hi = load_u8x16x4(weight.data + static_cast<size_t>(g) * 128u + 64u);
            }
            const uint8_t* src = base + static_cast<size_t>(n) * stride;
            uint16_t* dst = w_row + static_cast<size_t>(n) * 128u;
            for (int b = 0; b < 2; ++b, src += 48, dst += 64) {
                const uint8x16_t a  = vld1q_u8(src);
                const uint8x16_t c  = vld1q_u8(src + 16);
                const uint8x16_t hi = vld1q_u8(src + 32);
                uint16x8_t w0, w1;
            lut6_lookup16_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(a, m0f), vshlq_n_u8(hi, 4), m30), w0, w1);
            vst1q_u16(dst, w0); vst1q_u16(dst + 8, w1);
            lut6_lookup16_u16(tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(a, 4), vshlq_n_u8(hi, 2), m30), w0, w1);
            vst1q_u16(dst + 16, w0); vst1q_u16(dst + 24, w1);
            lut6_lookup16_u16(tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(c, m0f), hi, m30), w0, w1);
            vst1q_u16(dst + 32, w0); vst1q_u16(dst + 40, w1);
            lut6_lookup16_u16(tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(c, 4), vshrq_n_u8(hi, 2), m30), w0, w1);
            vst1q_u16(dst + 48, w0); vst1q_u16(dst + 56, w1);
            }
        }
    } else if (dt == KBIN_DTYPE_FP16) {
        const uint32_t K = weight.cols();
        const uint16_t* base = weight.fp16() + static_cast<size_t>(r0) * K + k0;
        for (uint32_t n = 0; n < nr; ++n) {
            std::memcpy(w_row + static_cast<size_t>(n) * 128u,
                        base + static_cast<size_t>(n) * K,
                        128u * sizeof(uint16_t));
        }
    }

    if (nr < 16u) {
        std::memset(w_row + static_cast<size_t>(nr) * 128u, 0,
                    static_cast<size_t>(16u - nr) * 128u * sizeof(uint16_t));
    }
}

// Dequantize + transpose [nr<=16, 128] -> packed [128, 16] uint16_t (ARMv8.0 safe).
static void dequant_k128_group_packed_u16_neon(
    const TensorView& weight,
    const GroupLut16& glut,
    uint32_t          r0,
    uint32_t          nr,
    uint32_t          k0,
    uint16_t*         w_pack // [128, 16]
) noexcept {
    alignas(64) uint16_t w_row[16u * 128u];
    dequant_k128_group_u16_neon(weight, glut, r0, nr, k0, w_row);

    for (uint32_t kk = 0; kk < 128u; kk += 8u) {
        transpose_8x8_u16_store(
            w_row + 0u * 128u + kk, w_row + 1u * 128u + kk,
            w_row + 2u * 128u + kk, w_row + 3u * 128u + kk,
            w_row + 4u * 128u + kk, w_row + 5u * 128u + kk,
            w_row + 6u * 128u + kk, w_row + 7u * 128u + kk,
            w_pack + kk * 16u);
        transpose_8x8_u16_store(
            w_row + 8u  * 128u + kk, w_row + 9u  * 128u + kk,
            w_row + 10u * 128u + kk, w_row + 11u * 128u + kk,
            w_row + 12u * 128u + kk, w_row + 13u * 128u + kk,
            w_row + 14u * 128u + kk, w_row + 15u * 128u + kk,
            w_pack + kk * 16u + 8u);
    }
}

// Dequantize + transpose [nr<=16, 128] -> packed [128, 16] float32 (ARMv8.0 baseline).
static void dequant_k128_group_packed_f32_v80(
    const TensorView& weight,
    const GroupLut16& glut,
    uint32_t          r0,
    uint32_t          nr,
    uint32_t          k0,
    float*            w_pack // [128, 16]
) noexcept {
    const kbin_dtype_t dt = weight.dtype();
    const uint32_t K = weight.cols();

    if (dt == KBIN_DTYPE_FP32) {
        const float* base = weight.fp32() + static_cast<size_t>(r0) * K + k0;
        for (uint32_t kk = 0; kk < 128u; ++kk) {
            float* dst = w_pack + static_cast<size_t>(kk) * 16u;
            for (uint32_t n = 0; n < nr; ++n) dst[n] = base[static_cast<size_t>(n) * K + kk];
            for (uint32_t n = nr; n < 16u; ++n) dst[n] = 0.0f;
        }
        return;
    }
    if (dt == KBIN_DTYPE_INT8_SYM_PC) {
        const int8_t* base = weight.i8_weights() + static_cast<size_t>(r0) * K + k0;
        for (uint32_t kk = 0; kk < 128u; ++kk) {
            float* dst = w_pack + static_cast<size_t>(kk) * 16u;
            for (uint32_t n = 0; n < nr; ++n) dst[n] = static_cast<float>(base[static_cast<size_t>(n) * K + kk]);
            for (uint32_t n = nr; n < 16u; ++n) dst[n] = 0.0f;
        }
        return;
    }

    alignas(64) uint16_t w_u16[128u * 16u];
    dequant_k128_group_packed_u16_neon(weight, glut, r0, nr, k0, w_u16);
    for (uint32_t i = 0; i < 128u * 16u; i += 8u) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(w_u16 + i));
        vst1q_f32(w_pack + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(w_pack + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
}

// Convert X[0..k_main) to max-abs normalized FP16 in [-1, 1] (ARMv8.0 safe: uses vcvt_f16_f32).
static void pack_x_row_f16_scaled(
    const float* x_row,
    uint32_t     k_main,
    uint16_t*    x_f16_out,
    float&       out_scale
) noexcept {
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= k_main; k += 8u) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x_row + k)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x_row + k + 4u)));
    }
    vmax0 = vmaxq_f32(vmax0, vmax1);
    for (; k < k_main; k += 4u) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x_row + k)));
    }
    const float max_abs = vmaxvq_f32(vmax0);
    if (max_abs == 0.0f || !std::isfinite(max_abs)) {
        out_scale = 0.0f;
        std::memset(x_f16_out, 0, k_main * sizeof(uint16_t));
        return;
    }
    out_scale = max_abs;
    const float32x4_t vinv = vdupq_n_f32(1.0f / max_abs);
    for (k = 0u; k < k_main; k += 8u) {
        const float32x4_t a0 = vmulq_f32(vld1q_f32(x_row + k),      vinv);
        const float32x4_t a1 = vmulq_f32(vld1q_f32(x_row + k + 4u), vinv);
        const float16x8_t h  = vcombine_f16(vcvt_f16_f32(a0), vcvt_f16_f32(a1));
        vst1q_u16(x_f16_out + k, vreinterpretq_u16_f16(h));
    }
}

// Tail dot product for k in [k_main .. K) in FP32 (handles any non-128-aligned K cleanly).
float dot_tail_f32(
    const float*      x_row,
    const TensorView& weight,
    uint32_t          row_idx,
    uint32_t          k_main,
    uint32_t          K
) noexcept {
    if (k_main >= K) return 0.0f;
    const kbin_dtype_t dt = weight.dtype();
    float sum = 0.0f;
    if (dt == KBIN_DTYPE_FP32) {
        const float* w = weight.fp32() + static_cast<size_t>(row_idx) * K;
        for (uint32_t k = k_main; k < K; ++k) sum += x_row[k] * w[k];
        return sum;
    }
    if (dt == KBIN_DTYPE_FP16) {
        const uint16_t* w = weight.fp16() + static_cast<size_t>(row_idx) * K;
        for (uint32_t k = k_main; k < K; ++k) sum += x_row[k] * fp16_to_f32(w[k]);
        return sum;
    }
    if (dt == KBIN_DTYPE_INT8_SYM_PC) {
        // Returns UNSCALED dot; caller multiplies by scale once.
        const int8_t* q = weight.i8_weights() + static_cast<size_t>(row_idx) * K;
        for (uint32_t k = k_main; k < K; ++k) sum += x_row[k] * static_cast<float>(q[k]);
        return sum;
    }
    if (kbin_dtype_is_lut(static_cast<uint16_t>(dt))) {
        const uint32_t b_elems = kbin_dtype_block_elems(static_cast<uint16_t>(dt));
        const uint32_t b_bytes = kbin_dtype_block_bytes(static_cast<uint16_t>(dt));
        const uint16_t bits = weight.lut_bits();
        const uint32_t k_entries = 1u << bits;
        const uint32_t g = row_idx / weight.group_size();
        const uint8_t* lut_lo = weight.data + static_cast<size_t>(g) * (2u * k_entries);
        const uint8_t* lut_hi = lut_lo + k_entries;
        const uint8_t* src = weight.aux + static_cast<size_t>(row_idx) * weight.row_stride_bytes()
                           + (k_main / b_elems) * b_bytes;
        uint32_t k = k_main;
        uint8_t idx_buf[128];
        while (k + b_elems <= K) {
            (void)kbin_unpack_row_indices(static_cast<uint16_t>(dt), src, b_elems, idx_buf);
            for (uint32_t i = 0; i < b_elems; ++i, ++k) {
                const uint8_t idx = idx_buf[i];
                const uint16_t h = static_cast<uint16_t>(lut_lo[idx] | (static_cast<uint16_t>(lut_hi[idx]) << 8u));
                sum += x_row[k] * fp16_to_f32(h);
            }
            src += b_bytes;
        }
        const uint32_t rem = K - k;
        if (rem > 0u) {
            (void)kbin_unpack_row_indices(static_cast<uint16_t>(dt), src, rem, idx_buf);
            for (uint32_t i = 0; i < rem; ++i, ++k) {
                const uint8_t idx = idx_buf[i];
                const uint16_t h = static_cast<uint16_t>(lut_lo[idx] | (static_cast<uint16_t>(lut_hi[idx]) << 8u));
                sum += x_row[k] * fp16_to_f32(h);
            }
        }
    }
    return sum;
}

/* -------------------------------------------------------------------------- */
/* ARMv8.2-A FP16 Vector Arithmetic Kernels (per-function target attribute)   */
/* -------------------------------------------------------------------------- */

#if KIRINKI_HAS_NEON_FP16_TARGET

KIRINKI_FP16_TARGET
static inline float32x4_t flush_f16_to_f32(float32x4_t acc, float16x8_t p) noexcept {
    acc = vaddq_f32(acc, vcvt_f32_f16(vget_low_f16(p)));
    acc = vaddq_f32(acc, vcvt_f32_f16(vget_high_f16(p)));
    return acc;
}

KIRINKI_FP16_TARGET
static inline float16x8_t lut16_mac1_fp16(
    float16x8_t p, uint8x16_t tbl_lo, uint8x16_t tbl_hi, uint8x16_t idx,
    float16x8_t xa, float16x8_t xb
) noexcept {
    const uint8x16_t l = vqtbl1q_u8(tbl_lo, idx);
    const uint8x16_t h = vqtbl1q_u8(tbl_hi, idx);
    p = vfmaq_f16(p, vreinterpretq_f16_u8(vzip1q_u8(l, h)), xa);
    p = vfmaq_f16(p, vreinterpretq_f16_u8(vzip2q_u8(l, h)), xb);
    return p;
}

KIRINKI_FP16_TARGET
static inline void lut16_mac4_fp16(
    uint8x16_t tbl_lo, uint8x16_t tbl_hi,
    uint8x16_t i0, uint8x16_t i1, uint8x16_t i2, uint8x16_t i3,
    float16x8_t xa, float16x8_t xb,
    float16x8_t& p0, float16x8_t& p1, float16x8_t& p2, float16x8_t& p3
) noexcept {
    p0 = lut16_mac1_fp16(p0, tbl_lo, tbl_hi, i0, xa, xb);
    p1 = lut16_mac1_fp16(p1, tbl_lo, tbl_hi, i1, xa, xb);
    p2 = lut16_mac1_fp16(p2, tbl_lo, tbl_hi, i2, xa, xb);
    p3 = lut16_mac1_fp16(p3, tbl_lo, tbl_hi, i3, xa, xb);
}

// 4-row interleaved GEMV micro-kernel for LUT2_PGC16 (shares X loads across all 4 rows).
KIRINKI_FP16_TARGET KIRINKI_NOINLINE
static void gemv_4rows_lut2_fp16(
    const uint16_t* x_f16,
    const uint8_t*  lut_grp,
    const uint8_t*  r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    uint32_t        k_main,
    float           dots_out[4]
) noexcept {
    const uint8x16_t tbl_lo = vcombine_u8(vld1_u8(lut_grp), vdup_n_u8(0));
    const uint8x16_t tbl_hi = vextq_u8(tbl_lo, tbl_lo, 4);
    const uint8x16_t m3     = vdupq_n_u8(0x03);

    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);

    const uint32_t n_blk128 = k_main / 128u;
    const uint16_t* xp = x_f16;
    for (uint32_t b = 0; b < n_blk128; ++b, xp += 128, r0 += 32, r1 += 32, r2 += 32, r3 += 32) {
        __builtin_prefetch(r0 + 160, 0, 0);
        __builtin_prefetch(r1 + 160, 0, 0);
        __builtin_prefetch(r2 + 160, 0, 0);
        __builtin_prefetch(r3 + 160, 0, 0);

        float16x8_t p0 = vdupq_n_f16(0);
        float16x8_t p1 = vdupq_n_f16(0);
        float16x8_t p2 = vdupq_n_f16(0);
        float16x8_t p3 = vdupq_n_f16(0);

        for (int s = 0; s < 2; ++s) {
            const uint8x16_t v0 = vld1q_u8(r0 + s * 16);
            const uint8x16_t v1 = vld1q_u8(r1 + s * 16);
            const uint8x16_t v2 = vld1q_u8(r2 + s * 16);
            const uint8x16_t v3 = vld1q_u8(r3 + s * 16);
            const uint16_t* xps = xp + s * 64;

            lut16_mac4_fp16(tbl_lo, tbl_hi,
                vandq_u8(v0, m3), vandq_u8(v1, m3), vandq_u8(v2, m3), vandq_u8(v3, m3),
                vreinterpretq_f16_u16(vld1q_u16(xps)), vreinterpretq_f16_u16(vld1q_u16(xps + 8)),
                p0, p1, p2, p3);
            lut16_mac4_fp16(tbl_lo, tbl_hi,
                vandq_u8(vshrq_n_u8(v0, 2), m3), vandq_u8(vshrq_n_u8(v1, 2), m3),
                vandq_u8(vshrq_n_u8(v2, 2), m3), vandq_u8(vshrq_n_u8(v3, 2), m3),
                vreinterpretq_f16_u16(vld1q_u16(xps + 16)), vreinterpretq_f16_u16(vld1q_u16(xps + 24)),
                p0, p1, p2, p3);
            lut16_mac4_fp16(tbl_lo, tbl_hi,
                vandq_u8(vshrq_n_u8(v0, 4), m3), vandq_u8(vshrq_n_u8(v1, 4), m3),
                vandq_u8(vshrq_n_u8(v2, 4), m3), vandq_u8(vshrq_n_u8(v3, 4), m3),
                vreinterpretq_f16_u16(vld1q_u16(xps + 32)), vreinterpretq_f16_u16(vld1q_u16(xps + 40)),
                p0, p1, p2, p3);
            lut16_mac4_fp16(tbl_lo, tbl_hi,
                vshrq_n_u8(v0, 6), vshrq_n_u8(v1, 6), vshrq_n_u8(v2, 6), vshrq_n_u8(v3, 6),
                vreinterpretq_f16_u16(vld1q_u16(xps + 48)), vreinterpretq_f16_u16(vld1q_u16(xps + 56)),
                p0, p1, p2, p3);
        }

        a0 = flush_f16_to_f32(a0, p0);
        a1 = flush_f16_to_f32(a1, p1);
        a2 = flush_f16_to_f32(a2, p2);
        a3 = flush_f16_to_f32(a3, p3);
    }
    dots_out[0] = vaddvq_f32(a0);
    dots_out[1] = vaddvq_f32(a1);
    dots_out[2] = vaddvq_f32(a2);
    dots_out[3] = vaddvq_f32(a3);
}

// 4-row interleaved GEMV micro-kernel for LUT3_PGC16 (Global 4L decoder & LM head [16384x1024]!).
KIRINKI_FP16_TARGET KIRINKI_NOINLINE
static void gemv_4rows_lut3_fp16(
    const uint16_t* x_f16,
    const uint8_t*  lut_grp,
    const uint8_t*  r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    uint32_t        k_main,
    float           dots_out[4]
) noexcept {
    const uint8x16_t tbl_lo = vld1q_u8(lut_grp);
    const uint8x16_t tbl_hi = vextq_u8(tbl_lo, tbl_lo, 8);
    const uint8x16_t m3     = vdupq_n_u8(0x03);
    const uint8x16_t m4     = vdupq_n_u8(0x04);

    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);

    const uint32_t n_blk = k_main / 128u;
    const uint16_t* xp = x_f16;
    for (uint32_t b = 0; b < n_blk; ++b, xp += 128, r0 += 48, r1 += 48, r2 += 48, r3 += 48) {
        __builtin_prefetch(r0 + 192, 0, 0);
        __builtin_prefetch(r1 + 192, 0, 0);
        __builtin_prefetch(r2 + 192, 0, 0);
        __builtin_prefetch(r3 + 192, 0, 0);

        uint8x16_t hh0 = vld1q_u8(r0 + 32);
        uint8x16_t hh1 = vld1q_u8(r1 + 32);
        uint8x16_t hh2 = vld1q_u8(r2 + 32);
        uint8x16_t hh3 = vld1q_u8(r3 + 32);

        // Two 64-element halves (8 FP16 FMAs/lane = exact baseline precision, zero stack spills!).
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t half = 0; half < 2u; ++half) {
            const uint32_t off = half * 16u;
            const uint8x16_t lo0 = vld1q_u8(r0 + off);
            const uint8x16_t lo1 = vld1q_u8(r1 + off);
            const uint8x16_t lo2 = vld1q_u8(r2 + off);
            const uint8x16_t lo3 = vld1q_u8(r3 + off);
            const uint16_t* xh = xp + half * 64u;

            float16x8_t p0 = vdupq_n_f16(0);
            float16x8_t p1 = vdupq_n_f16(0);
            float16x8_t p2 = vdupq_n_f16(0);
            float16x8_t p3 = vdupq_n_f16(0);

            {
                const float16x8_t xa = vreinterpretq_f16_u16(vld1q_u16(xh));
                const float16x8_t xb = vreinterpretq_f16_u16(vld1q_u16(xh + 8));
                p0 = lut16_mac1_fp16(p0, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(lo0, m3), vshlq_n_u8(hh0, 2), m4), xa, xb);
                p1 = lut16_mac1_fp16(p1, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(lo1, m3), vshlq_n_u8(hh1, 2), m4), xa, xb);
                p2 = lut16_mac1_fp16(p2, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(lo2, m3), vshlq_n_u8(hh2, 2), m4), xa, xb);
                p3 = lut16_mac1_fp16(p3, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(lo3, m3), vshlq_n_u8(hh3, 2), m4), xa, xb);
            }
            {
                const float16x8_t xa = vreinterpretq_f16_u16(vld1q_u16(xh + 16));
                const float16x8_t xb = vreinterpretq_f16_u16(vld1q_u16(xh + 24));
                p0 = lut16_mac1_fp16(p0, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(lo0, 2), m3), vshlq_n_u8(hh0, 1), m4), xa, xb);
                p1 = lut16_mac1_fp16(p1, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(lo1, 2), m3), vshlq_n_u8(hh1, 1), m4), xa, xb);
                p2 = lut16_mac1_fp16(p2, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(lo2, 2), m3), vshlq_n_u8(hh2, 1), m4), xa, xb);
                p3 = lut16_mac1_fp16(p3, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(lo3, 2), m3), vshlq_n_u8(hh3, 1), m4), xa, xb);
            }
            {
                const float16x8_t xa = vreinterpretq_f16_u16(vld1q_u16(xh + 32));
                const float16x8_t xb = vreinterpretq_f16_u16(vld1q_u16(xh + 40));
                p0 = lut16_mac1_fp16(p0, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(lo0, 4), m3), hh0, m4), xa, xb);
                p1 = lut16_mac1_fp16(p1, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(lo1, 4), m3), hh1, m4), xa, xb);
                p2 = lut16_mac1_fp16(p2, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(lo2, 4), m3), hh2, m4), xa, xb);
                p3 = lut16_mac1_fp16(p3, tbl_lo, tbl_hi, neon_bit_u8(vandq_u8(vshrq_n_u8(lo3, 4), m3), hh3, m4), xa, xb);
            }
            {
                const float16x8_t xa = vreinterpretq_f16_u16(vld1q_u16(xh + 48));
                const float16x8_t xb = vreinterpretq_f16_u16(vld1q_u16(xh + 56));
                p0 = lut16_mac1_fp16(p0, tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(lo0, 6), vshrq_n_u8(hh0, 1), m4), xa, xb);
                p1 = lut16_mac1_fp16(p1, tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(lo1, 6), vshrq_n_u8(hh1, 1), m4), xa, xb);
                p2 = lut16_mac1_fp16(p2, tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(lo2, 6), vshrq_n_u8(hh2, 1), m4), xa, xb);
                p3 = lut16_mac1_fp16(p3, tbl_lo, tbl_hi, neon_bit_u8(vshrq_n_u8(lo3, 6), vshrq_n_u8(hh3, 1), m4), xa, xb);
            }

            a0 = flush_f16_to_f32(a0, p0);
            a1 = flush_f16_to_f32(a1, p1);
            a2 = flush_f16_to_f32(a2, p2);
            a3 = flush_f16_to_f32(a3, p3);

            hh0 = vshrq_n_u8(hh0, 4);
            hh1 = vshrq_n_u8(hh1, 4);
            hh2 = vshrq_n_u8(hh2, 4);
            hh3 = vshrq_n_u8(hh3, 4);
        }
    }
    dots_out[0] = vaddvq_f32(a0);
    dots_out[1] = vaddvq_f32(a1);
    dots_out[2] = vaddvq_f32(a2);
    dots_out[3] = vaddvq_f32(a3);
}

// 4-row interleaved GEMV micro-kernel for LUT4_PGC16.
KIRINKI_FP16_TARGET KIRINKI_NOINLINE
static void gemv_4rows_lut4_fp16(
    const uint16_t* x_f16,
    const uint8_t*  lut_grp,
    const uint8_t*  r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    uint32_t        k_main,
    float           dots_out[4]
) noexcept {
    const uint8x16_t tbl_lo = vld1q_u8(lut_grp);
    const uint8x16_t tbl_hi = vld1q_u8(lut_grp + 16);
    const uint8x16_t m0f    = vdupq_n_u8(0x0F);

    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);

    const uint32_t n_blk128 = k_main / 128u;
    const uint16_t* xp = x_f16;
    for (uint32_t b = 0; b < n_blk128; ++b, xp += 128, r0 += 64, r1 += 64, r2 += 64, r3 += 64) {
        __builtin_prefetch(r0 + 256, 0, 0);
        __builtin_prefetch(r1 + 256, 0, 0);
        __builtin_prefetch(r2 + 256, 0, 0);
        __builtin_prefetch(r3 + 256, 0, 0);

        float16x8_t p0 = vdupq_n_f16(0);
        float16x8_t p1 = vdupq_n_f16(0);
        float16x8_t p2 = vdupq_n_f16(0);
        float16x8_t p3 = vdupq_n_f16(0);

        for (int s = 0; s < 4; ++s) {
            const uint8x16_t v0 = vld1q_u8(r0 + s * 16);
            const uint8x16_t v1 = vld1q_u8(r1 + s * 16);
            const uint8x16_t v2 = vld1q_u8(r2 + s * 16);
            const uint8x16_t v3 = vld1q_u8(r3 + s * 16);

            lut16_mac4_fp16(tbl_lo, tbl_hi,
                vandq_u8(v0, m0f), vandq_u8(v1, m0f), vandq_u8(v2, m0f), vandq_u8(v3, m0f),
                vreinterpretq_f16_u16(vld1q_u16(xp + s * 32)),
                vreinterpretq_f16_u16(vld1q_u16(xp + s * 32 + 8)),
                p0, p1, p2, p3);
            lut16_mac4_fp16(tbl_lo, tbl_hi,
                vshrq_n_u8(v0, 4), vshrq_n_u8(v1, 4), vshrq_n_u8(v2, 4), vshrq_n_u8(v3, 4),
                vreinterpretq_f16_u16(vld1q_u16(xp + s * 32 + 16)),
                vreinterpretq_f16_u16(vld1q_u16(xp + s * 32 + 24)),
                p0, p1, p2, p3);
        }

        a0 = flush_f16_to_f32(a0, p0);
        a1 = flush_f16_to_f32(a1, p1);
        a2 = flush_f16_to_f32(a2, p2);
        a3 = flush_f16_to_f32(a3, p3);
    }
    dots_out[0] = vaddvq_f32(a0);
    dots_out[1] = vaddvq_f32(a1);
    dots_out[2] = vaddvq_f32(a2);
    dots_out[3] = vaddvq_f32(a3);
}

KIRINKI_FP16_TARGET
static inline void lut6_mac4_fp16(
    uint8x16x4_t tbl_lo, uint8x16x4_t tbl_hi,
    uint8x16_t i0, uint8x16_t i1, uint8x16_t i2, uint8x16_t i3,
    float16x8_t xa, float16x8_t xb,
    float16x8_t& p0, float16x8_t& p1, float16x8_t& p2, float16x8_t& p3
) noexcept {
    const uint8x16_t l0 = vqtbl4q_u8(tbl_lo, i0);
    const uint8x16_t h0 = vqtbl4q_u8(tbl_hi, i0);
    p0 = vfmaq_f16(p0, vreinterpretq_f16_u8(vzip1q_u8(l0, h0)), xa);
    p0 = vfmaq_f16(p0, vreinterpretq_f16_u8(vzip2q_u8(l0, h0)), xb);

    const uint8x16_t l1 = vqtbl4q_u8(tbl_lo, i1);
    const uint8x16_t h1 = vqtbl4q_u8(tbl_hi, i1);
    p1 = vfmaq_f16(p1, vreinterpretq_f16_u8(vzip1q_u8(l1, h1)), xa);
    p1 = vfmaq_f16(p1, vreinterpretq_f16_u8(vzip2q_u8(l1, h1)), xb);

    const uint8x16_t l2 = vqtbl4q_u8(tbl_lo, i2);
    const uint8x16_t h2 = vqtbl4q_u8(tbl_hi, i2);
    p2 = vfmaq_f16(p2, vreinterpretq_f16_u8(vzip1q_u8(l2, h2)), xa);
    p2 = vfmaq_f16(p2, vreinterpretq_f16_u8(vzip2q_u8(l2, h2)), xb);

    const uint8x16_t l3 = vqtbl4q_u8(tbl_lo, i3);
    const uint8x16_t h3 = vqtbl4q_u8(tbl_hi, i3);
    p3 = vfmaq_f16(p3, vreinterpretq_f16_u8(vzip1q_u8(l3, h3)), xa);
    p3 = vfmaq_f16(p3, vreinterpretq_f16_u8(vzip2q_u8(l3, h3)), xb);
}

// 4-row interleaved GEMV micro-kernel for LUT6_PGC16.
KIRINKI_FP16_TARGET KIRINKI_NOINLINE
static void gemv_4rows_lut6_fp16(
    const uint16_t* x_f16,
    const uint8_t*  lut_grp,
    const uint8_t*  r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    uint32_t        k_main,
    float           dots_out[4]
) noexcept {
    const uint8x16x4_t tbl_lo = load_u8x16x4(lut_grp);
    const uint8x16x4_t tbl_hi = load_u8x16x4(lut_grp + 64);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m30 = vdupq_n_u8(0x30);

    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);

    const uint32_t n_blk = k_main / 64u;
    const uint16_t* xp = x_f16;
    for (uint32_t b = 0; b < n_blk; ++b, xp += 64, r0 += 48, r1 += 48, r2 += 48, r3 += 48) {
        __builtin_prefetch(r0 + 192, 0, 0);
        __builtin_prefetch(r1 + 192, 0, 0);
        __builtin_prefetch(r2 + 192, 0, 0);
        __builtin_prefetch(r3 + 192, 0, 0);

        const uint8x16_t hi0 = vld1q_u8(r0 + 32);
        const uint8x16_t hi1 = vld1q_u8(r1 + 32);
        const uint8x16_t hi2 = vld1q_u8(r2 + 32);
        const uint8x16_t hi3 = vld1q_u8(r3 + 32);

        const uint8x16_t lo0 = vld1q_u8(r0);
        const uint8x16_t lo1 = vld1q_u8(r1);
        const uint8x16_t lo2 = vld1q_u8(r2);
        const uint8x16_t lo3 = vld1q_u8(r3);

        float16x8_t p0 = vdupq_n_f16(0);
        float16x8_t p1 = vdupq_n_f16(0);
        float16x8_t p2 = vdupq_n_f16(0);
        float16x8_t p3 = vdupq_n_f16(0);

        lut6_mac4_fp16(tbl_lo, tbl_hi,
            neon_bit_u8(vandq_u8(lo0, m0f), vshlq_n_u8(hi0, 4), m30),
            neon_bit_u8(vandq_u8(lo1, m0f), vshlq_n_u8(hi1, 4), m30),
            neon_bit_u8(vandq_u8(lo2, m0f), vshlq_n_u8(hi2, 4), m30),
            neon_bit_u8(vandq_u8(lo3, m0f), vshlq_n_u8(hi3, 4), m30),
            vreinterpretq_f16_u16(vld1q_u16(xp)), vreinterpretq_f16_u16(vld1q_u16(xp + 8)),
            p0, p1, p2, p3);
        lut6_mac4_fp16(tbl_lo, tbl_hi,
            neon_bit_u8(vshrq_n_u8(lo0, 4), vshlq_n_u8(hi0, 2), m30),
            neon_bit_u8(vshrq_n_u8(lo1, 4), vshlq_n_u8(hi1, 2), m30),
            neon_bit_u8(vshrq_n_u8(lo2, 4), vshlq_n_u8(hi2, 2), m30),
            neon_bit_u8(vshrq_n_u8(lo3, 4), vshlq_n_u8(hi3, 2), m30),
            vreinterpretq_f16_u16(vld1q_u16(xp + 16)), vreinterpretq_f16_u16(vld1q_u16(xp + 24)),
            p0, p1, p2, p3);

#if defined(__clang__) || defined(__GNUC__)
        asm volatile("" : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3));
#endif
        const uint8x16_t c0 = vld1q_u8(r0 + 16);
        const uint8x16_t c1 = vld1q_u8(r1 + 16);
        const uint8x16_t c2 = vld1q_u8(r2 + 16);
        const uint8x16_t c3 = vld1q_u8(r3 + 16);

        lut6_mac4_fp16(tbl_lo, tbl_hi,
            neon_bit_u8(vandq_u8(c0, m0f), hi0, m30),
            neon_bit_u8(vandq_u8(c1, m0f), hi1, m30),
            neon_bit_u8(vandq_u8(c2, m0f), hi2, m30),
            neon_bit_u8(vandq_u8(c3, m0f), hi3, m30),
            vreinterpretq_f16_u16(vld1q_u16(xp + 32)), vreinterpretq_f16_u16(vld1q_u16(xp + 40)),
            p0, p1, p2, p3);
        lut6_mac4_fp16(tbl_lo, tbl_hi,
            neon_bit_u8(vshrq_n_u8(c0, 4), vshrq_n_u8(hi0, 2), m30),
            neon_bit_u8(vshrq_n_u8(c1, 4), vshrq_n_u8(hi1, 2), m30),
            neon_bit_u8(vshrq_n_u8(c2, 4), vshrq_n_u8(hi2, 2), m30),
            neon_bit_u8(vshrq_n_u8(c3, 4), vshrq_n_u8(hi3, 2), m30),
            vreinterpretq_f16_u16(vld1q_u16(xp + 48)), vreinterpretq_f16_u16(vld1q_u16(xp + 56)),
            p0, p1, p2, p3);

        a0 = flush_f16_to_f32(a0, p0);
        a1 = flush_f16_to_f32(a1, p1);
        a2 = flush_f16_to_f32(a2, p2);
        a3 = flush_f16_to_f32(a3, p3);
    }
    dots_out[0] = vaddvq_f32(a0);
    dots_out[1] = vaddvq_f32(a1);
    dots_out[2] = vaddvq_f32(a2);
    dots_out[3] = vaddvq_f32(a3);
}

// Direct 4-row GEMV micro-kernel for dense FP16 (M == 1).
KIRINKI_FP16_TARGET KIRINKI_NOINLINE
static void gemv_4rows_fp16_fp16(
    const uint16_t* x_f16,
    const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3,
    uint32_t        k_main,
    float           dots_out[4]
) noexcept {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);

    for (uint32_t k0 = 0; k0 < k_main; k0 += 128) {
        __builtin_prefetch(r0 + k0 + 256, 0, 0);
        __builtin_prefetch(r1 + k0 + 256, 0, 0);
        __builtin_prefetch(r2 + k0 + 256, 0, 0);
        __builtin_prefetch(r3 + k0 + 256, 0, 0);

        float16x8_t p0 = vdupq_n_f16(0);
        float16x8_t p1 = vdupq_n_f16(0);
        float16x8_t p2 = vdupq_n_f16(0);
        float16x8_t p3 = vdupq_n_f16(0);
        for (uint32_t kk = 0; kk < 128; kk += 8) {
            const float16x8_t xv = vreinterpretq_f16_u16(vld1q_u16(x_f16 + k0 + kk));
            p0 = vfmaq_f16(p0, vreinterpretq_f16_u16(vld1q_u16(r0 + k0 + kk)), xv);
            p1 = vfmaq_f16(p1, vreinterpretq_f16_u16(vld1q_u16(r1 + k0 + kk)), xv);
            p2 = vfmaq_f16(p2, vreinterpretq_f16_u16(vld1q_u16(r2 + k0 + kk)), xv);
            p3 = vfmaq_f16(p3, vreinterpretq_f16_u16(vld1q_u16(r3 + k0 + kk)), xv);
        }
        a0 = flush_f16_to_f32(a0, p0);
        a1 = flush_f16_to_f32(a1, p1);
        a2 = flush_f16_to_f32(a2, p2);
        a3 = flush_f16_to_f32(a3, p3);
    }
    dots_out[0] = vaddvq_f32(a0);
    dots_out[1] = vaddvq_f32(a1);
    dots_out[2] = vaddvq_f32(a2);
    dots_out[3] = vaddvq_f32(a3);
}

static void gemv_neon_fp16(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    const float*      bias_f32,
    float*            y,
    ThreadPool*       pool,
    bool              accumulate
) {
    const uint32_t N = weight.rows();
    const uint32_t K = weight.cols();
    const kbin_dtype_t dt = weight.dtype();
    const uint32_t k_main = (K / 128u) * 128u;
    const uint32_t stride = weight.row_stride_bytes();
    const uint32_t grp_sz = kbin_dtype_is_lut(static_cast<uint16_t>(dt)) ? weight.group_size() : 16u;
    const uint32_t n_groups = (N + grp_sz - 1u) / grp_sz;

    alignas(64) uint16_t x_stack[4096];
    uint16_t* x_f16 = x_stack;
    if (k_main > 4096u) {
        auto& scratch = gemm_tls_scratch();
        if (scratch.x_f16.size() < k_main) scratch.x_f16.resize(k_main);
        x_f16 = scratch.x_f16.data();
    }
    float x_scale = 0.0f;
    if (k_main > 0u) {
        pack_x_row_f16_scaled(x, k_main, x_f16, x_scale);
    }

    ThreadPool* active_pool = (static_cast<uint64_t>(N) * K >= kGemvMinWorkMT) ? pool : nullptr;
    const int64_t min_grp = (n_groups <= 64u) ? 1 : 2;

    parallel_for(active_pool, static_cast<int64_t>(n_groups), min_grp, [&](int64_t g_begin, int64_t g_end, int32_t) {
        for (int64_t gi = g_begin; gi < g_end; ++gi) {
            const uint32_t g = static_cast<uint32_t>(gi);
            const uint32_t r_start = g * grp_sz;
            const uint32_t r_end   = std::min(r_start + grp_sz, N);
            uint32_t r = r_start;

            while (r + 4u <= r_end) {
                float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (k_main > 0u && x_scale > 0.0f) {
                    if (dt == KBIN_DTYPE_LUT2_PGC16) {
                        gemv_4rows_lut2_fp16(
                            x_f16, weight.data + static_cast<size_t>(g) * 8u,
                            weight.aux + static_cast<size_t>(r) * stride,
                            weight.aux + static_cast<size_t>(r + 1u) * stride,
                            weight.aux + static_cast<size_t>(r + 2u) * stride,
                            weight.aux + static_cast<size_t>(r + 3u) * stride,
                            k_main, dots);
                    } else if (dt == KBIN_DTYPE_LUT3_PGC16) {
                        gemv_4rows_lut3_fp16(
                            x_f16, weight.data + static_cast<size_t>(g) * 16u,
                            weight.aux + static_cast<size_t>(r) * stride,
                            weight.aux + static_cast<size_t>(r + 1u) * stride,
                            weight.aux + static_cast<size_t>(r + 2u) * stride,
                            weight.aux + static_cast<size_t>(r + 3u) * stride,
                            k_main, dots);
                    } else if (dt == KBIN_DTYPE_LUT4_PGC16) {
                        gemv_4rows_lut4_fp16(
                            x_f16, weight.data + static_cast<size_t>(g) * 32u,
                            weight.aux + static_cast<size_t>(r) * stride,
                            weight.aux + static_cast<size_t>(r + 1u) * stride,
                            weight.aux + static_cast<size_t>(r + 2u) * stride,
                            weight.aux + static_cast<size_t>(r + 3u) * stride,
                            k_main, dots);
                    } else if (dt == KBIN_DTYPE_LUT6_PGC16) {
                        gemv_4rows_lut6_fp16(
                            x_f16, weight.data + static_cast<size_t>(g) * 128u,
                            weight.aux + static_cast<size_t>(r) * stride,
                            weight.aux + static_cast<size_t>(r + 1u) * stride,
                            weight.aux + static_cast<size_t>(r + 2u) * stride,
                            weight.aux + static_cast<size_t>(r + 3u) * stride,
                            k_main, dots);
                    } else if (dt == KBIN_DTYPE_FP16) {
                        const uint16_t* base = weight.fp16();
                        gemv_4rows_fp16_fp16(
                            x_f16,
                            base + static_cast<size_t>(r) * K,
                            base + static_cast<size_t>(r + 1u) * K,
                            base + static_cast<size_t>(r + 2u) * K,
                            base + static_cast<size_t>(r + 3u) * K,
                            k_main, dots);
                    }
                }
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t row = r + j;
                    float val = dots[j] * x_scale;
                    if (k_main < K) {
                        val += dot_tail_f32(x, weight, row, k_main, K);
                    }
                    val += load_bias_elem(bias, bias_f32, row);
                    y[row] = accumulate ? (y[row] + val) : val;
                }
                r += 4u;
            }
            for (; r < r_end; ++r) {
                float val = dot_row_scalar(x, weight, r) + load_bias_elem(bias, bias_f32, r);
                y[r] = accumulate ? (y[r] + val) : val;
            }
        }
    });
}

// Outer-product MR x 16 FP16 lane-FMA kernel over a 32-element K sub-tile [32, 16].
// Looping `sub = 0..128 (step 32)` OUTSIDE `m` eliminates register-promotion stack spills
// of acc_mn (560B stack frame -> 0 spills!), keeps the 1 KB w_sub pinned in L1D, and
// preserves strict <=32-term FP16 accumulation precision.
template <int MR, bool FIRST_WRITE>
KIRINKI_FP16_TARGET
static inline void gemm_k32_mr_x_16_fp16(
    const uint16_t* x_base,
    uint32_t        x_stride,
    const uint16_t* w_sub,  // [32, 16]
    float*          acc_row // [MR, 16]
) noexcept {
    const uint16_t* xp[MR];
    float16x8_t c_lo[MR];
    float16x8_t c_hi[MR];
    for (int i = 0; i < MR; ++i) {
        xp[i]   = x_base + static_cast<size_t>(i) * x_stride;
        c_lo[i] = vdupq_n_f16(0);
        c_hi[i] = vdupq_n_f16(0);
    }

    for (uint32_t kk = 0u; kk < 32u; kk += 8u) {
        float16x8_t vx[MR];
        for (int i = 0; i < MR; ++i) {
            vx[i] = vreinterpretq_f16_u16(vld1q_u16(xp[i] + kk));
        }

        const uint16_t* wp = w_sub + static_cast<size_t>(kk) * 16u;

        #define KIRINKI_FMA_LANE_STEP(LANE)                                             \
            do {                                                                        \
                const float16x8_t wlo = vreinterpretq_f16_u16(vld1q_u16(wp + (LANE) * 16u));      \
                const float16x8_t whi = vreinterpretq_f16_u16(vld1q_u16(wp + (LANE) * 16u + 8u)); \
                for (int i = 0; i < MR; ++i) {                                          \
                    c_lo[i] = vfmaq_laneq_f16(c_lo[i], wlo, vx[i], (LANE));             \
                    c_hi[i] = vfmaq_laneq_f16(c_hi[i], whi, vx[i], (LANE));             \
                }                                                                       \
            } while (0)

        KIRINKI_FMA_LANE_STEP(0);
        KIRINKI_FMA_LANE_STEP(1);
        KIRINKI_FMA_LANE_STEP(2);
        KIRINKI_FMA_LANE_STEP(3);
        KIRINKI_FMA_LANE_STEP(4);
        KIRINKI_FMA_LANE_STEP(5);
        KIRINKI_FMA_LANE_STEP(6);
        KIRINKI_FMA_LANE_STEP(7);

        #undef KIRINKI_FMA_LANE_STEP
    }

    for (int i = 0; i < MR; ++i) {
        float* a = acc_row + static_cast<size_t>(i) * 16u;
        const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(c_lo[i]));
        const float32x4_t f1 = vcvt_f32_f16(vget_high_f16(c_lo[i]));
        const float32x4_t f2 = vcvt_f32_f16(vget_low_f16(c_hi[i]));
        const float32x4_t f3 = vcvt_f32_f16(vget_high_f16(c_hi[i]));
        if constexpr (FIRST_WRITE) {
            vst1q_f32(a + 0,  f0);
            vst1q_f32(a + 4,  f1);
            vst1q_f32(a + 8,  f2);
            vst1q_f32(a + 12, f3);
        } else {
            vst1q_f32(a + 0,  vaddq_f32(vld1q_f32(a + 0),  f0));
            vst1q_f32(a + 4,  vaddq_f32(vld1q_f32(a + 4),  f1));
            vst1q_f32(a + 8,  vaddq_f32(vld1q_f32(a + 8),  f2));
            vst1q_f32(a + 12, vaddq_f32(vld1q_f32(a + 12), f3));
        }
    }
}

template <bool FIRST_WRITE>
KIRINKI_FP16_TARGET
static inline void gemm_k32_rows_fp16(
    const uint16_t* x_f16_all,
    uint32_t        x_stride,
    uint32_t        k_off,
    const uint16_t* w_sub,
    int32_t         M,
    float*          acc_mn
) noexcept {
    int32_t m = 0;
    for (; m + 8 <= M; m += 8) {
        gemm_k32_mr_x_16_fp16<8, FIRST_WRITE>(
            x_f16_all + static_cast<size_t>(m) * x_stride + k_off, x_stride, w_sub,
            acc_mn + static_cast<size_t>(m) * 16u);
    }
    if (m + 4 <= M) {
        gemm_k32_mr_x_16_fp16<4, FIRST_WRITE>(
            x_f16_all + static_cast<size_t>(m) * x_stride + k_off, x_stride, w_sub,
            acc_mn + static_cast<size_t>(m) * 16u);
        m += 4;
    }
    if (m + 2 <= M) {
        gemm_k32_mr_x_16_fp16<2, FIRST_WRITE>(
            x_f16_all + static_cast<size_t>(m) * x_stride + k_off, x_stride, w_sub,
            acc_mn + static_cast<size_t>(m) * 16u);
        m += 2;
    }
    if (m < M) {
        gemm_k32_mr_x_16_fp16<1, FIRST_WRITE>(
            x_f16_all + static_cast<size_t>(m) * x_stride + k_off, x_stride, w_sub,
            acc_mn + static_cast<size_t>(m) * 16u);
    }
}

KIRINKI_FP16_TARGET KIRINKI_NOINLINE
static void gemm_k128_packed_fp16(
    const uint16_t* x_f16_all, // [M, x_stride]
    uint32_t        x_stride,
    uint32_t        k0,
    const uint16_t* w_pack,    // [128, 16]
    int32_t         M,
    float*          acc_mn,    // [M, 16]
    bool            first_k
) noexcept {
    if (first_k) {
        gemm_k32_rows_fp16<true>(x_f16_all, x_stride, k0, w_pack, M, acc_mn);
        for (uint32_t sub = 32u; sub < 128u; sub += 32u) {
            gemm_k32_rows_fp16<false>(x_f16_all, x_stride, k0 + sub, w_pack + sub * 16u, M, acc_mn);
        }
    } else {
        for (uint32_t sub = 0u; sub < 128u; sub += 32u) {
            gemm_k32_rows_fp16<false>(x_f16_all, x_stride, k0 + sub, w_pack + sub * 16u, M, acc_mn);
        }
    }
}

// Vectorized epilogue for a 16-row tile: y = (accumulate ? y : 0) + acc * x_scale + bias.
static inline void gemm_epilogue_tile_f32(
    const float*      x_batch,
    const float*      x_scales,
    const TensorView& weight,
    const TensorView* bias,
    const float*      bias_f32,
    float*            y_batch,
    const float*      acc_mn,
    int32_t           batch_m,
    uint32_t          r0,
    uint32_t          nr,
    uint32_t          N,
    uint32_t          k_main,
    uint32_t          K,
    bool              accumulate
) noexcept {
    alignas(16) float row_biases[16];
    for (uint32_t n = 0; n < nr; ++n) {
        row_biases[n] = load_bias_elem(bias, bias_f32, r0 + n);
    }
    for (uint32_t n = nr; n < 16u; ++n) row_biases[n] = 0.0f;

    if (k_main == K && nr == 16u) {
        const float32x4_t b0 = vld1q_f32(row_biases + 0);
        const float32x4_t b1 = vld1q_f32(row_biases + 4);
        const float32x4_t b2 = vld1q_f32(row_biases + 8);
        const float32x4_t b3 = vld1q_f32(row_biases + 12);

        if (accumulate) {
            for (int32_t m = 0; m < batch_m; ++m) {
                const float32x4_t vs = vdupq_n_f32(x_scales[m]);
                const float* a = acc_mn + static_cast<size_t>(m) * 16u;
                float* yr = y_batch + static_cast<size_t>(m) * N + r0;
                vst1q_f32(yr + 0,  vaddq_f32(vld1q_f32(yr + 0),  vfmaq_f32(b0, vld1q_f32(a + 0),  vs)));
                vst1q_f32(yr + 4,  vaddq_f32(vld1q_f32(yr + 4),  vfmaq_f32(b1, vld1q_f32(a + 4),  vs)));
                vst1q_f32(yr + 8,  vaddq_f32(vld1q_f32(yr + 8),  vfmaq_f32(b2, vld1q_f32(a + 8),  vs)));
                vst1q_f32(yr + 12, vaddq_f32(vld1q_f32(yr + 12), vfmaq_f32(b3, vld1q_f32(a + 12), vs)));
            }
        } else {
            for (int32_t m = 0; m < batch_m; ++m) {
                const float32x4_t vs = vdupq_n_f32(x_scales[m]);
                const float* a = acc_mn + static_cast<size_t>(m) * 16u;
                float* yr = y_batch + static_cast<size_t>(m) * N + r0;
                vst1q_f32(yr + 0,  vfmaq_f32(b0, vld1q_f32(a + 0),  vs));
                vst1q_f32(yr + 4,  vfmaq_f32(b1, vld1q_f32(a + 4),  vs));
                vst1q_f32(yr + 8,  vfmaq_f32(b2, vld1q_f32(a + 8),  vs));
                vst1q_f32(yr + 12, vfmaq_f32(b3, vld1q_f32(a + 12), vs));
            }
        }
        return;
    }

    for (int32_t m = 0; m < batch_m; ++m) {
        const float* x_row = x_batch + static_cast<size_t>(m) * K;
        float* y_row = y_batch + static_cast<size_t>(m) * N + r0;
        const float* a_row = acc_mn + static_cast<size_t>(m) * 16u;
        const float sm = x_scales[m];
        for (uint32_t n = 0; n < nr; ++n) {
            float val = a_row[n] * sm;
            if (k_main < K) {
                val += dot_tail_f32(x_row, weight, r0 + n, k_main, K);
            }
            val += row_biases[n];
            y_row[n] = accumulate ? (y_row[n] + val) : val;
        }
    }
}

// Streaming L1-tiled GEMM for M > 1 using 4 KB stack weight tiles & bounded TLS X scratch.
static void gemm_neon_fp16(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    const float*      bias_f32,
    float*            y,
    int32_t           M,
    ThreadPool*       pool,
    bool              accumulate
) {
    const uint32_t N = weight.rows();
    const uint32_t K = weight.cols();
    const uint32_t k_main = (K / 128u) * 128u;
    const uint32_t n_tiles = (N + 15u) / 16u;
    auto& scratch = gemm_tls_scratch();

    // Fast path for tall-M / small-W pointwise 1x1 convolutions (e.g. Subsampler PW1 M=12,000,
    // N=256, K=256): pre-unpack W once into <= 512 KiB L2-hot tiles and parallelize across M in
    // 64-row L1-hot stack blocks — eliminating 6+ MiB X allocation & fixing N-tile load imbalance!
    if (M > kMaxBatchM && k_main > 0u && k_main == K && k_main <= 512u &&
        static_cast<size_t>(n_tiles) * 16u * k_main <= kMaxSmallWPack) {
        const uint32_t n_kblks = k_main / 128u;
        const size_t total_w_u16 = static_cast<size_t>(n_tiles) * n_kblks * 128u * 16u;
        if (scratch.w_pack_all.size() < total_w_u16) {
            scratch.w_pack_all.resize(total_w_u16);
        }
        uint16_t* w_pack_all = scratch.w_pack_all.data();

        parallel_for(pool, static_cast<int64_t>(n_tiles), 1, [&](int64_t t_begin, int64_t t_end, int32_t) {
            for (int64_t ti = t_begin; ti < t_end; ++ti) {
                const uint32_t uti = static_cast<uint32_t>(ti);
                const uint32_t r0 = uti * 16u;
                const uint32_t nr = std::min<uint32_t>(16u, N - r0);
                const GroupLut16 glut = load_group_lut16(weight, uti);
                for (uint32_t kb = 0; kb < n_kblks; ++kb) {
                    uint16_t* dst = w_pack_all + (static_cast<size_t>(uti) * n_kblks + kb) * (128u * 16u);
                    dequant_k128_group_packed_u16_neon(weight, glut, r0, nr, kb * 128u, dst);
                }
            }
        });

        constexpr int32_t kMcSmall = 64;
        const int64_t n_mblks = (static_cast<int64_t>(M) + kMcSmall - 1) / kMcSmall;
        parallel_for(pool, n_mblks, 1, [&](int64_t mb_begin, int64_t mb_end, int32_t) {
            alignas(64) uint16_t x_blk[kMcSmall * 512]; // <= 64 KB stack (L1/L2 hot)
            alignas(64) float    x_sc[kMcSmall];
            alignas(64) float    acc_mn[kMcSmall * 16]; // 4 KB stack (L1 hot)

            for (int64_t mb = mb_begin; mb < mb_end; ++mb) {
                const int32_t m0 = static_cast<int32_t>(mb) * kMcSmall;
                const int32_t mc = std::min<int32_t>(kMcSmall, M - m0);

                for (int32_t m = 0; m < mc; ++m) {
                    pack_x_row_f16_scaled(
                        x + static_cast<size_t>(m0 + m) * K,
                        k_main,
                        x_blk + static_cast<size_t>(m) * k_main,
                        x_sc[m]);
                }

                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    const uint32_t r0 = ti * 16u;
                    const uint32_t nr = std::min<uint32_t>(16u, N - r0);

                    for (uint32_t kb = 0; kb < n_kblks; ++kb) {
                        const uint16_t* wp = w_pack_all + (static_cast<size_t>(ti) * n_kblks + kb) * (128u * 16u);
                        gemm_k128_packed_fp16(x_blk, k_main, kb * 128u, wp, mc, acc_mn, kb == 0u);
                    }

                    gemm_epilogue_tile_f32(
                        x + static_cast<size_t>(m0) * K, x_sc,
                        weight, bias, bias_f32,
                        y + static_cast<size_t>(m0) * N, acc_mn,
                        mc, r0, nr, N, k_main, K, accumulate);
                }
            }
        });
        return;
    }

    // Pad power-of-2 K strides by 1 cache line (64 B = 32 u16) to prevent L1D set aliasing
    // across 8 concurrent X rows on K = 1024, 2048, 4096.
    const uint32_t x_stride = (k_main > 0u && (k_main % 1024u) == 0u) ? (k_main + 32u) : k_main;
    const int32_t max_m_for_cap = (x_stride > 0u)
        ? std::max<int32_t>(16, static_cast<int32_t>(kMaxXPackElems / x_stride))
        : kMaxBatchM;
    const int32_t batch_cap = std::min<int32_t>(kMaxBatchM, max_m_for_cap);

    for (int32_t m_batch = 0; m_batch < M; m_batch += batch_cap) {
        const int32_t batch_m = std::min<int32_t>(batch_cap, M - m_batch);
        const float* x_batch = x + static_cast<size_t>(m_batch) * K;
        float*       y_batch = y + static_cast<size_t>(m_batch) * N;

        if (scratch.x_scales.size() < static_cast<size_t>(batch_m)) {
            scratch.x_scales.resize(static_cast<size_t>(batch_m));
        }
        float* x_scales = scratch.x_scales.data();
        uint16_t* x_f16_all = nullptr;

        if (k_main > 0u) {
            const size_t need_x = static_cast<size_t>(batch_m) * x_stride;
            if (scratch.x_f16.size() < need_x) {
                scratch.x_f16.resize(need_x);
            }
            x_f16_all = scratch.x_f16.data();

            if (pool && pool->num_threads() > 1 && batch_m >= 64 &&
                static_cast<size_t>(batch_m) * k_main >= 393216u) {
                parallel_for(pool, static_cast<int64_t>(batch_m), 8, [&](int64_t mb, int64_t me, int32_t) {
                    for (int64_t mi = mb; mi < me; ++mi) {
                        pack_x_row_f16_scaled(
                            x_batch + static_cast<size_t>(mi) * K,
                            k_main,
                            x_f16_all + static_cast<size_t>(mi) * x_stride,
                            x_scales[static_cast<size_t>(mi)]);
                    }
                });
            } else {
                for (int32_t m = 0; m < batch_m; ++m) {
                    pack_x_row_f16_scaled(
                        x_batch + static_cast<size_t>(m) * K,
                        k_main,
                        x_f16_all + static_cast<size_t>(m) * x_stride,
                        x_scales[static_cast<size_t>(m)]);
                }
            }
        } else {
            std::memset(x_scales, 0, static_cast<size_t>(batch_m) * sizeof(float));
        }

        parallel_for(pool, static_cast<int64_t>(n_tiles), 1, [&](int64_t t_begin, int64_t t_end, int32_t) {
            alignas(64) uint16_t w_pack[128u * 16u];           // 4 KB stack tile
            alignas(64) float    acc_mn[kMaxBatchM * 16u];     // 16 KB stack tile (zero heap!)

            for (int64_t ti = t_begin; ti < t_end; ++ti) {
                const uint32_t uti = static_cast<uint32_t>(ti);
                const uint32_t r0 = uti * 16u;
                const uint32_t nr = std::min<uint32_t>(16u, N - r0);
                const GroupLut16 glut = load_group_lut16(weight, uti);

                if (k_main == 0u) {
                    std::memset(acc_mn, 0, static_cast<size_t>(batch_m) * 16u * sizeof(float));
                } else {
                    for (uint32_t k0 = 0; k0 < k_main; k0 += 128u) {
                        dequant_k128_group_packed_u16_neon(weight, glut, r0, nr, k0, w_pack);
                        gemm_k128_packed_fp16(x_f16_all, x_stride, k0, w_pack, batch_m, acc_mn, k0 == 0u);
                    }
                }

                gemm_epilogue_tile_f32(
                    x_batch, x_scales,
                    weight, bias, bias_f32,
                    y_batch, acc_mn,
                    batch_m, r0, nr, N, k_main, K, accumulate);
            }
        });
    }
}

#endif // KIRINKI_HAS_NEON_FP16_TARGET

/* -------------------------------------------------------------------------- */
/* ARMv8.2-A DotProd (SDOT) 15-bit Split-INT8 Kernels for INT8_SYM_PC         */
/* -------------------------------------------------------------------------- */

#if KIRINKI_HAS_NEON_DOTPROD_TARGET

// Quantize X[0..k_main) into exact 15-bit signed integer Q = 256 * q_hi + q_lo
// with q_hi in [-127, 127], q_lo in [-128, 127]. RMS error < 1e-5 (256x better than 8-bit!).
// ARMv8.0 safe (zero DotProd instructions).
static void pack_x_row_split_i8(
    const float* x_row,
    uint32_t     k_main,
    int8_t*      q_hi_out,
    int8_t*      q_lo_out,
    double&      out_inv_scale
) noexcept {
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= k_main; k += 8u) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x_row + k)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x_row + k + 4u)));
    }
    vmax0 = vmaxq_f32(vmax0, vmax1);
    for (; k < k_main; k += 4u) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x_row + k)));
    }
    const float max_abs = vmaxvq_f32(vmax0);
    if (max_abs == 0.0f || !std::isfinite(max_abs)) {
        out_inv_scale = 0.0;
        std::memset(q_hi_out, 0, k_main);
        std::memset(q_lo_out, 0, k_main);
        return;
    }

    // 127 * 256 = 32512: guarantees q_hi in [-127, 127] and q_lo in [-128, 127].
    constexpr float kQuantRange = 32512.0f;
    out_inv_scale = static_cast<double>(max_abs) / static_cast<double>(kQuantRange);
    const float32x4_t vscale = vdupq_n_f32(kQuantRange / max_abs);
    const int32x4_t   v128   = vdupq_n_s32(128);
    const int32x4_t   vminq  = vdupq_n_s32(-32512);
    const int32x4_t   vmaxq  = vdupq_n_s32(32512);

    for (k = 0u; k < k_main; k += 16u) {
        const int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x_row + k),      vscale)), vminq), vmaxq);
        const int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x_row + k + 4u), vscale)), vminq), vmaxq);
        const int32x4_t q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x_row + k + 8u), vscale)), vminq), vmaxq);
        const int32x4_t q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x_row + k + 12u), vscale)), vminq), vmaxq);

        // Low byte of Q in two's complement is exact q_lo in [-128, 127].
        const int16x8_t lo16_0 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
        const int16x8_t lo16_1 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
        const int8x16_t qlo    = vcombine_s8(vmovn_s16(lo16_0), vmovn_s16(lo16_1));

        // q_hi = (Q + 128) >> 8 so 256 * q_hi + q_lo == Q identically for all Q in [-32512, 32512].
        const int32x4_t h0 = vshrq_n_s32(vaddq_s32(q0, v128), 8);
        const int32x4_t h1 = vshrq_n_s32(vaddq_s32(q1, v128), 8);
        const int32x4_t h2 = vshrq_n_s32(vaddq_s32(q2, v128), 8);
        const int32x4_t h3 = vshrq_n_s32(vaddq_s32(q3, v128), 8);
        const int16x8_t hi16_0 = vcombine_s16(vmovn_s32(h0), vmovn_s32(h1));
        const int16x8_t hi16_1 = vcombine_s16(vmovn_s32(h2), vmovn_s32(h3));
        const int8x16_t qhi    = vcombine_s8(vmovn_s16(hi16_0), vmovn_s16(hi16_1));

        vst1q_s8(q_hi_out + k, qhi);
        vst1q_s8(q_lo_out + k, qlo);
    }
}

// 4-row ARMv8.2 SDOT GEMV micro-kernel for INT8_SYM_PC (110M LSTM/Joint).
KIRINKI_DOTPROD_TARGET KIRINKI_NOINLINE
static void gemv_4rows_int8_dotprod(
    const int8_t* x_qhi,
    const int8_t* x_qlo,
    const int8_t* r0, const int8_t* r1, const int8_t* r2, const int8_t* r3,
    uint32_t      k_main,
    double        inv_scale,
    float         dots_out[4]
) noexcept {
    int32x4_t ah0 = vdupq_n_s32(0), al0 = vdupq_n_s32(0);
    int32x4_t ah1 = vdupq_n_s32(0), al1 = vdupq_n_s32(0);
    int32x4_t ah2 = vdupq_n_s32(0), al2 = vdupq_n_s32(0);
    int32x4_t ah3 = vdupq_n_s32(0), al3 = vdupq_n_s32(0);

    uint32_t k = 0u;
    for (; k + 32u <= k_main; k += 32u) {
        __builtin_prefetch(r0 + k + 256, 0, 0);
        __builtin_prefetch(r1 + k + 256, 0, 0);
        __builtin_prefetch(r2 + k + 256, 0, 0);
        __builtin_prefetch(r3 + k + 256, 0, 0);

        const int8x16_t xh_a = vld1q_s8(x_qhi + k);
        const int8x16_t xl_a = vld1q_s8(x_qlo + k);
        const int8x16_t xh_b = vld1q_s8(x_qhi + k + 16u);
        const int8x16_t xl_b = vld1q_s8(x_qlo + k + 16u);

        const int8x16_t w0_a = vld1q_s8(r0 + k);
        const int8x16_t w1_a = vld1q_s8(r1 + k);
        const int8x16_t w2_a = vld1q_s8(r2 + k);
        const int8x16_t w3_a = vld1q_s8(r3 + k);

        ah0 = vdotq_s32(ah0, xh_a, w0_a); al0 = vdotq_s32(al0, xl_a, w0_a);
        ah1 = vdotq_s32(ah1, xh_a, w1_a); al1 = vdotq_s32(al1, xl_a, w1_a);
        ah2 = vdotq_s32(ah2, xh_a, w2_a); al2 = vdotq_s32(al2, xl_a, w2_a);
        ah3 = vdotq_s32(ah3, xh_a, w3_a); al3 = vdotq_s32(al3, xl_a, w3_a);

        const int8x16_t w0_b = vld1q_s8(r0 + k + 16u);
        const int8x16_t w1_b = vld1q_s8(r1 + k + 16u);
        const int8x16_t w2_b = vld1q_s8(r2 + k + 16u);
        const int8x16_t w3_b = vld1q_s8(r3 + k + 16u);

        ah0 = vdotq_s32(ah0, xh_b, w0_b); al0 = vdotq_s32(al0, xl_b, w0_b);
        ah1 = vdotq_s32(ah1, xh_b, w1_b); al1 = vdotq_s32(al1, xl_b, w1_b);
        ah2 = vdotq_s32(ah2, xh_b, w2_b); al2 = vdotq_s32(al2, xl_b, w2_b);
        ah3 = vdotq_s32(ah3, xh_b, w3_b); al3 = vdotq_s32(al3, xl_b, w3_b);
    }
    for (; k < k_main; k += 16u) {
        const int8x16_t xh = vld1q_s8(x_qhi + k);
        const int8x16_t xl = vld1q_s8(x_qlo + k);
        const int8x16_t w0 = vld1q_s8(r0 + k);
        const int8x16_t w1 = vld1q_s8(r1 + k);
        const int8x16_t w2 = vld1q_s8(r2 + k);
        const int8x16_t w3 = vld1q_s8(r3 + k);
        ah0 = vdotq_s32(ah0, xh, w0); al0 = vdotq_s32(al0, xl, w0);
        ah1 = vdotq_s32(ah1, xh, w1); al1 = vdotq_s32(al1, xl, w1);
        ah2 = vdotq_s32(ah2, xh, w2); al2 = vdotq_s32(al2, xl, w2);
        ah3 = vdotq_s32(ah3, xh, w3); al3 = vdotq_s32(al3, xl, w3);
    }

    dots_out[0] = static_cast<float>((static_cast<double>(vaddvq_s32(ah0)) * 256.0 + static_cast<double>(vaddvq_s32(al0))) * inv_scale);
    dots_out[1] = static_cast<float>((static_cast<double>(vaddvq_s32(ah1)) * 256.0 + static_cast<double>(vaddvq_s32(al1))) * inv_scale);
    dots_out[2] = static_cast<float>((static_cast<double>(vaddvq_s32(ah2)) * 256.0 + static_cast<double>(vaddvq_s32(al2))) * inv_scale);
    dots_out[3] = static_cast<float>((static_cast<double>(vaddvq_s32(ah3)) * 256.0 + static_cast<double>(vaddvq_s32(al3))) * inv_scale);
}

static void gemv_int8_neon_dotprod(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    const float*      bias_f32,
    float*            y,
    ThreadPool*       pool,
    bool              accumulate
) {
    const uint32_t N = weight.rows();
    const uint32_t K = weight.cols();
    const uint32_t k_main = (K / 16u) * 16u;
    const int8_t* w_base = weight.i8_weights();
    const uint16_t* scales = weight.i8_scales();

    alignas(64) int8_t qhi_stack[4096];
    alignas(64) int8_t qlo_stack[4096];
    int8_t* x_qhi = qhi_stack;
    int8_t* x_qlo = qlo_stack;
    if (k_main > 4096u) {
        auto& scratch = gemm_tls_scratch();
        if (scratch.x_qhi.size() < k_main) {
            scratch.x_qhi.resize(k_main);
            scratch.x_qlo.resize(k_main);
        }
        x_qhi = scratch.x_qhi.data();
        x_qlo = scratch.x_qlo.data();
    }
    double inv_scale = 0.0;
    if (k_main > 0u) {
        pack_x_row_split_i8(x, k_main, x_qhi, x_qlo, inv_scale);
    }

    ThreadPool* active_pool = (static_cast<uint64_t>(N) * K >= kGemvMinWorkMT) ? pool : nullptr;
    const uint32_t n_groups = (N + 15u) / 16u;
    const int64_t min_grp = (n_groups <= 64u) ? 1 : 2;

    parallel_for(active_pool, static_cast<int64_t>(n_groups), min_grp, [&](int64_t g_begin, int64_t g_end, int32_t) {
        for (int64_t gi = g_begin; gi < g_end; ++gi) {
            const uint32_t r_start = static_cast<uint32_t>(gi) * 16u;
            const uint32_t r_end   = std::min(r_start + 16u, N);
            uint32_t r = r_start;

            while (r + 4u <= r_end) {
                float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (k_main > 0u && inv_scale > 0.0) {
                    const int8_t* r0 = w_base + static_cast<size_t>(r) * K;
                    gemv_4rows_int8_dotprod(
                        x_qhi, x_qlo, r0, r0 + K, r0 + 2u * K, r0 + 3u * K,
                        k_main, inv_scale, dots);
                }
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t row = r + j;
                    float val = dots[j];
                    if (k_main < K) val += dot_tail_f32(x, weight, row, k_main, K);
                    val = val * fp16_to_f32(scales[row]) + load_bias_elem(bias, bias_f32, row);
                    y[row] = accumulate ? (y[row] + val) : val;
                }
                r += 4u;
            }
            for (; r < r_end; ++r) {
                const float val = dot_row_scalar(x, weight, r) + load_bias_elem(bias, bias_f32, r);
                y[r] = accumulate ? (y[r] + val) : val;
            }
        }
    });
}

// 4x2 register-blocked ARMv8.2 SDOT GEMM micro-kernel for INT8_SYM_PC (e.g. 110M joint.enc).
KIRINKI_DOTPROD_TARGET KIRINKI_NOINLINE
static void gemm_int8_tile_dotprod(
    const int8_t* x_qhi,      // [M, k_main]
    const int8_t* x_qlo,      // [M, k_main]
    const double* inv_scales, // [M]
    const int8_t* w_base,     // [N, K]
    uint32_t      K,
    uint32_t      k_main,
    uint32_t      r0,
    uint32_t      nr,
    int32_t       M,
    float*        acc_mn      // [M, 16]
) noexcept {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const int8_t* xh0 = x_qhi + static_cast<size_t>(m) * k_main;
        const int8_t* xh1 = xh0 + k_main;
        const int8_t* xh2 = xh1 + k_main;
        const int8_t* xh3 = xh2 + k_main;
        const int8_t* xl0 = x_qlo + static_cast<size_t>(m) * k_main;
        const int8_t* xl1 = xl0 + k_main;
        const int8_t* xl2 = xl1 + k_main;
        const int8_t* xl3 = xl2 + k_main;

        const double s0 = inv_scales[m];
        const double s1 = inv_scales[m + 1];
        const double s2 = inv_scales[m + 2];
        const double s3 = inv_scales[m + 3];

        uint32_t n = 0u;
        for (; n + 2u <= nr; n += 2u) {
            const int8_t* w0 = w_base + static_cast<size_t>(r0 + n) * K;
            const int8_t* w1 = w0 + K;

            int32x4_t h00 = vdupq_n_s32(0), l00 = vdupq_n_s32(0);
            int32x4_t h01 = vdupq_n_s32(0), l01 = vdupq_n_s32(0);
            int32x4_t h10 = vdupq_n_s32(0), l10 = vdupq_n_s32(0);
            int32x4_t h11 = vdupq_n_s32(0), l11 = vdupq_n_s32(0);
            int32x4_t h20 = vdupq_n_s32(0), l20 = vdupq_n_s32(0);
            int32x4_t h21 = vdupq_n_s32(0), l21 = vdupq_n_s32(0);
            int32x4_t h30 = vdupq_n_s32(0), l30 = vdupq_n_s32(0);
            int32x4_t h31 = vdupq_n_s32(0), l31 = vdupq_n_s32(0);

            for (uint32_t k = 0u; k < k_main; k += 16u) {
                const int8x16_t vw0 = vld1q_s8(w0 + k);
                const int8x16_t vw1 = vld1q_s8(w1 + k);

                const int8x16_t vh0 = vld1q_s8(xh0 + k);
                const int8x16_t vl0 = vld1q_s8(xl0 + k);
                h00 = vdotq_s32(h00, vh0, vw0); l00 = vdotq_s32(l00, vl0, vw0);
                h01 = vdotq_s32(h01, vh0, vw1); l01 = vdotq_s32(l01, vl0, vw1);

                const int8x16_t vh1 = vld1q_s8(xh1 + k);
                const int8x16_t vl1 = vld1q_s8(xl1 + k);
                h10 = vdotq_s32(h10, vh1, vw0); l10 = vdotq_s32(l10, vl1, vw0);
                h11 = vdotq_s32(h11, vh1, vw1); l11 = vdotq_s32(l11, vl1, vw1);

                const int8x16_t vh2 = vld1q_s8(xh2 + k);
                const int8x16_t vl2 = vld1q_s8(xl2 + k);
                h20 = vdotq_s32(h20, vh2, vw0); l20 = vdotq_s32(l20, vl2, vw0);
                h21 = vdotq_s32(h21, vh2, vw1); l21 = vdotq_s32(l21, vl2, vw1);

                const int8x16_t vh3 = vld1q_s8(xh3 + k);
                const int8x16_t vl3 = vld1q_s8(xl3 + k);
                h30 = vdotq_s32(h30, vh3, vw0); l30 = vdotq_s32(l30, vl3, vw0);
                h31 = vdotq_s32(h31, vh3, vw1); l31 = vdotq_s32(l31, vl3, vw1);
            }

            auto combine = [](int32x4_t hi, int32x4_t lo, double sc) -> float {
                return static_cast<float>((static_cast<double>(vaddvq_s32(hi)) * 256.0 +
                                           static_cast<double>(vaddvq_s32(lo))) * sc);
            };
            acc_mn[static_cast<size_t>(m)     * 16u + n]     = combine(h00, l00, s0);
            acc_mn[static_cast<size_t>(m)     * 16u + n + 1] = combine(h01, l01, s0);
            acc_mn[static_cast<size_t>(m + 1) * 16u + n]     = combine(h10, l10, s1);
            acc_mn[static_cast<size_t>(m + 1) * 16u + n + 1] = combine(h11, l11, s1);
            acc_mn[static_cast<size_t>(m + 2) * 16u + n]     = combine(h20, l20, s2);
            acc_mn[static_cast<size_t>(m + 2) * 16u + n + 1] = combine(h21, l21, s2);
            acc_mn[static_cast<size_t>(m + 3) * 16u + n]     = combine(h30, l30, s3);
            acc_mn[static_cast<size_t>(m + 3) * 16u + n + 1] = combine(h31, l31, s3);
        }
        for (; n < nr; ++n) {
            const int8_t* wn = w_base + static_cast<size_t>(r0 + n) * K;
            int32x4_t h0 = vdupq_n_s32(0), l0 = vdupq_n_s32(0);
            int32x4_t h1 = vdupq_n_s32(0), l1 = vdupq_n_s32(0);
            int32x4_t h2 = vdupq_n_s32(0), l2 = vdupq_n_s32(0);
            int32x4_t h3 = vdupq_n_s32(0), l3 = vdupq_n_s32(0);
            for (uint32_t k = 0u; k < k_main; k += 16u) {
                const int8x16_t vw = vld1q_s8(wn + k);
                h0 = vdotq_s32(h0, vld1q_s8(xh0 + k), vw); l0 = vdotq_s32(l0, vld1q_s8(xl0 + k), vw);
                h1 = vdotq_s32(h1, vld1q_s8(xh1 + k), vw); l1 = vdotq_s32(l1, vld1q_s8(xl1 + k), vw);
                h2 = vdotq_s32(h2, vld1q_s8(xh2 + k), vw); l2 = vdotq_s32(l2, vld1q_s8(xl2 + k), vw);
                h3 = vdotq_s32(h3, vld1q_s8(xh3 + k), vw); l3 = vdotq_s32(l3, vld1q_s8(xl3 + k), vw);
            }
            acc_mn[static_cast<size_t>(m)     * 16u + n] = static_cast<float>((static_cast<double>(vaddvq_s32(h0)) * 256.0 + static_cast<double>(vaddvq_s32(l0))) * s0);
            acc_mn[static_cast<size_t>(m + 1) * 16u + n] = static_cast<float>((static_cast<double>(vaddvq_s32(h1)) * 256.0 + static_cast<double>(vaddvq_s32(l1))) * s1);
            acc_mn[static_cast<size_t>(m + 2) * 16u + n] = static_cast<float>((static_cast<double>(vaddvq_s32(h2)) * 256.0 + static_cast<double>(vaddvq_s32(l2))) * s2);
            acc_mn[static_cast<size_t>(m + 3) * 16u + n] = static_cast<float>((static_cast<double>(vaddvq_s32(h3)) * 256.0 + static_cast<double>(vaddvq_s32(l3))) * s3);
        }
    }
    for (; m < M; ++m) {
        const int8_t* xhm = x_qhi + static_cast<size_t>(m) * k_main;
        const int8_t* xlm = x_qlo + static_cast<size_t>(m) * k_main;
        const double sm = inv_scales[m];
        for (uint32_t n = 0u; n < nr; ++n) {
            const int8_t* wn = w_base + static_cast<size_t>(r0 + n) * K;
            int32x4_t ah = vdupq_n_s32(0), al = vdupq_n_s32(0);
            for (uint32_t k = 0u; k < k_main; k += 16u) {
                const int8x16_t vw = vld1q_s8(wn + k);
                ah = vdotq_s32(ah, vld1q_s8(xhm + k), vw);
                al = vdotq_s32(al, vld1q_s8(xlm + k), vw);
            }
            acc_mn[static_cast<size_t>(m) * 16u + n] = static_cast<float>(
                (static_cast<double>(vaddvq_s32(ah)) * 256.0 + static_cast<double>(vaddvq_s32(al))) * sm);
        }
    }
}

static void gemm_int8_neon_dotprod(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    const float*      bias_f32,
    float*            y,
    int32_t           M,
    ThreadPool*       pool,
    bool              accumulate
) {
    const uint32_t N = weight.rows();
    const uint32_t K = weight.cols();
    const uint32_t k_main = (K / 16u) * 16u;
    const uint32_t n_tiles = (N + 15u) / 16u;
    const int8_t* w_base = weight.i8_weights();
    const uint16_t* scales = weight.i8_scales();
    auto& scratch = gemm_tls_scratch();

    for (int32_t m_batch = 0; m_batch < M; m_batch += kMaxBatchM) {
        const int32_t batch_m = std::min<int32_t>(kMaxBatchM, M - m_batch);
        const float* x_batch = x + static_cast<size_t>(m_batch) * K;
        float*       y_batch = y + static_cast<size_t>(m_batch) * N;

        double inv_scales[kMaxBatchM];
        int8_t* x_qhi = nullptr;
        int8_t* x_qlo = nullptr;
        if (k_main > 0u) {
            const size_t need = static_cast<size_t>(batch_m) * k_main;
            if (scratch.x_qhi.size() < need) {
                scratch.x_qhi.resize(need);
                scratch.x_qlo.resize(need);
            }
            x_qhi = scratch.x_qhi.data();
            x_qlo = scratch.x_qlo.data();
            for (int32_t m = 0; m < batch_m; ++m) {
                pack_x_row_split_i8(
                    x_batch + static_cast<size_t>(m) * K, k_main,
                    x_qhi + static_cast<size_t>(m) * k_main,
                    x_qlo + static_cast<size_t>(m) * k_main,
                    inv_scales[m]);
            }
        } else {
            std::memset(inv_scales, 0, static_cast<size_t>(batch_m) * sizeof(double));
        }

        parallel_for(pool, static_cast<int64_t>(n_tiles), 1, [&](int64_t t_begin, int64_t t_end, int32_t) {
            alignas(64) float acc_mn[kMaxBatchM * 16u];

            for (int64_t ti = t_begin; ti < t_end; ++ti) {
                const uint32_t r0 = static_cast<uint32_t>(ti) * 16u;
                const uint32_t nr = std::min<uint32_t>(16u, N - r0);
                if (k_main > 0u) {
                    gemm_int8_tile_dotprod(x_qhi, x_qlo, inv_scales, w_base, K, k_main, r0, nr, batch_m, acc_mn);
                } else {
                    std::memset(acc_mn, 0, static_cast<size_t>(batch_m) * 16u * sizeof(float));
                }

                float row_scales[16];
                float row_biases[16];
                for (uint32_t n = 0; n < nr; ++n) {
                    row_scales[n] = fp16_to_f32(scales[r0 + n]);
                    row_biases[n] = load_bias_elem(bias, bias_f32, r0 + n);
                }
                for (int32_t m = 0; m < batch_m; ++m) {
                    const float* x_row = x_batch + static_cast<size_t>(m) * K;
                    float* y_row = y_batch + static_cast<size_t>(m) * N + r0;
                    const float* a_row = acc_mn + static_cast<size_t>(m) * 16u;
                    for (uint32_t n = 0; n < nr; ++n) {
                        float val = a_row[n];
                        if (k_main < K) val += dot_tail_f32(x_row, weight, r0 + n, k_main, K);
                        val = val * row_scales[n] + row_biases[n];
                        y_row[n] = accumulate ? (y_row[n] + val) : val;
                    }
                }
            }
        });
    }
}

#endif // KIRINKI_HAS_NEON_DOTPROD_TARGET

/* -------------------------------------------------------------------------- */
/* ARMv8.0-A Baseline NEON FP32 Kernels (ZERO ARMv8.2 instructions, no SIGILL)*/
/* -------------------------------------------------------------------------- */

// Outer-product MR x 16 FP32 lane-FMA micro-kernel (ARMv8.0 standard NEON).
template <int MR>
static inline void gemm_k128_mr_x_16_f32_v80(
    const float* x_base,
    uint32_t     K,
    const float* w_pack, // [128, 16]
    float*       acc_row // [MR, 16]
) noexcept {
    const float* xp[MR];
    float32x4_t c0[MR], c1[MR], c2[MR], c3[MR];
    for (int i = 0; i < MR; ++i) {
        xp[i] = x_base + static_cast<size_t>(i) * K;
        float* a = acc_row + static_cast<size_t>(i) * 16u;
        c0[i] = vld1q_f32(a + 0);
        c1[i] = vld1q_f32(a + 4);
        c2[i] = vld1q_f32(a + 8);
        c3[i] = vld1q_f32(a + 12);
    }

    for (uint32_t kk = 0u; kk < 128u; kk += 4u) {
        float32x4_t vx[MR];
        for (int i = 0; i < MR; ++i) vx[i] = vld1q_f32(xp[i] + kk);
        const float* wp = w_pack + static_cast<size_t>(kk) * 16u;

        #define KIRINKI_F32_LANE_STEP(LANE)                                          \
            do {                                                                     \
                const float32x4_t w0 = vld1q_f32(wp + (LANE) * 16u + 0u);            \
                const float32x4_t w1 = vld1q_f32(wp + (LANE) * 16u + 4u);            \
                const float32x4_t w2 = vld1q_f32(wp + (LANE) * 16u + 8u);            \
                const float32x4_t w3 = vld1q_f32(wp + (LANE) * 16u + 12u);           \
                for (int i = 0; i < MR; ++i) {                                       \
                    c0[i] = vfmaq_laneq_f32(c0[i], w0, vx[i], (LANE));               \
                    c1[i] = vfmaq_laneq_f32(c1[i], w1, vx[i], (LANE));               \
                    c2[i] = vfmaq_laneq_f32(c2[i], w2, vx[i], (LANE));               \
                    c3[i] = vfmaq_laneq_f32(c3[i], w3, vx[i], (LANE));               \
                }                                                                    \
            } while (0)

        KIRINKI_F32_LANE_STEP(0);
        KIRINKI_F32_LANE_STEP(1);
        KIRINKI_F32_LANE_STEP(2);
        KIRINKI_F32_LANE_STEP(3);

        #undef KIRINKI_F32_LANE_STEP
    }

    for (int i = 0; i < MR; ++i) {
        float* a = acc_row + static_cast<size_t>(i) * 16u;
        vst1q_f32(a + 0,  c0[i]);
        vst1q_f32(a + 4,  c1[i]);
        vst1q_f32(a + 8,  c2[i]);
        vst1q_f32(a + 12, c3[i]);
    }
}

static void gemm_k128_packed_f32_v80(
    const float* x_all,  // [M, K]
    uint32_t     K,
    uint32_t     k0,
    const float* w_pack, // [128, 16]
    int32_t      M,
    float*       acc_mn  // [M, 16]
) noexcept {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        gemm_k128_mr_x_16_f32_v80<4>(
            x_all + static_cast<size_t>(m) * K + k0, K, w_pack,
            acc_mn + static_cast<size_t>(m) * 16u);
    }
    if (m + 2 <= M) {
        gemm_k128_mr_x_16_f32_v80<2>(
            x_all + static_cast<size_t>(m) * K + k0, K, w_pack,
            acc_mn + static_cast<size_t>(m) * 16u);
        m += 2;
    }
    if (m < M) {
        gemm_k128_mr_x_16_f32_v80<1>(
            x_all + static_cast<size_t>(m) * K + k0, K, w_pack,
            acc_mn + static_cast<size_t>(m) * 16u);
    }
}

// Direct 4-row ARMv8.0 NEON FP32 GEMV for INT8_SYM_PC (exact FP32 precision, zero tile copy).
static void gemv_int8_neon_f32(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    const float*      bias_f32,
    float*            y,
    ThreadPool*       pool,
    bool              accumulate
) {
    const uint32_t N = weight.rows();
    const uint32_t K = weight.cols();
    const uint32_t k_main = (K / 16u) * 16u;
    const int8_t* w_base = weight.i8_weights();
    const uint16_t* scales = weight.i8_scales();

    ThreadPool* active_pool = (static_cast<uint64_t>(N) * K >= kGemvMinWorkMT) ? pool : nullptr;
    const uint32_t n_groups = (N + 15u) / 16u;
    const int64_t min_grp = (n_groups <= 64u) ? 1 : 2;

    parallel_for(active_pool, static_cast<int64_t>(n_groups), min_grp, [&](int64_t g_begin, int64_t g_end, int32_t) {
        for (int64_t gi = g_begin; gi < g_end; ++gi) {
            const uint32_t r_start = static_cast<uint32_t>(gi) * 16u;
            const uint32_t r_end   = std::min(r_start + 16u, N);
            uint32_t r = r_start;
            while (r + 4u <= r_end) {
                const int8_t* r0 = w_base + static_cast<size_t>(r) * K;
                const int8_t* r1 = r0 + K;
                const int8_t* r2 = r1 + K;
                const int8_t* r3 = r2 + K;
                float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                for (uint32_t k = 0; k < k_main; k += 16u) {
                    const float32x4_t x0 = vld1q_f32(x + k);
                    const float32x4_t x1 = vld1q_f32(x + k + 4);
                    const float32x4_t x2 = vld1q_f32(x + k + 8);
                    const float32x4_t x3 = vld1q_f32(x + k + 12);

                    auto mac16_f32 = [&](const int8_t* rp, float32x4_t& acc) {
                        const int8x16_t q = vld1q_s8(rp + k);
                        const int16x8_t lo16 = vmovl_s8(vget_low_s8(q));
                        const int16x8_t hi16 = vmovl_s8(vget_high_s8(q));
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  x0);
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), x1);
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  x2);
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), x3);
                    };
                    mac16_f32(r0, a0);
                    mac16_f32(r1, a1);
                    mac16_f32(r2, a2);
                    mac16_f32(r3, a3);
                }
                const float dots[4] = {vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3)};
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t row = r + j;
                    float val = dots[j];
                    if (k_main < K) val += dot_tail_f32(x, weight, row, k_main, K);
                    val = val * fp16_to_f32(scales[row]) + load_bias_elem(bias, bias_f32, row);
                    y[row] = accumulate ? (y[row] + val) : val;
                }
                r += 4u;
            }
            for (; r < r_end; ++r) {
                const float val = dot_row_scalar(x, weight, r) + load_bias_elem(bias, bias_f32, r);
                y[r] = accumulate ? (y[r] + val) : val;
            }
        }
    });
}

static void linear_neon_v80_f32(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    const float*      bias_f32,
    float*            y,
    int32_t           M,
    ThreadPool*       pool,
    bool              accumulate
) {
    const uint32_t N = weight.rows();
    const uint32_t K = weight.cols();
    const kbin_dtype_t dt = weight.dtype();
    const uint32_t k_main = (K / 128u) * 128u;
    const uint32_t n_tiles = (N + 15u) / 16u;

    for (int32_t m_batch = 0; m_batch < M; m_batch += kMaxBatchM) {
        const int32_t batch_m = std::min<int32_t>(kMaxBatchM, M - m_batch);
        const float* x_batch = x + static_cast<size_t>(m_batch) * K;
        float*       y_batch = y + static_cast<size_t>(m_batch) * N;

        parallel_for(pool, static_cast<int64_t>(n_tiles), 1, [&](int64_t t_begin, int64_t t_end, int32_t) {
            alignas(64) float w_pack[128u * 16u];        // 8 KB stack tile
            alignas(64) float acc_mn[kMaxBatchM * 16u];  // 16 KB stack tile (zero heap!)

            for (int64_t ti = t_begin; ti < t_end; ++ti) {
                const uint32_t uti = static_cast<uint32_t>(ti);
                const uint32_t r0 = uti * 16u;
                const uint32_t nr = std::min<uint32_t>(16u, N - r0);
                const GroupLut16 glut = load_group_lut16(weight, uti);
                std::memset(acc_mn, 0, static_cast<size_t>(batch_m) * 16u * sizeof(float));

                for (uint32_t k0 = 0; k0 < k_main; k0 += 128u) {
                    dequant_k128_group_packed_f32_v80(weight, glut, r0, nr, k0, w_pack);
                    gemm_k128_packed_f32_v80(x_batch, K, k0, w_pack, batch_m, acc_mn);
                }

                float row_scales[16];
                float row_biases[16];
                for (uint32_t n = 0; n < nr; ++n) {
                    row_scales[n] = (dt == KBIN_DTYPE_INT8_SYM_PC)
                        ? fp16_to_f32(weight.i8_scales()[r0 + n])
                        : 1.0f;
                    row_biases[n] = load_bias_elem(bias, bias_f32, r0 + n);
                }

                for (int32_t m = 0; m < batch_m; ++m) {
                    const float* x_row = x_batch + static_cast<size_t>(m) * K;
                    float* y_row = y_batch + static_cast<size_t>(m) * N + r0;
                    const float* a_row = acc_mn + static_cast<size_t>(m) * 16u;
                    for (uint32_t n = 0; n < nr; ++n) {
                        float val = a_row[n];
                        if (k_main < K) {
                            val += dot_tail_f32(x_row, weight, r0 + n, k_main, K);
                        }
                        val = val * row_scales[n] + row_biases[n];
                        y_row[n] = accumulate ? (y_row[n] + val) : val;
                    }
                }
            }
        });
    }
}

#endif // KIRINKI_HAS_NEON

void linear_dispatch(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    const float*      bias_f32,
    float*            y,
    int32_t           M,
    ThreadPool*       pool,
    uint32_t          isa_flags,
    bool              accumulate
) {
    if (!x || !y || !weight.valid() || M <= 0 || weight.rows() == 0u || weight.cols() == 0u) {
        return;
    }

    const uint32_t active = resolve_isa(isa_flags);
    const kbin_dtype_t dt = weight.dtype();

#if KIRINKI_HAS_NEON
    if ((active & KIRINKI_ISA_ARM_NEON) != 0u) {
#if KIRINKI_HAS_NEON_FP16_TARGET
        if ((active & KIRINKI_ISA_ARM_FP16) != 0u &&
            dt != KBIN_DTYPE_FP32 && dt != KBIN_DTYPE_INT8_SYM_PC) {
            if (M == 1) {
                gemv_neon_fp16(x, weight, bias, bias_f32, y, pool, accumulate);
            } else {
                gemm_neon_fp16(x, weight, bias, bias_f32, y, M, pool, accumulate);
            }
            return;
        }
#endif
        if (dt == KBIN_DTYPE_INT8_SYM_PC) {
#if KIRINKI_HAS_NEON_DOTPROD_TARGET
            if ((active & KIRINKI_ISA_ARM_DOTPROD) != 0u) {
                if (M == 1) {
                    gemv_int8_neon_dotprod(x, weight, bias, bias_f32, y, pool, accumulate);
                } else {
                    gemm_int8_neon_dotprod(x, weight, bias, bias_f32, y, M, pool, accumulate);
                }
                return;
            }
#endif
            if (M == 1) {
                gemv_int8_neon_f32(x, weight, bias, bias_f32, y, pool, accumulate);
                return;
            }
        }
        linear_neon_v80_f32(x, weight, bias, bias_f32, y, M, pool, accumulate);
        return;
    }
#else
    (void)active;
    (void)dt;
#endif

    linear_scalar_impl(x, weight, bias, bias_f32, y, M, pool, accumulate);
}

} // namespace

/* ========================================================================== */
/* Public API Implementations                                                 */
/* ========================================================================== */

float fp16_to_f32(uint16_t bits) noexcept {
#if KIRINKI_HAS_NEON
    const uint16x4_t v = vdup_n_u16(bits);
    const float32x4_t f = vcvt_f32_f16(vreinterpret_f16_u16(v));
    return vgetq_lane_f32(f, 0);
#else
    return fp16_to_f32_scalar(bits);
#endif
}

uint16_t f32_to_fp16(float value) noexcept {
#if KIRINKI_HAS_NEON
    const float32x4_t f = vdupq_n_f32(value);
    const uint16x4_t h = vreinterpret_u16_f16(vcvt_f16_f32(f));
    return vget_lane_u16(h, 0);
#else
    return f32_to_fp16_scalar(value);
#endif
}

void fp16_to_f32_vec(const uint16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0;
#if KIRINKI_HAS_NEON
    for (; i + 8 <= n; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; i + 4 <= n; i += 4) {
        const float16x4_t h = vreinterpret_f16_u16(vld1_u16(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(h));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = fp16_to_f32_scalar(src[i]);
    }
}

void f32_to_fp16_vec(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
#if KIRINKI_HAS_NEON
    for (; i + 8 <= n; i += 8) {
        const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_fp16_scalar(src[i]);
    }
}

void linear(
    const float*      x,
    const TensorView& weight,
    const TensorView* bias,
    float*            y,
    int32_t           M,
    ThreadPool*       pool,
    uint32_t          isa_flags,
    bool              accumulate
) {
    linear_dispatch(x, weight, bias, nullptr, y, M, pool, isa_flags, accumulate);
}

void linear_f32_bias(
    const float*      x,
    const TensorView& weight,
    const float*      bias_f32,
    float*            y,
    int32_t           M,
    ThreadPool*       pool,
    uint32_t          isa_flags,
    bool              accumulate
) {
    linear_dispatch(x, weight, nullptr, bias_f32, y, M, pool, isa_flags, accumulate);
}

void embedding_lookup_f16(
    const TensorView& table,
    int32_t           token_id,
    uint16_t*         out_fp16,
    uint32_t          isa_flags
) {
    if (!table.valid() || !out_fp16 || table.rows() == 0u || table.cols() == 0u) return;
    const uint32_t V = table.rows();
    const uint32_t D = table.cols();
    const uint32_t row = (token_id <= 0) ? 0u
                       : (static_cast<uint32_t>(token_id) >= V ? (V - 1u) : static_cast<uint32_t>(token_id));

    const kbin_dtype_t dt = table.dtype();
    if (dt == KBIN_DTYPE_FP16) {
        std::memcpy(out_fp16, table.fp16() + static_cast<size_t>(row) * D, D * sizeof(uint16_t));
        return;
    }
    if (dt == KBIN_DTYPE_FP32) {
        f32_to_fp16_vec(table.fp32() + static_cast<size_t>(row) * D, out_fp16, D);
        return;
    }
    if (dt == KBIN_DTYPE_INT8_SYM_PC) {
        const float scale = fp16_to_f32(table.i8_scales()[row]);
        const int8_t* q = table.i8_weights() + static_cast<size_t>(row) * D;
        for (uint32_t c = 0; c < D; ++c) {
            out_fp16[c] = f32_to_fp16(scale * static_cast<float>(q[c]));
        }
        return;
    }
    if (kbin_dtype_is_lut(static_cast<uint16_t>(dt))) {
        const uint32_t active = resolve_isa(isa_flags);
#if KIRINKI_HAS_NEON
        if ((active & KIRINKI_ISA_ARM_NEON) != 0u) {
            dequant_row_lut_f16_neon(table, row, out_fp16);
            return;
        }
#else
        (void)active;
#endif
        dequant_row_lut_f16_scalar(table, row, out_fp16);
    }
}

void dequantize_row_f32(
    const TensorView& weight,
    uint32_t          row_idx,
    float*            out_f32,
    uint32_t          isa_flags
) {
    if (!weight.valid() || !out_f32 || row_idx >= weight.rows() || weight.cols() == 0u) return;
    const uint32_t C = weight.cols();
    const kbin_dtype_t dt = weight.dtype();
    const uint32_t active = resolve_isa(isa_flags);

    if (dt == KBIN_DTYPE_FP32) {
        std::memcpy(out_f32, weight.fp32() + static_cast<size_t>(row_idx) * C, C * sizeof(float));
        return;
    }
    if (dt == KBIN_DTYPE_FP16) {
        fp16_to_f32_vec(weight.fp16() + static_cast<size_t>(row_idx) * C, out_f32, C);
        return;
    }
    if (dt == KBIN_DTYPE_INT8_SYM_PC) {
        const float scale = fp16_to_f32(weight.i8_scales()[row_idx]);
        const int8_t* q = weight.i8_weights() + static_cast<size_t>(row_idx) * C;
        uint32_t c = 0;
#if KIRINKI_HAS_NEON
        if ((active & KIRINKI_ISA_ARM_NEON) != 0u) {
            const float32x4_t vscale = vdupq_n_f32(scale);
            for (; c + 16u <= C; c += 16u) {
                const int8x16_t qv = vld1q_s8(q + c);
                const int16x8_t lo16 = vmovl_s8(vget_low_s8(qv));
                const int16x8_t hi16 = vmovl_s8(vget_high_s8(qv));
                vst1q_f32(out_f32 + c,      vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vscale));
                vst1q_f32(out_f32 + c + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vscale));
                vst1q_f32(out_f32 + c + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vscale));
                vst1q_f32(out_f32 + c + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vscale));
            }
            for (; c + 8u <= C; c += 8u) {
                const int16x8_t s16 = vmovl_s8(vld1_s8(q + c));
                vst1q_f32(out_f32 + c,     vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))), vscale));
                vst1q_f32(out_f32 + c + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vscale));
            }
        }
#endif
        for (; c < C; ++c) {
            out_f32[c] = scale * static_cast<float>(q[c]);
        }
        return;
    }
    if (kbin_dtype_is_lut(static_cast<uint16_t>(dt))) {
#if KIRINKI_HAS_NEON
        if ((active & KIRINKI_ISA_ARM_NEON) != 0u) {
            alignas(64) uint16_t tmp_stack[4096];
            uint16_t* tmp = tmp_stack;
            if (C > 4096u) {
                auto& scratch = gemm_tls_scratch();
                if (scratch.x_f16.size() < C) scratch.x_f16.resize(C);
                tmp = scratch.x_f16.data();
            }
            dequant_row_lut_f16_neon(weight, row_idx, tmp);
            fp16_to_f32_vec(tmp, out_f32, C);
            return;
        }
#else
        (void)active;
#endif
        dequant_row_f32_scalar(weight, row_idx, out_f32);
    }
}

void embedding_lookup_f32(
    const TensorView& table,
    int32_t           token_id,
    float*            out,
    uint32_t          isa_flags
) {
    if (!table.valid() || !out || table.rows() == 0u) return;
    const uint32_t V = table.rows();
    const uint32_t row = (token_id <= 0) ? 0u
                       : (static_cast<uint32_t>(token_id) >= V ? (V - 1u) : static_cast<uint32_t>(token_id));
    dequantize_row_f32(table, row, out, isa_flags);
}

void embedding_lookup_batch_f32(
    const TensorView& table,
    const int32_t*    token_ids,
    int32_t           count,
    float*            out,
    uint32_t          isa_flags
) {
    if (!table.valid() || !token_ids || !out || count <= 0) return;
    const uint32_t D = table.cols();
    for (int32_t i = 0; i < count; ++i) {
        embedding_lookup_f32(table, token_ids[i], out + static_cast<size_t>(i) * D, isa_flags);
    }
}

void matmul_f32(
    const float* a,
    const float* b,
    float*       c,
    int32_t      M,
    int32_t      N,
    int32_t      K,
    bool         transpose_b,
    float        alpha,
    bool         accumulate
) {
    if (!a || !b || !c || M <= 0 || N <= 0 || K <= 0) return;

    if (transpose_b) {
        for (int32_t m = 0; m < M; ++m) {
            const float* am = a + static_cast<size_t>(m) * K;
            float* cm = c + static_cast<size_t>(m) * N;
            for (int32_t n = 0; n < N; ++n) {
                const float* bn = b + static_cast<size_t>(n) * K;
                float sum = 0.0f;
                int32_t k = 0;
#if KIRINKI_HAS_NEON
                float32x4_t v0 = vdupq_n_f32(0.0f);
                float32x4_t v1 = vdupq_n_f32(0.0f);
                for (; k + 8 <= K; k += 8) {
                    v0 = vfmaq_f32(v0, vld1q_f32(am + k),     vld1q_f32(bn + k));
                    v1 = vfmaq_f32(v1, vld1q_f32(am + k + 4), vld1q_f32(bn + k + 4));
                }
                sum = vaddvq_f32(vaddq_f32(v0, v1));
#endif
                for (; k < K; ++k) sum += am[k] * bn[k];
                const float val = alpha * sum;
                cm[n] = accumulate ? (cm[n] + val) : val;
            }
        }
    } else {
        for (int32_t m = 0; m < M; ++m) {
            const float* am = a + static_cast<size_t>(m) * K;
            float* cm = c + static_cast<size_t>(m) * N;
            if (!accumulate) {
                std::memset(cm, 0, static_cast<size_t>(N) * sizeof(float));
            }
            for (int32_t k = 0; k < K; ++k) {
                const float ak = alpha * am[k];
                const float* bk = b + static_cast<size_t>(k) * N;
                int32_t n = 0;
#if KIRINKI_HAS_NEON
                const float32x4_t vak = vdupq_n_f32(ak);
                for (; n + 4 <= N; n += 4) {
                    vst1q_f32(cm + n, vfmaq_f32(vld1q_f32(cm + n), vak, vld1q_f32(bk + n)));
                }
#endif
                for (; n < N; ++n) cm[n] += ak * bk[n];
            }
        }
    }
}

} // namespace kirinki
