/*
 * mel_frontend.cpp — Portable 128-mel (Kirinki-Global) & 80-mel (Kirinki-110M) Slaney STFT frontends
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mel_frontend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define KIRINKI_MEL_NEON 1
#else
#define KIRINKI_MEL_NEON 0
#endif

namespace kirinki {

namespace {

static constexpr double kPi = 3.14159265358979323846;

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

inline bool is_power_of_two(uint32_t n) noexcept {
    return n >= 2u && (n & (n - 1u)) == 0u;
}

double hz_to_mel_slaney(double freq) noexcept {
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp; // 15.0
    const double logstep = std::log(6.4) / 27.0;
    if (freq >= min_log_hz) {
        return min_log_mel + std::log(freq / min_log_hz) / logstep;
    }
    return freq / f_sp;
}

double mel_to_hz_slaney(double mel) noexcept {
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp; // 15.0
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= min_log_mel) {
        return min_log_hz * std::exp(logstep * (mel - min_log_mel));
    }
    return f_sp * mel;
}

// Mirror index safely into [0, n - 1] matching torch.nn.functional.pad(..., mode='reflect').
inline size_t reflect_index(int64_t idx, size_t n) noexcept {
    if (n <= 1u) return 0u;
    const int64_t period = static_cast<int64_t>(2u * (n - 1u));
    int64_t m = idx % period;
    if (m < 0) m += period;
    if (m >= static_cast<int64_t>(n)) {
        m = period - m;
    }
    return static_cast<size_t>(m);
}

inline float dot_bins(const float* a, const float* b, uint32_t n) noexcept {
    uint32_t i = 0u;
    float sum = 0.0f;
#if KIRINKI_MEL_NEON
    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        v0 = vfmaq_f32(v0, vld1q_f32(a + i),     vld1q_f32(b + i));
        v1 = vfmaq_f32(v1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4u <= n; i += 4u) {
        v0 = vfmaq_f32(v0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum = vaddvq_f32(vaddq_f32(v0, v1));
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// In-place radix-2 iterative Cooley-Tukey forward FFT of power-of-two length N.
void fft_radix2_forward(
    float*          re,
    float*          im,
    uint32_t        N,
    const uint32_t* bitrev,
    const float*    tw_cos,
    const float*    tw_sin
) noexcept {
    for (uint32_t i = 0u; i < N; ++i) {
        const uint32_t j = bitrev[i];
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }

    uint32_t tw_base = 0u;
    for (uint32_t len = 2u; len <= N; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const float* c_tbl = tw_cos + tw_base;
        const float* s_tbl = tw_sin + tw_base;
        for (uint32_t i = 0u; i < N; i += len) {
            for (uint32_t j = 0u; j < half; ++j) {
                const float wr = c_tbl[j];
                const float wi = s_tbl[j];
                const uint32_t u = i + j;
                const uint32_t v = u + half;
                const float tr = wr * re[v] - wi * im[v];
                const float ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
        tw_base += half;
    }
}

} // namespace

/* ========================================================================== */
/* MelFrontend Static Builders & Presets                                      */
/* ========================================================================== */

MelConfig MelFrontend::config_global_128() noexcept {
    MelConfig c;
    c.sample_rate    = 16000u;
    c.n_fft          = 512u;
    c.win_length     = 400u;
    c.hop_length     = 160u;
    c.n_mels         = 128u;
    c.preemphasis    = 0.97f;
    c.log_zero_guard = 5.960464477539063e-8f; // 2^-24
    c.norm_eps       = 1e-5f;
    c.fmin           = 0.0f;
    c.fmax           = 8000.0f;
    c.dither         = 0.0f;
    c.periodic_hann  = false;
    c.slaney_norm    = true;
    c.feat_len_floor = true;
    c.reflect_pad    = false;
    return c;
}

MelConfig MelFrontend::config_110m_80() noexcept {
    MelConfig c;
    c.sample_rate    = 16000u;
    c.n_fft          = 512u;
    c.win_length     = 400u;
    c.hop_length     = 160u;
    c.n_mels         = 80u;
    c.preemphasis    = 0.97f;
    c.log_zero_guard = 5.960464477539063e-8f; // 2^-24
    c.norm_eps       = 1e-5f;
    c.fmin           = 0.0f;
    c.fmax           = 8000.0f;
    c.dither         = 0.0f;
    c.periodic_hann  = false;
    c.slaney_norm    = true;
    c.feat_len_floor = false;
    c.reflect_pad    = true;
    return c;
}

std::vector<float> MelFrontend::build_slaney_filterbank(
    uint32_t n_freq_bins,
    uint32_t n_mels,
    double   fmin,
    double   fmax,
    double   sample_rate,
    bool     slaney_norm
) {
    std::vector<double> fft_freqs(n_freq_bins, 0.0);
    const double max_fft = sample_rate * 0.5;
    const double bin_denom = static_cast<double>(std::max<uint32_t>(n_freq_bins - 1u, 1u));
    for (uint32_t b = 0u; b < n_freq_bins; ++b) {
        fft_freqs[b] = max_fft * static_cast<double>(b) / bin_denom;
    }

    const double mel_min = hz_to_mel_slaney(fmin);
    const double mel_max = hz_to_mel_slaney(fmax);
    const uint32_t edge_count = n_mels + 2u;
    std::vector<double> hz_edges(edge_count, 0.0);
    const double edge_denom = static_cast<double>(edge_count - 1u);
    for (uint32_t i = 0u; i < edge_count; ++i) {
        const double m = mel_min + (mel_max - mel_min) * static_cast<double>(i) / edge_denom;
        hz_edges[i] = mel_to_hz_slaney(m);
    }

    std::vector<float> filters(static_cast<size_t>(n_mels) * n_freq_bins, 0.0f);
    for (uint32_t m = 0u; m < n_mels; ++m) {
        const double f_left   = hz_edges[m];
        const double f_center = hz_edges[m + 1u];
        const double f_right  = hz_edges[m + 2u];
        const double enorm    = slaney_norm ? (2.0 / (f_right - f_left)) : 1.0;
        const double left_span  = f_center - f_left;
        const double right_span = f_right - f_center;
        const size_t row_off = static_cast<size_t>(m) * n_freq_bins;
        for (uint32_t b = 0u; b < n_freq_bins; ++b) {
            const double f    = fft_freqs[b];
            const double down = (f - f_left) / left_span;
            const double up   = (f_right - f) / right_span;
            const double tri  = std::max(0.0, std::min(down, up));
            filters[row_off + b] = static_cast<float>(tri * enorm);
        }
    }
    return filters;
}

std::vector<float> MelFrontend::build_hann_window(uint32_t win_length, bool periodic) {
    std::vector<float> w(win_length, 0.0f);
    if (win_length == 0u) return w;
    if (win_length == 1u) {
        w[0] = 1.0f;
        return w;
    }
    const double denom = periodic ? static_cast<double>(win_length)
                                  : static_cast<double>(win_length - 1u);
    for (uint32_t n = 0u; n < win_length; ++n) {
        w[n] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) / denom)));
    }
    return w;
}

/* ========================================================================== */
/* MelFrontend Initialization & Extraction                                    */
/* ========================================================================== */

kirinki_status_t MelFrontend::init(
    const MelConfig& cfg,
    const float*     custom_fb,
    const float*     custom_window,
    std::string*     err
) {
    if (!is_power_of_two(cfg.n_fft) || cfg.win_length == 0u || cfg.win_length > cfg.n_fft ||
        cfg.hop_length == 0u || cfg.n_mels == 0u || cfg.sample_rate == 0u) {
        set_err(err, "invalid MelConfig parameters");
        return KIRINKI_ERR_INVALID_ARG;
    }

    cfg_ = cfg;
    const uint32_t n_bins = cfg_.n_fft / 2u + 1u;

    if (custom_fb) {
        fb_.assign(custom_fb, custom_fb + static_cast<size_t>(cfg_.n_mels) * n_bins);
    } else {
        fb_ = build_slaney_filterbank(
            n_bins, cfg_.n_mels, cfg_.fmin, cfg_.fmax, cfg_.sample_rate, cfg_.slaney_norm);
    }

    if (custom_window) {
        window_.assign(custom_window, custom_window + cfg_.win_length);
    } else {
        window_ = build_hann_window(cfg_.win_length, cfg_.periodic_hann);
    }

    // Precompute bit-reversal indices and radix-2 twiddle factors.
    const uint32_t N = cfg_.n_fft;
    uint32_t log2n = 0u;
    while ((uint32_t{1u} << log2n) < N) ++log2n;

    bitrev_.resize(N);
    for (uint32_t i = 0u; i < N; ++i) {
        uint32_t x = i;
        uint32_t r = 0u;
        for (uint32_t b = 0u; b < log2n; ++b) {
            r = (r << 1u) | (x & 1u);
            x >>= 1u;
        }
        bitrev_[i] = r;
    }

    // Total twiddles across all stages = 1 + 2 + 4 + ... + N/2 = N - 1.
    fft_cos_.resize(N - 1u);
    fft_sin_.resize(N - 1u);
    uint32_t tw_base = 0u;
    for (uint32_t len = 2u; len <= N; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const double step = -2.0 * kPi / static_cast<double>(len);
        for (uint32_t j = 0u; j < half; ++j) {
            const double ang = step * static_cast<double>(j);
            fft_cos_[tw_base + j] = static_cast<float>(std::cos(ang));
            fft_sin_[tw_base + j] = static_cast<float>(std::sin(ang));
        }
        tw_base += half;
    }

    initialized_ = true;
    return KIRINKI_OK;
}

kirinki_status_t MelFrontend::init_from_asset(const AssetView& asset, std::string* err) {
    if (!asset.valid() || asset.bytes < sizeof(kbin_mel_frontend_header_t)) {
        set_err(err, "invalid or truncated KBIN_ASSET_MEL_FRONTEND asset");
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    kbin_mel_frontend_header_t hdr{};
    std::memcpy(&hdr, asset.data, sizeof(hdr));
    if (hdr.struct_size != sizeof(kbin_mel_frontend_header_t)) {
        set_err(err, "mel frontend asset struct_size mismatch");
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    if (!is_power_of_two(hdr.n_fft) || hdr.n_freq_bins != hdr.n_fft / 2u + 1u) {
        set_err(err, "mel frontend asset invalid n_fft / n_freq_bins");
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    MelConfig cfg;
    cfg.sample_rate    = hdr.sample_rate;
    cfg.n_fft          = hdr.n_fft;
    cfg.win_length     = hdr.win_length;
    cfg.hop_length     = hdr.hop_length;
    cfg.n_mels         = hdr.n_mels;
    cfg.preemphasis    = hdr.preemphasis;
    cfg.log_zero_guard = hdr.log_zero_guard;
    cfg.norm_eps       = hdr.norm_eps;
    cfg.fmin           = hdr.fmin;
    cfg.fmax           = hdr.fmax;
    cfg.dither         = hdr.dither;
    cfg.slaney_norm    = (hdr.flags & KBIN_MEL_FLAG_SLANEY_NORM) != 0u;
    cfg.periodic_hann  = (hdr.flags & KBIN_MEL_FLAG_PERIODIC_HANN) != 0u;
    cfg.feat_len_floor = (hdr.flags & KBIN_MEL_FLAG_FEAT_LEN_FLOOR) != 0u;
    cfg.reflect_pad    = (hdr.flags & KBIN_MEL_FLAG_REFLECT_PAD) != 0u;

    const float* custom_fb = nullptr;
    std::vector<float> fb_copy;
    if ((hdr.flags & KBIN_MEL_FLAG_HAS_FB_F32) != 0u && hdr.fb_offset != 0u) {
        const uint64_t fb_bytes = static_cast<uint64_t>(hdr.n_mels) * hdr.n_freq_bins * sizeof(float);
        if (hdr.fb_offset > asset.bytes || fb_bytes > asset.bytes - hdr.fb_offset) {
            set_err(err, "mel asset filterbank exceeds asset bounds");
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        fb_copy.resize(static_cast<size_t>(hdr.n_mels) * hdr.n_freq_bins);
        std::memcpy(fb_copy.data(), asset.data + hdr.fb_offset, static_cast<size_t>(fb_bytes));
        custom_fb = fb_copy.data();
    }

    const float* custom_win = nullptr;
    std::vector<float> win_copy;
    if ((hdr.flags & KBIN_MEL_FLAG_HAS_WINDOW_F32) != 0u && hdr.window_offset != 0u) {
        const uint64_t win_bytes = static_cast<uint64_t>(hdr.win_length) * sizeof(float);
        if (hdr.window_offset > asset.bytes || win_bytes > asset.bytes - hdr.window_offset) {
            set_err(err, "mel asset window exceeds asset bounds");
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        win_copy.resize(hdr.win_length);
        std::memcpy(win_copy.data(), asset.data + hdr.window_offset, static_cast<size_t>(win_bytes));
        custom_win = win_copy.data();
    }

    return init(cfg, custom_fb, custom_win, err);
}

int32_t MelFrontend::extract_into(
    const float* samples,
    size_t       num_samples,
    float*       out_features,
    int32_t      max_frames,
    int32_t*     out_feat_len
) const {
    if (!initialized_ || !out_features || max_frames <= 0) {
        if (out_feat_len) *out_feat_len = 0;
        return 0;
    }

    const uint32_t n_fft  = cfg_.n_fft;
    const uint32_t pad    = n_fft / 2u;
    const uint32_t hop    = cfg_.hop_length;
    const uint32_t win_l  = cfg_.win_length;
    const uint32_t n_mels = cfg_.n_mels;
    const uint32_t n_bins = n_fft / 2u + 1u;

    if (!samples || num_samples == 0u) {
        std::memset(out_features, 0, static_cast<size_t>(max_frames) * n_mels * sizeof(float));
        if (out_feat_len) *out_feat_len = 0;
        return 0;
    }

    // 1. Optional deterministic dither + preemphasis into temporary buffer, then center pad.
    std::vector<float> pre(num_samples);
    if (cfg_.dither > 0.0f) {
        std::mt19937 rng(static_cast<uint32_t>(num_samples));
        std::normal_distribution<float> norm(0.0f, 1.0f);
        std::vector<float> dithered(num_samples);
        for (size_t i = 0; i < num_samples; ++i) {
            dithered[i] = samples[i] + cfg_.dither * norm(rng);
        }
        pre[0] = dithered[0];
        if (cfg_.preemphasis != 0.0f) {
            for (size_t i = 1; i < num_samples; ++i) {
                pre[i] = dithered[i] - cfg_.preemphasis * dithered[i - 1];
            }
        } else {
            std::memcpy(pre.data(), dithered.data(), num_samples * sizeof(float));
        }
    } else {
        pre[0] = samples[0];
        if (cfg_.preemphasis != 0.0f) {
            const float coeff = cfg_.preemphasis;
            for (size_t i = 1; i < num_samples; ++i) {
                pre[i] = samples[i] - coeff * samples[i - 1];
            }
        } else {
            std::memcpy(pre.data(), samples, num_samples * sizeof(float));
        }
    }

    const size_t padded_len = num_samples + static_cast<size_t>(2u * pad);
    std::vector<float> padded(padded_len, 0.0f);
    std::memcpy(padded.data() + pad, pre.data(), num_samples * sizeof(float));

    if (cfg_.reflect_pad && num_samples > 1u) {
        for (uint32_t i = 0u; i < pad; ++i) {
            const int64_t left_src = static_cast<int64_t>(pad) - static_cast<int64_t>(i);
            padded[i] = pre[reflect_index(left_src, num_samples)];

            const int64_t right_src = static_cast<int64_t>(num_samples) - 2 - static_cast<int64_t>(i);
            padded[pad + num_samples + i] = pre[reflect_index(right_src, num_samples)];
        }
    } else if (cfg_.reflect_pad && num_samples == 1u) {
        std::fill(padded.begin(), padded.end(), pre[0]);
    }

    const int32_t t_mel_full = static_cast<int32_t>(1u + (padded_len - n_fft) / hop);
    const int32_t feat_len_full = cfg_.feat_len_floor
        ? std::min<int32_t>(t_mel_full, static_cast<int32_t>(num_samples / hop))
        : t_mel_full;

    const int32_t t_use = std::min(t_mel_full, max_frames);
    const int32_t feat_len = std::min(feat_len_full, t_use);
    if (out_feat_len) *out_feat_len = feat_len;

    // 2. Per-frame centered Hann window -> Radix-2 FFT -> power spectrum -> log-mel [n_mels, t_use].
    std::vector<float> re(n_fft, 0.0f);
    std::vector<float> im(n_fft, 0.0f);
    std::vector<float> power(n_bins, 0.0f);
    std::vector<float> log_mel(static_cast<size_t>(n_mels) * t_use, 0.0f);
    const uint32_t win_pad = (n_fft - win_l) / 2u;

    for (int32_t t = 0; t < feat_len; ++t) {
        const size_t start = static_cast<size_t>(t) * hop;
        std::memset(re.data(), 0, n_fft * sizeof(float));
        std::memset(im.data(), 0, n_fft * sizeof(float));
        for (uint32_t i = 0u; i < win_l; ++i) {
            re[win_pad + i] = padded[start + win_pad + i] * window_[i];
        }

        fft_radix2_forward(re.data(), im.data(), n_fft, bitrev_.data(), fft_cos_.data(), fft_sin_.data());

        for (uint32_t k = 0u; k < n_bins; ++k) {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        for (uint32_t m = 0u; m < n_mels; ++m) {
            const float mel_e = dot_bins(fb_.data() + static_cast<size_t>(m) * n_bins, power.data(), n_bins);
            log_mel[static_cast<size_t>(m) * t_use + t] = std::log(mel_e + cfg_.log_zero_guard);
        }
    }

    // 3. Per-mel-bin unbiased normalization over [0 .. feat_len) into [max_frames, n_mels].
    std::memset(out_features, 0, static_cast<size_t>(max_frames) * n_mels * sizeof(float));
    if (feat_len <= 0) {
        return t_use;
    }

    const double denom_mean = static_cast<double>(std::max(feat_len, 1));
    const double denom_var  = static_cast<double>(std::max(feat_len - 1, 1));
    for (uint32_t m = 0u; m < n_mels; ++m) {
        const float* row = log_mel.data() + static_cast<size_t>(m) * t_use;
        double sum = 0.0;
        for (int32_t t = 0; t < feat_len; ++t) {
            sum += static_cast<double>(row[t]);
        }
        const float mean = static_cast<float>(sum / denom_mean);

        double vsum = 0.0;
        for (int32_t t = 0; t < feat_len; ++t) {
            const double d = static_cast<double>(row[t] - mean);
            vsum += d * d;
        }
        const float std_v = std::sqrt(static_cast<float>(vsum / denom_var));
        const float inv_std = 1.0f / (std_v + cfg_.norm_eps);

        for (int32_t t = 0; t < feat_len; ++t) {
            out_features[static_cast<size_t>(t) * n_mels + m] = (row[t] - mean) * inv_std;
        }
    }

    return t_use;
}

void MelFrontend::extract(const float* samples, size_t num_samples, MelOutput& out) const {
    if (!initialized_ || !samples || num_samples == 0u) {
        out.features.clear();
        out.t_mel    = 0;
        out.feat_len = 0;
        out.n_mels   = initialized_ ? static_cast<int32_t>(cfg_.n_mels) : 0;
        return;
    }

    const int32_t t_mel = static_cast<int32_t>(1u + num_samples / cfg_.hop_length);
    out.n_mels = static_cast<int32_t>(cfg_.n_mels);
    out.features.resize(static_cast<size_t>(t_mel) * cfg_.n_mels);
    out.t_mel = extract_into(samples, num_samples, out.features.data(), t_mel, &out.feat_len);
}

MelOutput MelFrontend::extract(const float* samples, size_t num_samples) const {
    MelOutput out;
    extract(samples, num_samples, out);
    return out;
}

} // namespace kirinki
