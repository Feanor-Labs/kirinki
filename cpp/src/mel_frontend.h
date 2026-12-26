/*
 * mel_frontend.h — Portable 128-mel (Kirinki-Global) & 80-mel (Kirinki-110M) Slaney STFT frontends
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_MEL_FRONTEND_H
#define KIRINKI_MEL_FRONTEND_H

#include "kbin_loader.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kirinki {

struct MelConfig {
    uint32_t sample_rate    = 16000;
    uint32_t n_fft          = 512;
    uint32_t win_length     = 400;
    uint32_t hop_length     = 160;
    uint32_t n_mels         = 128;
    float    preemphasis    = 0.97f;
    float    log_zero_guard = 5.960464477539063e-8f; /**< 2^-24 */
    float    norm_eps       = 1e-5f;
    float    fmin           = 0.0f;
    float    fmax           = 8000.0f;
    float    dither         = 0.0f;  /**< 0.0f matches Swift SlaneyMelFrontend; >0 uses deterministic seed(n_samples). */
    bool     periodic_hann  = false; /**< false = symmetric Hann (periodic=False). */
    bool     slaney_norm    = true;
    bool     feat_len_floor = true;  /**< true = min(t_mel, n_samples / hop) (Global); false = t_mel (110M). */
    bool     reflect_pad    = false; /**< false = constant zero center pad (Global); true = reflect pad (110M Core ML). */
};

struct MelOutput {
    std::vector<float> features; /**< [t_mel, n_mels] row-major FP32; frames >= feat_len zeroed. */
    int32_t            t_mel    = 0;
    int32_t            feat_len = 0;
    int32_t            n_mels   = 0;
};

/**
 * Self-contained Radix-2 FFT + Slaney log-mel spectrogram extractor (zero external FFT deps).
 *
 * Supports both:
 *   - Kirinki-Global 128-mel Slaney STFT (`config_global_128()`, analytical filterbank)
 *   - Kirinki-110M 80-mel Slaney STFT (`config_110m_80()` or `init_from_asset()` using `asr.mel`)
 *
 * Thread-safe for concurrent `extract()` calls after `init()` / `init_from_asset()`.
 */
class MelFrontend {
public:
    MelFrontend() = default;

    static MelConfig config_global_128() noexcept;
    static MelConfig config_110m_80() noexcept;

    /**
     * Initialize from explicit MelConfig plus optional custom filterbank `[n_mels, n_fft/2 + 1]`
     * and window `[win_length]`. Null pointers compute analytical Slaney / Hann tables.
     */
    kirinki_status_t init(
        const MelConfig& cfg,
        const float*     custom_fb     = nullptr,
        const float*     custom_window = nullptr,
        std::string*     err           = nullptr
    );

    /**
     * Initialize directly from a `KBIN_ASSET_MEL_FRONTEND` asset (`global.mel` or `asr.mel`).
     * Automatically loads embedded FP32 filterbank/window when present, honors
     * `KBIN_MEL_FLAG_REFLECT_PAD` / `KBIN_MEL_FLAG_FEAT_LEN_FLOOR` / `KBIN_MEL_FLAG_PERIODIC_HANN`,
     * and falls back to analytical Slaney / Hann otherwise.
     */
    kirinki_status_t init_from_asset(
        const AssetView& asset,
        std::string*     err = nullptr
    );

    bool is_initialized() const noexcept { return initialized_; }
    const MelConfig& config() const noexcept { return cfg_; }
    uint32_t n_freq_bins() const noexcept { return cfg_.n_fft / 2u + 1u; }
    const std::vector<float>& filterbank() const noexcept { return fb_; } /**< [n_mels, n_freq_bins] */
    const std::vector<float>& window() const noexcept { return window_; }  /**< [win_length] */

    /** Extract normalized log-mel features `[t_mel, n_mels]` into `out` (reuses capacity). */
    void extract(const float* samples, size_t num_samples, MelOutput& out) const;
    MelOutput extract(const float* samples, size_t num_samples) const;

    /**
     * Extract normalized log-mel features directly into a caller-owned buffer
     * `[max_frames, n_mels]` (pads trailing frames with 0 if `t_mel < max_frames`),
     * returning `t_mel` and writing valid `feat_len` to `*out_feat_len`.
     */
    int32_t extract_into(
        const float* samples,
        size_t       num_samples,
        float*       out_features,
        int32_t      max_frames,
        int32_t*     out_feat_len = nullptr
    ) const;

    /** Exact analytical Slaney mel filterbank `[n_mels, n_freq_bins]` row-major FP32. */
    static std::vector<float> build_slaney_filterbank(
        uint32_t n_freq_bins,
        uint32_t n_mels,
        double   fmin        = 0.0,
        double   fmax        = 8000.0,
        double   sample_rate = 16000.0,
        bool     slaney_norm = true
    );

    /** Hann window `[win_length]` (`periodic == false` is symmetric `n / (N - 1)`). */
    static std::vector<float> build_hann_window(uint32_t win_length, bool periodic = false);

private:
    bool               initialized_ = false;
    MelConfig          cfg_{};
    std::vector<float> fb_;          /**< [n_mels, n_freq_bins] row-major */
    std::vector<float> window_;      /**< [win_length] */
    std::vector<float> fft_cos_;     /**< Precomputed twiddle cosines for n_fft */
    std::vector<float> fft_sin_;     /**< Precomputed twiddle sines for n_fft */
    std::vector<uint32_t> bitrev_;   /**< Precomputed bit-reversal permutation */
};

} // namespace kirinki

#endif /* KIRINKI_MEL_FRONTEND_H */
