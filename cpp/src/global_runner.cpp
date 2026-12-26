/*
 * global_runner.cpp — Kirinki-Global (24L FastConformer + 4L GQA Decoder) Inference Engine
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "global_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "lut_gemm.h"
#include "overlap_stitcher.h"

namespace kirinki {

namespace {

constexpr int32_t kMelFrames5s = 501;
constexpr int32_t kMelFrames15s = 1501;
constexpr int32_t kPromptBatchCap = 8;

inline double now_ms_since(std::chrono::steady_clock::time_point t0) noexcept {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

std::string layer_name(const char* prefix, uint32_t i, const char* suffix) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s%u%s", prefix, i, suffix);
    return std::string(buf);
}

template <typename T>
uint64_t vec_bytes(const std::vector<T>& v) noexcept {
    return static_cast<uint64_t>(v.capacity()) * sizeof(T);
}

}  // namespace

/* ========================================================================== */
/* Static Utility Methods                                                     */
/* ========================================================================== */

std::vector<int32_t> GlobalRunner::make_prompt_ids(
    const kbin_global_config_t& cfg,
    kirinki_language_t language,
    kirinki_mode_t mode
) {
    const int32_t mode_id = (mode == KIRINKI_MODE_VERBATIM)
        ? static_cast<int32_t>(cfg.mode_verbatim_id)
        : static_cast<int32_t>(cfg.mode_clean_id);
    int32_t lang_id = kirinki_language_prompt_token_id(language);
    if (lang_id < 0) {
        lang_id = kirinki_language_prompt_token_id(KIRINKI_LANG_AUTO);
    }
    return {
        static_cast<int32_t>(cfg.prompt_prefix_ids[0]),
        static_cast<int32_t>(cfg.prompt_prefix_ids[1]),
        static_cast<int32_t>(cfg.prompt_prefix_ids[2]),
        static_cast<int32_t>(cfg.prompt_prefix_ids[3]),
        mode_id,
        lang_id,
    };
}

bool GlobalRunner::detect_repeat_loop(const std::vector<int32_t>& ids) noexcept {
    const size_t n = ids.size();
    if (n < 20u) return false;
    const size_t tail = n - 4u;
    int consecutive = 1;
    size_t idx = n - 8u;
    while (true) {
        bool eq = true;
        for (size_t k = 0; k < 4u; ++k) {
            if (ids[idx + k] != ids[tail + k]) {
                eq = false;
                break;
            }
        }
        if (!eq) break;
        ++consecutive;
        if (consecutive >= 5) return true;
        if (idx < 4u) break;
        idx -= 4u;
    }
    return false;
}

std::vector<std::pair<size_t, size_t>> GlobalRunner::slice_chunk_ranges(
    size_t num_samples,
    double window_sec,
    double overlap_sec
) {
    const size_t win_n = static_cast<size_t>(std::llround(window_sec * static_cast<double>(KIRINKI_SAMPLE_RATE)));
    const size_t stride_n = std::max<size_t>(
        1u,
        static_cast<size_t>(std::llround((window_sec - overlap_sec) * static_cast<double>(KIRINKI_SAMPLE_RATE)))
    );
    if (num_samples <= win_n) {
        return {{0u, num_samples}};
    }
    std::vector<std::pair<size_t, size_t>> out;
    const size_t min_tail = static_cast<size_t>(0.35 * static_cast<double>(KIRINKI_SAMPLE_RATE));
    size_t start = 0;
    while (start < num_samples) {
        const size_t end = std::min(num_samples, start + win_n);
        out.emplace_back(start, end);
        if (end >= num_samples) break;
        start += stride_n;
        if (num_samples - start < min_tail) break;
    }
    return out;
}

/* ========================================================================== */
/* Initialization & Weight Binding                                            */
/* ========================================================================== */

kirinki_status_t GlobalRunner::init(
    KbinFile&& kbin,
    const kirinki_config_t& config,
    std::string* err
) {
    if (!kbin.is_open()) {
        if (err) *err = "KbinFile is not open";
        return KIRINKI_ERR_INVALID_ARG;
    }
    if (kbin.model_kind() != KBIN_MODEL_KIRINKI_GLOBAL) {
        if (err) *err = "Expected KBIN_MODEL_KIRINKI_GLOBAL .kbin container";
        return KIRINKI_ERR_MODEL_MISMATCH;
    }

    kbin_ = std::move(kbin);
    profile_ = config.profile;
    const uint32_t resolved_isa = active_isa_flags(config.isa_override_mask);
    isa_flags_ = (resolved_isa == KIRINKI_ISA_SCALAR && config.isa_override_mask != 0u)
        ? static_cast<uint32_t>(KIRINKI_ISA_FORCE_SCALAR)
        : resolved_isa;

    kirinki_status_t st = kbin_.read_global_config(cfg_, err);
    if (st != KIRINKI_OK) {
        return st;
    }
    if (cfg_.enc_hidden_size == 0u || cfg_.enc_num_heads == 0u ||
        (cfg_.enc_hidden_size % cfg_.enc_num_heads) != 0u ||
        cfg_.dec_num_heads == 0u || cfg_.dec_num_kv_heads == 0u ||
        (cfg_.dec_num_heads % cfg_.dec_num_kv_heads) != 0u ||
        cfg_.dec_vocab_size == 0u || cfg_.dec_cache_len == 0u) {
        if (err) *err = "Invalid global.config dimensions";
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    // Load embedded SentencePiece vocabulary
    auto vocab_asset = kbin_.find_asset("global.vocab");
    if (!vocab_asset.has_value()) {
        vocab_asset = kbin_.find_asset_by_kind(KBIN_ASSET_SP_VOCAB);
    }
    if (!vocab_asset.has_value() || !vocab_asset->valid()) {
        if (err) *err = "Missing global.vocab asset in Kirinki-Global .kbin";
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    if (!tokenizer_.init_from_kbin_asset(vocab_asset->data, static_cast<size_t>(vocab_asset->bytes), err)) {
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    // Load embedded Mel frontend asset (or analytical Slaney 128-mel fallback)
    auto mel_asset = kbin_.find_asset("global.mel");
    if (!mel_asset.has_value()) {
        mel_asset = kbin_.find_asset_by_kind(KBIN_ASSET_MEL_FRONTEND);
    }
    if (mel_asset.has_value() && mel_asset->valid()) {
        st = mel_.init_from_asset(*mel_asset, err);
        if (st != KIRINKI_OK) return st;
    } else {
        st = mel_.init(MelFrontend::config_global_128(), nullptr, nullptr, err);
        if (st != KIRINKI_OK) return st;
    }

    st = bind_weights(err);
    if (st != KIRINKI_OK) return st;

    const int32_t resolved_threads =
        default_threads_for_workload(config.num_threads, WorkloadProfile::kGlobalAsr);
    pool_ = std::make_unique<ThreadPool>(resolved_threads, config.big_core_affinity != 0u);

    const int32_t initial_max_mel =
        (profile_ == KIRINKI_PROFILE_KEYBOARD_RESIDENT_5S) ? kMelFrames5s : kMelFrames15s;
    allocate_workspace(initial_max_mel);
    return KIRINKI_OK;
}

kirinki_status_t GlobalRunner::bind_weights(std::string* err) {
    auto req = [&](std::string_view name, TensorView& tv) -> bool {
        return kbin_.require_tensor(name, tv, err) == KIRINKI_OK;
    };

    subs_w_.activation = SubsamplerAct::SiLU;
    subs_w_.mask_after_all_conv = true;
    if (!req("enc.subs.c0.weight", subs_w_.c0_w) ||
        !req("enc.subs.c0.bias", subs_w_.c0_b) ||
        !req("enc.subs.dw1.weight", subs_w_.dw1_w) ||
        !req("enc.subs.dw1.bias", subs_w_.dw1_b) ||
        !req("enc.subs.pw1.weight", subs_w_.pw1_w) ||
        !req("enc.subs.pw1.bias", subs_w_.pw1_b) ||
        !req("enc.subs.dw2.weight", subs_w_.dw2_w) ||
        !req("enc.subs.dw2.bias", subs_w_.dw2_b) ||
        !req("enc.subs.pw2.weight", subs_w_.pw2_w) ||
        !req("enc.subs.pw2.bias", subs_w_.pw2_b) ||
        !req("enc.subs.out.weight", subs_w_.out_w) ||
        !req("enc.subs.out.bias", subs_w_.out_b)) {
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    enc_layers_.resize(cfg_.enc_num_layers);
    for (uint32_t i = 0; i < cfg_.enc_num_layers; ++i) {
        auto& L = enc_layers_[i];
        if (!req(layer_name("enc.layers.", i, ".n_ffn1.weight"), L.n_ffn1) ||
            !req(layer_name("enc.layers.", i, ".ffn1.gate.weight"), L.ffn1_gate_w) ||
            !req(layer_name("enc.layers.", i, ".ffn1.gate.bias"), L.ffn1_gate_b) ||
            !req(layer_name("enc.layers.", i, ".ffn1.up.weight"), L.ffn1_up_w) ||
            !req(layer_name("enc.layers.", i, ".ffn1.up.bias"), L.ffn1_up_b) ||
            !req(layer_name("enc.layers.", i, ".ffn1.down.weight"), L.ffn1_down_w) ||
            !req(layer_name("enc.layers.", i, ".ffn1.down.bias"), L.ffn1_down_b) ||
            !req(layer_name("enc.layers.", i, ".n_attn.weight"), L.n_attn) ||
            !req(layer_name("enc.layers.", i, ".attn.q.weight"), L.attn_q_w) ||
            !req(layer_name("enc.layers.", i, ".attn.k.weight"), L.attn_k_w) ||
            !req(layer_name("enc.layers.", i, ".attn.v.weight"), L.attn_v_w) ||
            !req(layer_name("enc.layers.", i, ".attn.o.weight"), L.attn_o_w) ||
            !req(layer_name("enc.layers.", i, ".attn.o.bias"), L.attn_o_b) ||
            !req(layer_name("enc.layers.", i, ".attn.qn.weight"), L.attn_qn) ||
            !req(layer_name("enc.layers.", i, ".attn.kn.weight"), L.attn_kn) ||
            !req(layer_name("enc.layers.", i, ".n_conv.weight"), L.n_conv) ||
            !req(layer_name("enc.layers.", i, ".conv.pw1.weight"), L.conv_pw1_w) ||
            !req(layer_name("enc.layers.", i, ".conv.pw1.bias"), L.conv_pw1_b) ||
            !req(layer_name("enc.layers.", i, ".conv.dw.weight"), L.conv_dw_w) ||
            !req(layer_name("enc.layers.", i, ".conv.dw.bias"), L.conv_dw_b) ||
            !req(layer_name("enc.layers.", i, ".conv.pw2.weight"), L.conv_pw2_w) ||
            !req(layer_name("enc.layers.", i, ".conv.pw2.bias"), L.conv_pw2_b) ||
            !req(layer_name("enc.layers.", i, ".n_ffn2.weight"), L.n_ffn2) ||
            !req(layer_name("enc.layers.", i, ".ffn2.gate.weight"), L.ffn2_gate_w) ||
            !req(layer_name("enc.layers.", i, ".ffn2.gate.bias"), L.ffn2_gate_b) ||
            !req(layer_name("enc.layers.", i, ".ffn2.up.weight"), L.ffn2_up_w) ||
            !req(layer_name("enc.layers.", i, ".ffn2.up.bias"), L.ffn2_up_b) ||
            !req(layer_name("enc.layers.", i, ".ffn2.down.weight"), L.ffn2_down_w) ||
            !req(layer_name("enc.layers.", i, ".ffn2.down.bias"), L.ffn2_down_b)) {
            return KIRINKI_ERR_INVALID_FORMAT;
        }
    }

    if (!req("enc.norm.weight", enc_norm_w_) ||
        !req("dec.bridge.weight", dec_bridge_w_) ||
        !req("dec.embed.weight", dec_embed_w_) ||
        !req("dec.lm_head.weight", dec_lm_head_w_) ||
        !req("dec.norm.weight", dec_norm_w_)) {
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    dec_layers_.resize(cfg_.dec_num_layers);
    for (uint32_t i = 0; i < cfg_.dec_num_layers; ++i) {
        auto& D = dec_layers_[i];
        if (!req(layer_name("dec.layers.", i, ".n_sa.weight"), D.n_sa) ||
            !req(layer_name("dec.layers.", i, ".sa.q.weight"), D.sa_q_w) ||
            !req(layer_name("dec.layers.", i, ".sa.k.weight"), D.sa_k_w) ||
            !req(layer_name("dec.layers.", i, ".sa.v.weight"), D.sa_v_w) ||
            !req(layer_name("dec.layers.", i, ".sa.o.weight"), D.sa_o_w) ||
            !req(layer_name("dec.layers.", i, ".sa.qn.weight"), D.sa_qn) ||
            !req(layer_name("dec.layers.", i, ".sa.kn.weight"), D.sa_kn) ||
            !req(layer_name("dec.layers.", i, ".n_ca.weight"), D.n_ca) ||
            !req(layer_name("dec.layers.", i, ".ca.q.weight"), D.ca_q_w) ||
            !req(layer_name("dec.layers.", i, ".ca.k.weight"), D.ca_k_w) ||
            !req(layer_name("dec.layers.", i, ".ca.v.weight"), D.ca_v_w) ||
            !req(layer_name("dec.layers.", i, ".ca.o.weight"), D.ca_o_w) ||
            !req(layer_name("dec.layers.", i, ".ca.qn.weight"), D.ca_qn) ||
            !req(layer_name("dec.layers.", i, ".ca.kn.weight"), D.ca_kn) ||
            !req(layer_name("dec.layers.", i, ".n_mlp.weight"), D.n_mlp) ||
            !req(layer_name("dec.layers.", i, ".mlp.gate.weight"), D.mlp_gate_w) ||
            !req(layer_name("dec.layers.", i, ".mlp.up.weight"), D.mlp_up_w) ||
            !req(layer_name("dec.layers.", i, ".mlp.down.weight"), D.mlp_down_w)) {
            return KIRINKI_ERR_INVALID_FORMAT;
        }
    }
    return KIRINKI_OK;
}

void GlobalRunner::allocate_workspace(int32_t max_mel_frames) {
    if (max_mel_frames <= alloc_max_mel_frames_ && alloc_max_mel_frames_ > 0) {
        return;
    }

    const int32_t max_enc = subsampler_out_frames(max_mel_frames);
    const int32_t n_mels = static_cast<int32_t>(cfg_.enc_num_mel_bins);
    const int32_t enc_d = static_cast<int32_t>(cfg_.enc_hidden_size);
    const int32_t enc_h = static_cast<int32_t>(cfg_.enc_num_heads);
    const int32_t enc_dh = enc_d / enc_h;
    const int32_t enc_i = static_cast<int32_t>(cfg_.enc_intermediate_size);
    const int32_t subs_c = static_cast<int32_t>(cfg_.enc_subsampling_channels);

    const int32_t dec_l = static_cast<int32_t>(cfg_.dec_num_layers);
    const int32_t dec_d = static_cast<int32_t>(cfg_.dec_hidden_size);
    const int32_t dec_h = static_cast<int32_t>(cfg_.dec_num_heads);
    const int32_t dec_kvh = static_cast<int32_t>(cfg_.dec_num_kv_heads);
    const int32_t dec_dh = static_cast<int32_t>(cfg_.dec_head_dim);
    const int32_t dec_i = static_cast<int32_t>(cfg_.dec_intermediate_size);
    const int32_t cache_len = static_cast<int32_t>(cfg_.dec_cache_len);
    const int32_t vocab = static_cast<int32_t>(cfg_.dec_vocab_size);

    // Precompute RoPE tables
    enc_rope_cos_.resize(static_cast<size_t>(max_enc) * static_cast<size_t>(enc_dh / 2));
    enc_rope_sin_.resize(static_cast<size_t>(max_enc) * static_cast<size_t>(enc_dh / 2));
    rope_build_cache(max_enc, enc_dh, cfg_.enc_rope_theta, enc_rope_cos_.data(), enc_rope_sin_.data());

    const int32_t dec_rope_len = cache_len + 1;
    dec_rope_cos_.resize(static_cast<size_t>(dec_rope_len) * static_cast<size_t>(dec_dh / 2));
    dec_rope_sin_.resize(static_cast<size_t>(dec_rope_len) * static_cast<size_t>(dec_dh / 2));
    rope_build_cache(dec_rope_len, dec_dh, cfg_.dec_rope_theta, dec_rope_cos_.data(), dec_rope_sin_.data());

    // Encoder buffers
    mel_buf_.resize(static_cast<size_t>(max_mel_frames) * static_cast<size_t>(n_mels));
    mel_mask_buf_.resize(static_cast<size_t>(max_mel_frames));
    enc_mask_buf_.resize(static_cast<size_t>(max_enc));
    enc_x_buf_.resize(static_cast<size_t>(max_enc) * static_cast<size_t>(enc_d));
    enc_norm_buf_.resize(static_cast<size_t>(max_enc) * static_cast<size_t>(enc_d));

    // Overlay subsampler scratch with encoder layer temporary buffers to minimize dirty RSS:
    //   - Subsampler needs: fastconformer_subsampler_scratch_floats(max_mel, n_mels, subs_c)
    //   - FFN needs: gate [T, I] + up [T, I] = 2 * T * I
    //   - Attn needs: q [T, D] + k [T, D] + v [T, D] + out [T, D] = 4 * T * D
    //   - Conv needs: pw1 [T, 2D] + glu [T, D] + dw [T, D] = 4 * T * D
    //   - Bridge + CrossKV needs: bridge [T, dec_d] + tmp [T, dec_h * dec_dh]
    const size_t subs_floats = fastconformer_subsampler_scratch_floats(max_mel_frames, n_mels, subs_c);
    const size_t ffn_floats = static_cast<size_t>(max_enc) * static_cast<size_t>(enc_i) * 2u;
    const size_t attn_floats = static_cast<size_t>(max_enc) * static_cast<size_t>(enc_d) * 4u;
    const size_t bridge_floats = static_cast<size_t>(max_enc) *
        (static_cast<size_t>(dec_d) + static_cast<size_t>(dec_h) * static_cast<size_t>(dec_dh));
    const size_t shared_floats = std::max({subs_floats, ffn_floats, attn_floats, bridge_floats});
    enc_shared_arena_.resize(shared_floats);

    // Cross-attention precomputed K/V and decoder self-attention KV cache
    const size_t cross_elems = static_cast<size_t>(dec_l) * static_cast<size_t>(dec_h) *
                               static_cast<size_t>(max_enc) * static_cast<size_t>(dec_dh);
    cross_k_buf_.resize(cross_elems);
    cross_v_buf_.resize(cross_elems);

    const size_t self_elems = static_cast<size_t>(dec_l) * static_cast<size_t>(dec_kvh) *
                              static_cast<size_t>(cache_len) * static_cast<size_t>(dec_dh);
    self_k_buf_.resize(self_elems);
    self_v_buf_.resize(self_elems);

    // Decoder step buffers (supports prefill S <= kPromptBatchCap)
    dec_x_buf_.resize(static_cast<size_t>(kPromptBatchCap) * static_cast<size_t>(dec_d));
    dec_norm_buf_.resize(static_cast<size_t>(kPromptBatchCap) * static_cast<size_t>(dec_d));
    dec_q_buf_.resize(static_cast<size_t>(kPromptBatchCap) * static_cast<size_t>(dec_h * dec_dh));
    dec_k_buf_.resize(static_cast<size_t>(kPromptBatchCap) * static_cast<size_t>(dec_kvh * dec_dh));
    dec_v_buf_.resize(static_cast<size_t>(kPromptBatchCap) * static_cast<size_t>(dec_kvh * dec_dh));
    dec_attn_buf_.resize(static_cast<size_t>(kPromptBatchCap) * static_cast<size_t>(dec_h * dec_dh));
    dec_tmp_buf_.resize(static_cast<size_t>(kPromptBatchCap) * static_cast<size_t>(dec_d));
    dec_gate_buf_.resize(static_cast<size_t>(kPromptBatchCap) * static_cast<size_t>(dec_i));
    dec_up_buf_.resize(static_cast<size_t>(kPromptBatchCap) * static_cast<size_t>(dec_i));
    logits_buf_.resize(static_cast<size_t>(vocab));

    alloc_max_mel_frames_ = max_mel_frames;
    alloc_max_enc_frames_ = max_enc;
    update_peak_scratch();
}

void GlobalRunner::update_peak_scratch() noexcept {
    const uint64_t cur =
        kbin_.heap_weight_bytes() +
        vec_bytes(enc_rope_cos_) + vec_bytes(enc_rope_sin_) +
        vec_bytes(dec_rope_cos_) + vec_bytes(dec_rope_sin_) +
        vec_bytes(mel_buf_) + vec_bytes(mel_mask_buf_) + vec_bytes(enc_mask_buf_) +
        vec_bytes(enc_x_buf_) + vec_bytes(enc_norm_buf_) + vec_bytes(enc_shared_arena_) +
        vec_bytes(cross_k_buf_) + vec_bytes(cross_v_buf_) +
        vec_bytes(self_k_buf_) + vec_bytes(self_v_buf_) +
        vec_bytes(dec_x_buf_) + vec_bytes(dec_norm_buf_) +
        vec_bytes(dec_q_buf_) + vec_bytes(dec_k_buf_) + vec_bytes(dec_v_buf_) +
        vec_bytes(dec_attn_buf_) + vec_bytes(dec_tmp_buf_) +
        vec_bytes(dec_gate_buf_) + vec_bytes(dec_up_buf_) + vec_bytes(logits_buf_);
    scratch_heap_bytes_ = cur;
    if (cur > peak_scratch_bytes_) {
        peak_scratch_bytes_ = cur;
    }
}

void GlobalRunner::memory_stats(kirinki_memory_stats_t& out) const noexcept {
    out.mapped_weight_bytes = kbin_.mapped_weight_bytes();
    out.scratch_heap_bytes = scratch_heap_bytes_;
    out.peak_scratch_bytes = peak_scratch_bytes_;
}

/* ========================================================================== */
/* Single Acoustic Window Decode                                              */
/* ========================================================================== */

kirinki_status_t GlobalRunner::decode_window(
    const float* pcm_samples,
    size_t num_samples,
    kirinki_language_t language,
    kirinki_mode_t mode,
    bool force_5s_window,
    std::string& out_text,
    std::vector<int32_t>& out_ids,
    double& out_mel_ms,
    double& out_enc_ms,
    double& out_dec_ms,
    std::string* err
) {
    out_text.clear();
    out_ids.clear();
    out_mel_ms = 0.0;
    out_enc_ms = 0.0;
    out_dec_ms = 0.0;

    if (num_samples == 0 || pcm_samples == nullptr) {
        return KIRINKI_OK;
    }

    ThreadPool::ScopedPerfAffinity perf_scope(pool_.get());

    const int32_t n_mels = static_cast<int32_t>(cfg_.enc_num_mel_bins);
    const int32_t enc_d = static_cast<int32_t>(cfg_.enc_hidden_size);
    const int32_t enc_h = static_cast<int32_t>(cfg_.enc_num_heads);
    const int32_t enc_dh = enc_d / enc_h;
    const int32_t enc_i = static_cast<int32_t>(cfg_.enc_intermediate_size);
    const int32_t conv_k = static_cast<int32_t>(cfg_.enc_conv_kernel_size);
    const float enc_eps = cfg_.enc_rms_norm_eps;
    const float enc_ffn_scale = cfg_.enc_ffn_residual_scale;
    const float enc_attn_scale = 1.0f / std::sqrt(static_cast<float>(enc_dh));

    const int32_t dec_l = static_cast<int32_t>(cfg_.dec_num_layers);
    const int32_t dec_d = static_cast<int32_t>(cfg_.dec_hidden_size);
    const int32_t dec_h = static_cast<int32_t>(cfg_.dec_num_heads);
    const int32_t dec_kvh = static_cast<int32_t>(cfg_.dec_num_kv_heads);
    const int32_t dec_dh = static_cast<int32_t>(cfg_.dec_head_dim);
    const int32_t dec_i = static_cast<int32_t>(cfg_.dec_intermediate_size);
    const int32_t cache_len = static_cast<int32_t>(cfg_.dec_cache_len);
    const int32_t vocab = static_cast<int32_t>(cfg_.dec_vocab_size);
    const float dec_eps = cfg_.dec_rms_norm_eps;
    const float dec_attn_scale = 1.0f / std::sqrt(static_cast<float>(dec_dh));

    // ---- Stage 1: Slaney 128-mel extraction ----
    const auto t_mel0 = std::chrono::steady_clock::now();
    const int32_t max_mel = force_5s_window ? kMelFrames5s : kMelFrames15s;
    allocate_workspace(max_mel);

    int32_t feat_len = 0;
    const int32_t t_mel_written = mel_.extract_into(
        pcm_samples,
        num_samples,
        mel_buf_.data(),
        max_mel,
        &feat_len
    );
    const int32_t tm_run = std::min(t_mel_written, max_mel);
    const int32_t valid_mel = std::min(feat_len, tm_run);
    out_mel_ms = now_ms_since(t_mel0);

    if (tm_run <= 0 || valid_mel <= 0) {
        return KIRINKI_OK;
    }

    // Build mel frame mask (1 for [0..valid_mel), 0 for [valid_mel..tm_run))
    for (int32_t t = 0; t < tm_run; ++t) {
        mel_mask_buf_[static_cast<size_t>(t)] = (t < valid_mel) ? 1.0f : 0.0f;
    }

    // ---- Stage 2: 5-Conv2d Subsampler + 24L FastConformer Encoder + Bridge + Cross-KV ----
    const auto t_enc0 = std::chrono::steady_clock::now();
    const int32_t T = subsampler_out_frames(tm_run);
    if (T <= 0 || T > alloc_max_enc_frames_) {
        if (err) *err = "Encoder frame count out of workspace bounds";
        return KIRINKI_ERR_INTERNAL;
    }

    fastconformer_subsampler(
        mel_buf_.data(),
        mel_mask_buf_.data(),
        subs_w_,
        tm_run,
        n_mels,
        enc_x_buf_.data(),
        enc_mask_buf_.data(),
        enc_shared_arena_.data(),
        pool_.get(),
        isa_flags_
    );

    float* const x = enc_x_buf_.data();
    float* const x_norm = enc_norm_buf_.data();
    float* const arena = enc_shared_arena_.data();
    ThreadPool* const pool = pool_.get();
    const size_t td = static_cast<size_t>(T) * static_cast<size_t>(enc_d);
    const size_t ti = static_cast<size_t>(T) * static_cast<size_t>(enc_i);

    for (uint32_t li = 0; li < cfg_.enc_num_layers; ++li) {
        const auto& L = enc_layers_[li];

        // 1) Macaron FFN1 (0.5x residual)
        rms_norm(x, L.n_ffn1, x_norm, T, enc_d, enc_eps, true, pool);
        float* const gate = arena;
        float* const up = arena + ti;
        linear(x_norm, L.ffn1_gate_w, &L.ffn1_gate_b, gate, T, pool, isa_flags_);
        linear(x_norm, L.ffn1_up_w, &L.ffn1_up_b, up, T, pool, isa_flags_);
        swiglu(gate, up, gate, ti, pool);
        linear(gate, L.ffn1_down_w, &L.ffn1_down_b, x_norm, T, pool, isa_flags_);
        add_inplace(x, x_norm, td, enc_ffn_scale, pool);

        // 2) Multi-Head Self-Attention (QK-Norm + RoPE + Bidirectional SDPA)
        rms_norm(x, L.n_attn, x_norm, T, enc_d, enc_eps, true, pool);
        float* const q = arena;
        float* const k = arena + td;
        float* const v = arena + 2u * td;
        float* const attn_out = arena + 3u * td;
        linear(x_norm, L.attn_q_w, nullptr, q, T, pool, isa_flags_);
        linear(x_norm, L.attn_k_w, nullptr, k, T, pool, isa_flags_);
        linear(x_norm, L.attn_v_w, nullptr, v, T, pool, isa_flags_);
        rms_norm_heads_inplace(q, L.attn_qn, T, enc_h, enc_dh, enc_eps, true, pool);
        rms_norm_heads_inplace(k, L.attn_kn, T, enc_h, enc_dh, enc_eps, true, pool);
        rope_apply_inplace(q, T, enc_h, enc_dh, 0, enc_rope_cos_.data(), enc_rope_sin_.data(), pool);
        rope_apply_inplace(k, T, enc_h, enc_dh, 0, enc_rope_cos_.data(), enc_rope_sin_.data(), pool);
        sdpa_bidirectional(
            q, k, v,
            enc_mask_buf_.data(),
            attn_out,
            T, T,
            enc_h, enc_h, enc_dh,
            enc_attn_scale,
            pool
        );
        linear(attn_out, L.attn_o_w, &L.attn_o_b, x_norm, T, pool, isa_flags_);
        add_inplace(x, x_norm, td, 1.0f, pool);

        // 3) Conformer Convolution Module (pw1 -> GLU*mask -> dw(k=9)+SiLU -> pw2)
        rms_norm(x, L.n_conv, x_norm, T, enc_d, enc_eps, true, pool);
        float* const conv_2d = arena;
        float* const conv_d1 = arena + 2u * td;
        float* const conv_d2 = arena + 3u * td;
        linear(x_norm, L.conv_pw1_w, &L.conv_pw1_b, conv_2d, T, pool, isa_flags_);
        glu_masked_time_major(conv_2d, enc_mask_buf_.data(), conv_d1, T, enc_d, pool);
        conv1d_depthwise_time_major(
            conv_d1, L.conv_dw_w, &L.conv_dw_b, conv_d2,
            T, enc_d, conv_k, /*apply_silu=*/true, pool
        );
        linear(conv_d2, L.conv_pw2_w, &L.conv_pw2_b, x_norm, T, pool, isa_flags_);
        add_inplace(x, x_norm, td, 1.0f, pool);

        // 4) Macaron FFN2 (0.5x residual)
        rms_norm(x, L.n_ffn2, x_norm, T, enc_d, enc_eps, true, pool);
        linear(x_norm, L.ffn2_gate_w, &L.ffn2_gate_b, gate, T, pool, isa_flags_);
        linear(x_norm, L.ffn2_up_w, &L.ffn2_up_b, up, T, pool, isa_flags_);
        swiglu(gate, up, gate, ti, pool);
        linear(gate, L.ffn2_down_w, &L.ffn2_down_b, x_norm, T, pool, isa_flags_);
        add_inplace(x, x_norm, td, enc_ffn_scale, pool);
    }

    // Encoder final RMSNorm
    rms_norm(x, enc_norm_w_, x_norm, T, enc_d, enc_eps, true, pool);

    // Bridge [T, 768] -> [T, 1024] + precompute cross-attention K/V for all 4 decoder layers
    float* const bridge_out = arena;
    float* const xkv_tmp = arena + static_cast<size_t>(T) * static_cast<size_t>(dec_d);
    linear(x_norm, dec_bridge_w_, nullptr, bridge_out, T, pool, isa_flags_);

    const size_t layer_cross_stride =
        static_cast<size_t>(dec_h) * static_cast<size_t>(T) * static_cast<size_t>(dec_dh);
    for (int32_t l = 0; l < dec_l; ++l) {
        const auto& DL = dec_layers_[static_cast<size_t>(l)];
        float* const ck_dst = cross_k_buf_.data() + static_cast<size_t>(l) * layer_cross_stride;
        float* const cv_dst = cross_v_buf_.data() + static_cast<size_t>(l) * layer_cross_stride;

        linear(bridge_out, DL.ca_k_w, nullptr, xkv_tmp, T, pool, isa_flags_);
        rms_norm_heads_inplace(xkv_tmp, DL.ca_kn, T, dec_h, dec_dh, dec_eps, true, pool);
        transpose_thd_to_htd(xkv_tmp, ck_dst, T, dec_h, dec_dh, pool);

        linear(bridge_out, DL.ca_v_w, nullptr, xkv_tmp, T, pool, isa_flags_);
        transpose_thd_to_htd(xkv_tmp, cv_dst, T, dec_h, dec_dh, pool);
    }
    out_enc_ms = now_ms_since(t_enc0);

    // ---- Stage 3: 4L GQA Autoregressive Greedy Decoder ----
    const auto t_dec0 = std::chrono::steady_clock::now();
    const size_t layer_self_stride =
        static_cast<size_t>(dec_kvh) * static_cast<size_t>(cache_len) * static_cast<size_t>(dec_dh);

    auto run_decoder_steps = [&](const int32_t* ids, int32_t S, int32_t start_pos) -> int32_t {
        if (S == 1) {
            embedding_lookup_f32(dec_embed_w_, ids[0], dec_x_buf_.data(), isa_flags_);
        } else {
            embedding_lookup_batch_f32(dec_embed_w_, ids, S, dec_x_buf_.data(), isa_flags_);
        }

        const size_t sd = static_cast<size_t>(S) * static_cast<size_t>(dec_d);
        const size_t si = static_cast<size_t>(S) * static_cast<size_t>(dec_i);

        for (int32_t l = 0; l < dec_l; ++l) {
            const auto& DL = dec_layers_[static_cast<size_t>(l)];
            float* const sk = self_k_buf_.data() + static_cast<size_t>(l) * layer_self_stride;
            float* const sv = self_v_buf_.data() + static_cast<size_t>(l) * layer_self_stride;
            const float* const ck = cross_k_buf_.data() + static_cast<size_t>(l) * layer_cross_stride;
            const float* const cv = cross_v_buf_.data() + static_cast<size_t>(l) * layer_cross_stride;

            // 1) Causal GQA Self-Attention (8Q / 4KV) + QK-Norm + RoPE
            rms_norm(dec_x_buf_.data(), DL.n_sa, dec_norm_buf_.data(), S, dec_d, dec_eps, true);
            linear(dec_norm_buf_.data(), DL.sa_q_w, nullptr, dec_q_buf_.data(), S, pool_.get(), isa_flags_);
            linear(dec_norm_buf_.data(), DL.sa_k_w, nullptr, dec_k_buf_.data(), S, pool_.get(), isa_flags_);
            linear(dec_norm_buf_.data(), DL.sa_v_w, nullptr, dec_v_buf_.data(), S, pool_.get(), isa_flags_);
            rms_norm_heads_inplace(dec_q_buf_.data(), DL.sa_qn, S, dec_h, dec_dh, dec_eps, true);
            rms_norm_heads_inplace(dec_k_buf_.data(), DL.sa_kn, S, dec_kvh, dec_dh, dec_eps, true);
            rope_apply_inplace(
                dec_q_buf_.data(), S, dec_h, dec_dh, start_pos,
                dec_rope_cos_.data(), dec_rope_sin_.data()
            );
            rope_apply_inplace(
                dec_k_buf_.data(), S, dec_kvh, dec_dh, start_pos,
                dec_rope_cos_.data(), dec_rope_sin_.data()
            );
            sdpa_causal_kv_cache(
                dec_q_buf_.data(), dec_k_buf_.data(), dec_v_buf_.data(),
                sk, sv,
                dec_attn_buf_.data(),
                S, start_pos, cache_len,
                dec_h, dec_kvh, dec_dh,
                dec_attn_scale,
                pool_.get()
            );
            linear(dec_attn_buf_.data(), DL.sa_o_w, nullptr, dec_tmp_buf_.data(), S, pool_.get(), isa_flags_);
            add_inplace(dec_x_buf_.data(), dec_tmp_buf_.data(), sd, 1.0f);

            // 2) Cross-Attention (8Q / 8KV, precomputed K/V)
            rms_norm(dec_x_buf_.data(), DL.n_ca, dec_norm_buf_.data(), S, dec_d, dec_eps, true);
            linear(dec_norm_buf_.data(), DL.ca_q_w, nullptr, dec_q_buf_.data(), S, pool_.get(), isa_flags_);
            rms_norm_heads_inplace(dec_q_buf_.data(), DL.ca_qn, S, dec_h, dec_dh, dec_eps, true);
            sdpa_cross_precomputed(
                dec_q_buf_.data(), ck, cv,
                enc_mask_buf_.data(),
                dec_attn_buf_.data(),
                S, T,
                dec_h, dec_dh,
                dec_attn_scale,
                pool_.get()
            );
            linear(dec_attn_buf_.data(), DL.ca_o_w, nullptr, dec_tmp_buf_.data(), S, pool_.get(), isa_flags_);
            add_inplace(dec_x_buf_.data(), dec_tmp_buf_.data(), sd, 1.0f);

            // 3) SwiGLU MLP (no bias, residual scale 1.0)
            rms_norm(dec_x_buf_.data(), DL.n_mlp, dec_norm_buf_.data(), S, dec_d, dec_eps, true);
            linear(dec_norm_buf_.data(), DL.mlp_gate_w, nullptr, dec_gate_buf_.data(), S, pool_.get(), isa_flags_);
            linear(dec_norm_buf_.data(), DL.mlp_up_w, nullptr, dec_up_buf_.data(), S, pool_.get(), isa_flags_);
            swiglu(dec_gate_buf_.data(), dec_up_buf_.data(), dec_gate_buf_.data(), si);
            linear(dec_gate_buf_.data(), DL.mlp_down_w, nullptr, dec_tmp_buf_.data(), S, pool_.get(), isa_flags_);
            add_inplace(dec_x_buf_.data(), dec_tmp_buf_.data(), sd, 1.0f);
        }

        // Final norm + tied LM head only on the last token of the step
        const float* last_x = dec_x_buf_.data() + static_cast<size_t>(S - 1) * static_cast<size_t>(dec_d);
        rms_norm(last_x, dec_norm_w_, dec_norm_buf_.data(), 1, dec_d, dec_eps, true);
        linear(dec_norm_buf_.data(), dec_lm_head_w_, nullptr, logits_buf_.data(), 1, pool_.get(), isa_flags_);
        return static_cast<int32_t>(argmax_f32(logits_buf_.data(), static_cast<size_t>(vocab)));
    };

    const auto prompt = make_prompt_ids(cfg_, language, mode);
    const int32_t prompt_len = static_cast<int32_t>(prompt.size());
    const int32_t eos_id = static_cast<int32_t>(cfg_.eos_id);

    // Batched prompt prefill (exact match to single-token loop, avoids 5 wasted LM-head GEMVs)
    int32_t next_tok = run_decoder_steps(prompt.data(), prompt_len, 0);
    int32_t pos = prompt_len;

    while (next_tok != eos_id && pos < cache_len) {
        out_ids.push_back(next_tok);
        if (detect_repeat_loop(out_ids)) break;
        next_tok = run_decoder_steps(&next_tok, 1, pos);
        ++pos;
    }

    out_text = tokenizer_.decode(out_ids);
    out_dec_ms = now_ms_since(t_dec0);
    update_peak_scratch();
    return KIRINKI_OK;
}

/* ========================================================================== */
/* Public Transcription Entry Points                                          */
/* ========================================================================== */

kirinki_status_t GlobalRunner::transcribe_chunk(
    const float* pcm_samples,
    size_t num_samples,
    kirinki_language_t language,
    kirinki_mode_t mode,
    bool force_5s_window,
    bool return_token_ids,
    GlobalRunResult& out,
    std::string* err
) {
    out = GlobalRunResult{};
    out.resolved_language = language;
    out.mode = mode;
    out.audio_duration_sec = static_cast<double>(num_samples) / static_cast<double>(KIRINKI_SAMPLE_RATE);

    if (num_samples == 0 || pcm_samples == nullptr) {
        return KIRINKI_OK;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> chunk_ids;
    kirinki_status_t st = decode_window(
        pcm_samples,
        num_samples,
        language,
        mode,
        force_5s_window,
        out.text,
        chunk_ids,
        out.timings.mel_ms,
        out.timings.encoder_ms,
        out.timings.decoder_ms,
        err
    );
    if (st != KIRINKI_OK) return st;

    out.num_chunks = 1;
    out.timings.total_ms = now_ms_since(t0);
    if (return_token_ids) {
        out.token_ids = std::move(chunk_ids);
    }
    return KIRINKI_OK;
}

kirinki_status_t GlobalRunner::transcribe(
    const float* pcm_samples,
    size_t num_samples,
    const kirinki_global_options_t& options,
    GlobalRunResult& out,
    std::string* err
) {
    out = GlobalRunResult{};
    out.resolved_language = options.language;
    out.mode = options.mode;
    out.audio_duration_sec = static_cast<double>(num_samples) / static_cast<double>(KIRINKI_SAMPLE_RATE);

    if (num_samples == 0 || pcm_samples == nullptr) {
        return KIRINKI_OK;
    }

    ThreadPool::ScopedPerfAffinity perf_scope(pool_.get());

    const bool is_keyboard = (profile_ == KIRINKI_PROFILE_KEYBOARD_RESIDENT_5S);
    const double window_sec = is_keyboard ? 5.0 : 15.0;
    const double overlap_sec = is_keyboard ? 1.0 : 2.0;
    const auto chunks = slice_chunk_ranges(num_samples, window_sec, overlap_sec);

    const auto t0 = std::chrono::steady_clock::now();
    std::string acc;
    kirinki_language_t locked_lang = options.language;
    std::vector<int32_t> chunk_ids;

    for (size_t idx = 0; idx < chunks.size(); ++idx) {
        const size_t start = chunks[idx].first;
        const size_t end = chunks[idx].second;
        std::string chunk_text;
        double m_ms = 0.0, e_ms = 0.0, d_ms = 0.0;
        chunk_ids.clear();

        kirinki_status_t st = decode_window(
            pcm_samples + start,
            end - start,
            locked_lang,
            options.mode,
            is_keyboard,
            chunk_text,
            chunk_ids,
            m_ms,
            e_ms,
            d_ms,
            err
        );
        if (st != KIRINKI_OK) return st;

        out.timings.mel_ms += m_ms;
        out.timings.encoder_ms += e_ms;
        out.timings.decoder_ms += d_ms;
        if (options.return_token_ids != 0u) {
            out.token_ids.insert(out.token_ids.end(), chunk_ids.begin(), chunk_ids.end());
        }

        // Chunk-1 language lock on multi-chunk utterances when language == AUTO
        if (idx == 0u && locked_lang == KIRINKI_LANG_AUTO && chunks.size() > 1u) {
            kirinki_language_t detected = KIRINKI_LANG_AUTO;
            if (options.lid_callback != nullptr) {
                detected = options.lid_callback(chunk_text.c_str(), options.lid_user_data);
            } else {
                detected = OverlapStitcher::detect_core12_language(chunk_text);
            }
            if (detected > KIRINKI_LANG_AUTO && detected <= KIRINKI_LANG_VI) {
                locked_lang = detected;
            }
        }

        acc = OverlapStitcher::merge(acc, chunk_text, locked_lang);
    }

    out.text = std::move(acc);
    out.resolved_language = locked_lang;
    out.num_chunks = static_cast<int32_t>(chunks.size());
    out.timings.total_ms = now_ms_since(t0);
    return KIRINKI_OK;
}

}  // namespace kirinki
