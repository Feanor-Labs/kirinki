/*
 * en110m_runner.cpp — Kirinki-110M (17L FastConformer-TDT + 1L 640d LSTM + Lean Joint)
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "en110m_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "lut_gemm.h"
#include "offline_itn.h"

namespace kirinki {

namespace {

inline double now_ms_since(std::chrono::steady_clock::time_point t0) noexcept {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

std::string asr_layer_name(uint32_t i, const char* suffix) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "asr.enc.layers.%u%s", i, suffix);
    return std::string(buf);
}

template <typename T>
uint64_t vec_bytes(const std::vector<T>& v) noexcept {
    return static_cast<uint64_t>(v.capacity()) * sizeof(T);
}

}  // namespace

/* ========================================================================== */
/* Static Utility                                                             */
/* ========================================================================== */

std::vector<size_t> En110mRunner::compute_chunk_starts(
    size_t num_samples,
    size_t max_audio_samples,
    size_t chunk_step_samples
) {
    std::vector<size_t> starts;
    if (num_samples == 0 || max_audio_samples == 0) return starts;
    const size_t step = std::max<size_t>(1u, chunk_step_samples);
    size_t pos = 0;
    while (pos < num_samples) {
        starts.push_back(pos);
        if (pos + max_audio_samples >= num_samples) break;
        pos += step;
    }
    return starts;
}

/* ========================================================================== */
/* Initialization & Weight Binding                                            */
/* ========================================================================== */

kirinki_status_t En110mRunner::init(
    KbinFile&& kbin,
    const kirinki_config_t& config,
    std::string* err
) {
    if (!kbin.is_open()) {
        if (err) *err = "KbinFile is not open";
        return KIRINKI_ERR_INVALID_ARG;
    }
    const uint32_t kind = kbin.model_kind();
    if (kind != KBIN_MODEL_KIRINKI_110M && kind != KBIN_MODEL_KIRINKI_110M_EDIT_BUNDLE) {
        if (err) *err = "Expected Kirinki-110M or 110M+Edit bundle .kbin container";
        return KIRINKI_ERR_MODEL_MISMATCH;
    }

    kbin_ = std::move(kbin);
    const uint32_t resolved_isa = active_isa_flags(config.isa_override_mask);
    isa_flags_ = (resolved_isa == KIRINKI_ISA_SCALAR && config.isa_override_mask != 0u)
        ? static_cast<uint32_t>(KIRINKI_ISA_FORCE_SCALAR)
        : resolved_isa;
    default_apply_itn_ = (config.apply_itn != 0u);
    editor_loaded_ = false;

    kirinki_status_t st = kbin_.read_110m_config(cfg_, err);
    if (st != KIRINKI_OK) {
        return st;
    }
    if (cfg_.sample_rate == 0u || cfg_.max_audio_samples == 0u ||
        cfg_.enc_d_model == 0u || cfg_.enc_num_heads == 0u ||
        (cfg_.enc_d_model % cfg_.enc_num_heads) != 0u ||
        cfg_.dec_pred_hidden == 0u || cfg_.joint_hidden == 0u ||
        cfg_.vocab_size == 0u || cfg_.num_tdt_durations == 0u || cfg_.num_tdt_durations > 8u) {
        if (err) *err = "Invalid asr.config dimensions";
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    // Load SentencePiece vocabulary (1,024 pieces)
    auto vocab_asset = kbin_.find_asset("asr.vocab");
    if (!vocab_asset.has_value()) {
        vocab_asset = kbin_.find_asset_by_kind(KBIN_ASSET_SP_VOCAB);
    }
    if (!vocab_asset.has_value() || !vocab_asset->valid()) {
        if (err) *err = "Missing asr.vocab asset in Kirinki-110M .kbin";
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    if (!tokenizer_.init_from_kbin_asset(vocab_asset->data, static_cast<size_t>(vocab_asset->bytes), err)) {
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    // Load Mel frontend (80-mel Slaney with reflect padding + embedded filterbank)
    auto mel_asset = kbin_.find_asset("asr.mel");
    if (!mel_asset.has_value()) {
        mel_asset = kbin_.find_asset_by_kind(KBIN_ASSET_MEL_FRONTEND);
    }
    if (mel_asset.has_value() && mel_asset->valid()) {
        st = mel_.init_from_asset(*mel_asset, err);
        if (st != KIRINKI_OK) return st;
    } else {
        st = mel_.init(MelFrontend::config_110m_80(), nullptr, nullptr, err);
        if (st != KIRINKI_OK) return st;
    }

    st = bind_weights(err);
    if (st != KIRINKI_OK) return st;

    const int32_t resolved_threads =
        default_threads_for_workload(config.num_threads, WorkloadProfile::kEn110mAsr);
    pool_ = std::make_unique<ThreadPool>(resolved_threads, config.big_core_affinity != 0u);
    allocate_workspace();

    // Optionally bind embedded Kirinki-Edit-14M (shares mmap & thread pool!)
    if (config.load_edit_model != 0u &&
        ((kbin_.header().flags & KBIN_FLAG_HAS_EDIT_14M) != 0u ||
         kbin_.find_asset("edit.config").has_value())) {
        kirinki_status_t est = editor_.init_borrowed(&kbin_, pool_.get(), config, err);
        if (est != KIRINKI_OK) {
            return est;
        }
        editor_loaded_ = true;
    }

    update_peak_scratch();
    return KIRINKI_OK;
}

kirinki_status_t En110mRunner::bind_weights(std::string* err) {
    auto req = [&](std::string_view name, TensorView& tv) -> bool {
        return kbin_.require_tensor(name, tv, err) == KIRINKI_OK;
    };

    subs_w_.activation = SubsamplerAct::ReLU;
    subs_w_.mask_after_all_conv = false;
    if (!req("asr.enc.subs.c0.weight", subs_w_.c0_w) ||
        !req("asr.enc.subs.c0.bias", subs_w_.c0_b) ||
        !req("asr.enc.subs.dw1.weight", subs_w_.dw1_w) ||
        !req("asr.enc.subs.dw1.bias", subs_w_.dw1_b) ||
        !req("asr.enc.subs.pw1.weight", subs_w_.pw1_w) ||
        !req("asr.enc.subs.pw1.bias", subs_w_.pw1_b) ||
        !req("asr.enc.subs.dw2.weight", subs_w_.dw2_w) ||
        !req("asr.enc.subs.dw2.bias", subs_w_.dw2_b) ||
        !req("asr.enc.subs.pw2.weight", subs_w_.pw2_w) ||
        !req("asr.enc.subs.pw2.bias", subs_w_.pw2_b) ||
        !req("asr.enc.subs.out.weight", subs_w_.out_w) ||
        !req("asr.enc.subs.out.bias", subs_w_.out_b)) {
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    enc_layers_.resize(cfg_.enc_num_layers);
    for (uint32_t i = 0; i < cfg_.enc_num_layers; ++i) {
        auto& L = enc_layers_[i];
        if (!req(asr_layer_name(i, ".norm_ffn1.weight"), L.norm_ffn1_w) ||
            !req(asr_layer_name(i, ".norm_ffn1.bias"), L.norm_ffn1_b) ||
            !req(asr_layer_name(i, ".ffn1.linear1.weight"), L.ffn1_l1_w) ||
            !req(asr_layer_name(i, ".ffn1.linear1.bias"), L.ffn1_l1_b) ||
            !req(asr_layer_name(i, ".ffn1.linear2.weight"), L.ffn1_l2_w) ||
            !req(asr_layer_name(i, ".ffn1.linear2.bias"), L.ffn1_l2_b) ||
            !req(asr_layer_name(i, ".norm_self_att.weight"), L.norm_self_att_w) ||
            !req(asr_layer_name(i, ".norm_self_att.bias"), L.norm_self_att_b) ||
            !req(asr_layer_name(i, ".self_attn.q.weight"), L.attn_q_w) ||
            !req(asr_layer_name(i, ".self_attn.q.bias"), L.attn_q_b) ||
            !req(asr_layer_name(i, ".self_attn.k.weight"), L.attn_k_w) ||
            !req(asr_layer_name(i, ".self_attn.k.bias"), L.attn_k_b) ||
            !req(asr_layer_name(i, ".self_attn.v.weight"), L.attn_v_w) ||
            !req(asr_layer_name(i, ".self_attn.v.bias"), L.attn_v_b) ||
            !req(asr_layer_name(i, ".self_attn.o.weight"), L.attn_o_w) ||
            !req(asr_layer_name(i, ".self_attn.o.bias"), L.attn_o_b) ||
            !req(asr_layer_name(i, ".self_attn.pos_proj"), L.pos_proj) ||
            !req(asr_layer_name(i, ".self_attn.pos_bias_u"), L.pos_bias_u) ||
            !req(asr_layer_name(i, ".self_attn.pos_bias_v"), L.pos_bias_v) ||
            !req(asr_layer_name(i, ".norm_conv.weight"), L.norm_conv_w) ||
            !req(asr_layer_name(i, ".norm_conv.bias"), L.norm_conv_b) ||
            !req(asr_layer_name(i, ".conv.pw1.weight"), L.conv_pw1_w) ||
            !req(asr_layer_name(i, ".conv.pw1.bias"), L.conv_pw1_b) ||
            !req(asr_layer_name(i, ".conv.dw.weight"), L.conv_dw_w) ||
            !req(asr_layer_name(i, ".conv.dw.bias"), L.conv_dw_b) ||
            !req(asr_layer_name(i, ".conv.pw2.weight"), L.conv_pw2_w) ||
            !req(asr_layer_name(i, ".conv.pw2.bias"), L.conv_pw2_b) ||
            !req(asr_layer_name(i, ".norm_ffn2.weight"), L.norm_ffn2_w) ||
            !req(asr_layer_name(i, ".norm_ffn2.bias"), L.norm_ffn2_b) ||
            !req(asr_layer_name(i, ".ffn2.linear1.weight"), L.ffn2_l1_w) ||
            !req(asr_layer_name(i, ".ffn2.linear1.bias"), L.ffn2_l1_b) ||
            !req(asr_layer_name(i, ".ffn2.linear2.weight"), L.ffn2_l2_w) ||
            !req(asr_layer_name(i, ".ffn2.linear2.bias"), L.ffn2_l2_b) ||
            !req(asr_layer_name(i, ".norm_out.weight"), L.norm_out_w) ||
            !req(asr_layer_name(i, ".norm_out.bias"), L.norm_out_b)) {
            return KIRINKI_ERR_INVALID_FORMAT;
        }
    }

    if (!req("asr.dec.embed.weight", dec_embed_w_) ||
        !req("asr.dec.lstm.weight_ih", dec_lstm_w_ih_) ||
        !req("asr.dec.lstm.weight_hh", dec_lstm_w_hh_) ||
        !req("asr.dec.lstm.bias", dec_lstm_bias_) ||
        !req("asr.joint.enc.weight", joint_enc_w_) ||
        !req("asr.joint.enc.bias", joint_enc_b_) ||
        !req("asr.joint.pred.weight", joint_pred_w_) ||
        !req("asr.joint.pred.bias", joint_pred_b_) ||
        !req("asr.joint.out.weight", joint_out_w_) ||
        !req("asr.joint.out.bias", joint_out_b_)) {
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    return KIRINKI_OK;
}

void En110mRunner::allocate_workspace() {
    const int32_t hop = 160;
    max_mel_frames_ = static_cast<int32_t>(cfg_.max_audio_samples / static_cast<uint32_t>(hop) + 1u);
    max_enc_frames_ = subsampler_out_frames(max_mel_frames_);
    if (cfg_.enc_pos_proj_len > 0u) {
        const int32_t pos_max_t = static_cast<int32_t>((cfg_.enc_pos_proj_len + 1u) / 2u);
        if (max_enc_frames_ > pos_max_t) {
            max_enc_frames_ = pos_max_t;
        }
    }

    const int32_t n_mels = static_cast<int32_t>(cfg_.enc_feat_in);
    const int32_t d_model = static_cast<int32_t>(cfg_.enc_d_model);
    const int32_t ffn_dim = static_cast<int32_t>(cfg_.enc_ffn_dim);
    const int32_t subs_c = static_cast<int32_t>(cfg_.enc_subsampling_channels);
    const int32_t pred_h = static_cast<int32_t>(cfg_.dec_pred_hidden);
    const int32_t joint_h = static_cast<int32_t>(cfg_.joint_hidden);
    const int32_t joint_out_dim = static_cast<int32_t>(cfg_.vocab_size + 1u + cfg_.num_tdt_durations);

    mel_buf_.resize(static_cast<size_t>(max_mel_frames_) * static_cast<size_t>(n_mels));
    enc_mask_buf_.resize(static_cast<size_t>(max_enc_frames_));
    enc_x_buf_.resize(static_cast<size_t>(max_enc_frames_) * static_cast<size_t>(d_model));
    enc_norm_buf_.resize(static_cast<size_t>(max_enc_frames_) * static_cast<size_t>(d_model));

    // Overlaid arena: subsampler scratch vs encoder layer intermediates (FFN / RelPos MHA / Conv)
    const size_t subs_floats = fastconformer_subsampler_scratch_floats(max_mel_frames_, n_mels, subs_c);
    const size_t ffn_floats = static_cast<size_t>(max_enc_frames_) * static_cast<size_t>(ffn_dim);
    const size_t mha_floats = static_cast<size_t>(max_enc_frames_) * static_cast<size_t>(d_model) * 4u;
    enc_shared_arena_.resize(std::max({subs_floats, ffn_floats, mha_floats}));

    joint_enc_proj_.resize(static_cast<size_t>(max_enc_frames_) * static_cast<size_t>(joint_h));
    joint_pred_proj_.resize(static_cast<size_t>(joint_h));
    joint_hidden_.resize(static_cast<size_t>(joint_h));
    joint_logits_.resize(static_cast<size_t>(joint_out_dim));

    dec_emb_buf_.resize(static_cast<size_t>(pred_h));
    lstm_h_.resize(static_cast<size_t>(pred_h));
    lstm_c_.resize(static_cast<size_t>(pred_h));
    lstm_h_next_.resize(static_cast<size_t>(pred_h));
    lstm_c_next_.resize(static_cast<size_t>(pred_h));
    lstm_scratch_.resize(static_cast<size_t>(pred_h) * 4u);

    update_peak_scratch();
}

void En110mRunner::update_peak_scratch() noexcept {
    const uint64_t edit_cur = editor_loaded_ ? editor_.scratch_bytes() : 0u;
    const uint64_t cur =
        kbin_.heap_weight_bytes() +
        edit_cur +
        vec_bytes(mel_buf_) + vec_bytes(enc_mask_buf_) +
        vec_bytes(enc_x_buf_) + vec_bytes(enc_norm_buf_) + vec_bytes(enc_shared_arena_) +
        vec_bytes(joint_enc_proj_) + vec_bytes(joint_pred_proj_) +
        vec_bytes(joint_hidden_) + vec_bytes(joint_logits_) +
        vec_bytes(dec_emb_buf_) + vec_bytes(lstm_h_) + vec_bytes(lstm_c_) +
        vec_bytes(lstm_h_next_) + vec_bytes(lstm_c_next_) + vec_bytes(lstm_scratch_);
    scratch_heap_bytes_ = cur;
    if (cur > peak_scratch_bytes_) {
        peak_scratch_bytes_ = cur;
    }
}

void En110mRunner::memory_stats(kirinki_memory_stats_t& out) const noexcept {
    out.mapped_weight_bytes = kbin_.mapped_weight_bytes();
    out.scratch_heap_bytes = scratch_heap_bytes_;
    out.peak_scratch_bytes = peak_scratch_bytes_;
}

/* ========================================================================== */
/* Single 15s Window Decode                                                   */
/* ========================================================================== */

kirinki_status_t En110mRunner::decode_chunk(
    const float* pcm_samples,
    size_t num_samples,
    double chunk_start_sec,
    std::vector<std::pair<int32_t, double>>& out_tokens,
    double& out_mel_ms,
    double& out_enc_ms,
    double& out_dec_ms,
    std::string* err
) {
    out_tokens.clear();
    out_mel_ms = 0.0;
    out_enc_ms = 0.0;
    out_dec_ms = 0.0;

    const size_t n_audio = std::min(num_samples, static_cast<size_t>(cfg_.max_audio_samples));
    if (n_audio == 0) return KIRINKI_OK;

    ThreadPool::ScopedPerfAffinity perf_scope(pool_.get());

    const int32_t n_mels = static_cast<int32_t>(cfg_.enc_feat_in);
    const int32_t d_model = static_cast<int32_t>(cfg_.enc_d_model);
    const int32_t num_heads = static_cast<int32_t>(cfg_.enc_num_heads);
    const int32_t head_dim = d_model / num_heads;
    const int32_t ffn_dim = static_cast<int32_t>(cfg_.enc_ffn_dim);
    const int32_t conv_k = static_cast<int32_t>(cfg_.enc_conv_kernel_size);
    const float ln_eps = cfg_.enc_layer_norm_eps;
    const float ffn_scale = cfg_.enc_ffn_residual_scale;

    // ---- Stage 1: 80-mel Slaney STFT (reflect-padded) ----
    const auto t_mel0 = std::chrono::steady_clock::now();
    int32_t feat_len = 0;
    const int32_t t_mel_written = mel_.extract_into(
        pcm_samples,
        n_audio,
        mel_buf_.data(),
        max_mel_frames_,
        &feat_len
    );
    const int32_t tm_run = std::min(t_mel_written, max_mel_frames_);
    const int32_t valid_mel = std::min(feat_len, tm_run);
    out_mel_ms = now_ms_since(t_mel0);

    if (tm_run <= 0 || valid_mel <= 0) {
        return KIRINKI_OK;
    }

    // ---- Stage 2: 5-Conv2d Subsampler (ReLU) + 17L FastConformer-110M ----
    const auto t_enc0 = std::chrono::steady_clock::now();
    const int32_t T = subsampler_out_frames(tm_run);
    const int32_t enc_len = std::min(subsampler_out_frames(valid_mel), T);
    if (T <= 0 || T > max_enc_frames_) {
        if (err) *err = "Kirinki-110M encoder frame count exceeds precomputed pos_proj table";
        return KIRINKI_ERR_INTERNAL;
    }

    for (int32_t t = 0; t < T; ++t) {
        enc_mask_buf_[static_cast<size_t>(t)] = (t < enc_len) ? 1.0f : 0.0f;
    }

    fastconformer_subsampler(
        mel_buf_.data(),
        nullptr,
        subs_w_,
        tm_run,
        n_mels,
        enc_x_buf_.data(),
        nullptr,
        enc_shared_arena_.data(),
        pool_.get(),
        isa_flags_
    );

    float* x = enc_x_buf_.data();
    float* x_norm = enc_norm_buf_.data();
    float* const arena = enc_shared_arena_.data();
    ThreadPool* const pool = pool_.get();
    const size_t td = static_cast<size_t>(T) * static_cast<size_t>(d_model);
    const size_t tf = static_cast<size_t>(T) * static_cast<size_t>(ffn_dim);

    for (uint32_t li = 0; li < cfg_.enc_num_layers; ++li) {
        const auto& L = enc_layers_[li];

        // 1) Macaron FFN1 (0.5x residual, SiLU)
        layer_norm(x, L.norm_ffn1_w, &L.norm_ffn1_b, x_norm, T, d_model, ln_eps, pool);
        linear(x_norm, L.ffn1_l1_w, &L.ffn1_l1_b, arena, T, pool, isa_flags_);
        silu_inplace(arena, tf, pool);
        linear(arena, L.ffn1_l2_w, &L.ffn1_l2_b, x_norm, T, pool, isa_flags_);
        add_inplace(x, x_norm, td, ffn_scale, pool);

        // 2) RelPos Multi-Head Self-Attention (precomputed pos_proj [8, 64, 375])
        layer_norm(x, L.norm_self_att_w, &L.norm_self_att_b, x_norm, T, d_model, ln_eps, pool);
        float* const q = arena;
        float* const k = arena + td;
        float* const v = arena + 2u * td;
        float* const attn_out = arena + 3u * td;
        linear(x_norm, L.attn_q_w, &L.attn_q_b, q, T, pool, isa_flags_);
        linear(x_norm, L.attn_k_w, &L.attn_k_b, k, T, pool, isa_flags_);
        linear(x_norm, L.attn_v_w, &L.attn_v_b, v, T, pool, isa_flags_);
        rel_pos_mha_110m(
            q, k, v,
            L.pos_bias_u, L.pos_bias_v, L.pos_proj,
            enc_mask_buf_.data(),
            attn_out,
            T, num_heads, head_dim,
            pool
        );
        linear(attn_out, L.attn_o_w, &L.attn_o_b, x_norm, T, pool, isa_flags_);
        add_inplace(x, x_norm, td, 1.0f, pool);

        // 3) Conformer ConvModule (pw1 -> GLU*mask -> dw(k=9, BN-folded)+SiLU -> pw2)
        layer_norm(x, L.norm_conv_w, &L.norm_conv_b, x_norm, T, d_model, ln_eps, pool);
        float* const conv_2d = arena;
        float* const conv_d1 = arena + 2u * td;
        float* const conv_d2 = arena + 3u * td;
        linear(x_norm, L.conv_pw1_w, &L.conv_pw1_b, conv_2d, T, pool, isa_flags_);
        glu_masked_time_major(conv_2d, enc_mask_buf_.data(), conv_d1, T, d_model, pool);
        conv1d_depthwise_time_major(
            conv_d1, L.conv_dw_w, &L.conv_dw_b, conv_d2,
            T, d_model, conv_k, /*apply_silu=*/true, pool
        );
        linear(conv_d2, L.conv_pw2_w, &L.conv_pw2_b, x_norm, T, pool, isa_flags_);
        add_inplace(x, x_norm, td, 1.0f, pool);

        // 4) Macaron FFN2 (0.5x residual, SiLU)
        layer_norm(x, L.norm_ffn2_w, &L.norm_ffn2_b, x_norm, T, d_model, ln_eps, pool);
        linear(x_norm, L.ffn2_l1_w, &L.ffn2_l1_b, arena, T, pool, isa_flags_);
        silu_inplace(arena, tf, pool);
        linear(arena, L.ffn2_l2_w, &L.ffn2_l2_b, x_norm, T, pool, isa_flags_);
        add_inplace(x, x_norm, td, ffn_scale, pool);

        // 5) Layer Output LayerNorm (pointer swap avoids per-layer memcpy)
        layer_norm(x, L.norm_out_w, &L.norm_out_b, x_norm, T, d_model, ln_eps, pool);
        std::swap(x, x_norm);
    }

    // Batch-project all valid encoder frames through joint.enc once
    linear(x, joint_enc_w_, &joint_enc_b_, joint_enc_proj_.data(), enc_len, pool, isa_flags_);
    out_enc_ms = now_ms_since(t_enc0);

    // ---- Stage 3: TDT Greedy Decode (1L 640d LSTM + Lean Joint) ----
    const auto t_dec0 = std::chrono::steady_clock::now();
    const int32_t joint_h = static_cast<int32_t>(cfg_.joint_hidden);
    const int32_t blank_id = static_cast<int32_t>(cfg_.blank_id);
    const size_t vocab_plus_blank = static_cast<size_t>(cfg_.vocab_size) + 1u;
    const size_t num_durs = static_cast<size_t>(cfg_.num_tdt_durations);
    const int32_t max_sym = static_cast<int32_t>(cfg_.max_symbols_per_step);
    const double frame_dur = static_cast<double>(cfg_.frame_duration_sec);

    std::fill(lstm_h_.begin(), lstm_h_.end(), 0.0f);
    std::fill(lstm_c_.begin(), lstm_c_.end(), 0.0f);

    // Initial blank_id prediction step: computes dec_step (h_next), while keeping h/c zeroed
    // until the first non-blank symbol is emitted (1:1 with Kirinki110MTranscriber.swift & en_110m.py).
    embedding_lookup_f32(dec_embed_w_, blank_id, dec_emb_buf_.data(), isa_flags_);
    lstm_step_ifgo(
        dec_emb_buf_.data(),
        lstm_h_.data(), lstm_c_.data(),
        dec_lstm_w_ih_, dec_lstm_w_hh_, dec_lstm_bias_,
        lstm_h_next_.data(), lstm_c_next_.data(),
        lstm_scratch_.data(),
        pool, isa_flags_
    );
    linear(lstm_h_next_.data(), joint_pred_w_, &joint_pred_b_, joint_pred_proj_.data(), 1, pool, isa_flags_);

    const float* const pred_p = joint_pred_proj_.data();
    float* const joint_hid = joint_hidden_.data();
    int32_t t = 0;
    int32_t emitted_at_t = 0;
    while (t < enc_len) {
        const float* enc_p = joint_enc_proj_.data() + static_cast<size_t>(t) * static_cast<size_t>(joint_h);
        for (int32_t j = 0; j < joint_h; ++j) {
            const float sum = enc_p[j] + pred_p[j];
            joint_hid[j] = (sum > 0.0f) ? sum : 0.0f;  // ReLU
        }
        linear(joint_hid, joint_out_w_, &joint_out_b_, joint_logits_.data(), 1, pool, isa_flags_);

        const int32_t tok = static_cast<int32_t>(argmax_f32(joint_logits_.data(), vocab_plus_blank));
        const size_t dur_idx = argmax_f32(joint_logits_.data() + vocab_plus_blank, num_durs);
        const int32_t dur = static_cast<int32_t>(cfg_.tdt_durations[dur_idx]);

        if (tok == blank_id) {
            t += std::max<int32_t>(1, dur);
            emitted_at_t = 0;
        } else {
            out_tokens.emplace_back(tok, chunk_start_sec + static_cast<double>(t) * frame_dur);
            embedding_lookup_f32(dec_embed_w_, tok, dec_emb_buf_.data(), isa_flags_);
            lstm_step_ifgo(
                dec_emb_buf_.data(),
                lstm_h_.data(), lstm_c_.data(),
                dec_lstm_w_ih_, dec_lstm_w_hh_, dec_lstm_bias_,
                lstm_h_next_.data(), lstm_c_next_.data(),
                lstm_scratch_.data(),
                pool, isa_flags_
            );
            lstm_h_.swap(lstm_h_next_);
            lstm_c_.swap(lstm_c_next_);
            linear(lstm_h_.data(), joint_pred_w_, &joint_pred_b_, joint_pred_proj_.data(), 1, pool, isa_flags_);

            if (dur > 0) {
                t += dur;
                emitted_at_t = 0;
            } else {
                ++emitted_at_t;
                if (emitted_at_t >= max_sym) {
                    ++t;
                    emitted_at_t = 0;
                }
            }
        }
    }

    out_dec_ms = now_ms_since(t_dec0);
    update_peak_scratch();
    return KIRINKI_OK;
}

/* ========================================================================== */
/* Public Transcription Entry Point                                           */
/* ========================================================================== */

kirinki_status_t En110mRunner::transcribe(
    const float* pcm_samples,
    size_t num_samples,
    const kirinki_110m_options_t& options,
    En110mRunResult& out,
    std::string* err
) {
    out = En110mRunResult{};
    out.mode = options.mode;
    out.audio_duration_sec = static_cast<double>(num_samples) / static_cast<double>(cfg_.sample_rate);

    if (num_samples == 0 || pcm_samples == nullptr) {
        return KIRINKI_OK;
    }

    ThreadPool::ScopedPerfAffinity perf_scope(pool_.get());

    const auto t0 = std::chrono::steady_clock::now();
    const size_t max_audio = static_cast<size_t>(cfg_.max_audio_samples);
    const size_t step_audio = static_cast<size_t>(cfg_.chunk_step_samples);
    const double sr = static_cast<double>(cfg_.sample_rate);

    std::vector<int32_t> all_tokens;
    int32_t num_chunks = 1;

    if (num_samples <= max_audio) {
        std::vector<std::pair<int32_t, double>> chunk_toks;
        double m_ms = 0.0, e_ms = 0.0, d_ms = 0.0;
        kirinki_status_t st = decode_chunk(
            pcm_samples, num_samples, 0.0, chunk_toks, m_ms, e_ms, d_ms, err
        );
        if (st != KIRINKI_OK) return st;
        out.timings.mel_ms += m_ms;
        out.timings.encoder_ms += e_ms;
        out.timings.decoder_ms += d_ms;
        all_tokens.reserve(chunk_toks.size());
        for (const auto& kv : chunk_toks) all_tokens.push_back(kv.first);
    } else {
        const auto starts = compute_chunk_starts(num_samples, max_audio, step_audio);
        num_chunks = static_cast<int32_t>(starts.size());
        const double overlap_sec = (max_audio > step_audio)
            ? static_cast<double>(max_audio - step_audio) / sr
            : 0.0;
        const double half_overlap = overlap_sec * 0.5;

        std::vector<std::pair<int32_t, double>> chunk_toks;
        for (size_t idx = 0; idx < starts.size(); ++idx) {
            const size_t start = starts[idx];
            const size_t end = std::min(start + max_audio, num_samples);
            const double c_start = static_cast<double>(start) / sr;
            const double c_end = static_cast<double>(end) / sr;

            double m_ms = 0.0, e_ms = 0.0, d_ms = 0.0;
            kirinki_status_t st = decode_chunk(
                pcm_samples + start, end - start, c_start, chunk_toks, m_ms, e_ms, d_ms, err
            );
            if (st != KIRINKI_OK) return st;

            out.timings.mel_ms += m_ms;
            out.timings.encoder_ms += e_ms;
            out.timings.decoder_ms += d_ms;

            const double lo = (idx > 0u) ? (c_start + half_overlap) : -1.0;
            const double hi = (idx + 1u < starts.size())
                ? (c_end - half_overlap)
                : std::numeric_limits<double>::infinity();
            for (const auto& kv : chunk_toks) {
                if (kv.second >= lo && kv.second < hi) {
                    all_tokens.push_back(kv.first);
                }
            }
        }
    }

    out.raw_text = tokenizer_.decode_collapse_ws(all_tokens);
    out.num_chunks = num_chunks;
    if (options.return_token_ids != 0u) {
        out.token_ids = std::move(all_tokens);
    }

    const bool do_itn = (options.apply_itn < 0) ? default_apply_itn_ : (options.apply_itn != 0);

    if (options.mode == KIRINKI_MODE_CLEAN && editor_loaded_ && !out.raw_text.empty()) {
        EditRunResult edit_res;
        kirinki_status_t est = editor_.run(
            out.raw_text,
            options.delete_threshold,
            do_itn,
            edit_res,
            err
        );
        if (est != KIRINKI_OK) return est;
        out.text = std::move(edit_res.text);
        out.timings.edit_ms = edit_res.edit_ms;
        out.timings.itn_ms = edit_res.itn_ms;
    } else if (do_itn && !out.raw_text.empty()) {
        const auto t_itn0 = std::chrono::steady_clock::now();
        out.text = format_offline_itn(out.raw_text);
        out.timings.itn_ms = now_ms_since(t_itn0);
    } else {
        out.text = out.raw_text;
    }

    out.timings.total_ms = now_ms_since(t0);
    update_peak_scratch();
    return KIRINKI_OK;
}

}  // namespace kirinki
