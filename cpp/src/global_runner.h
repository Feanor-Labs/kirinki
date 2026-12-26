/*
 * global_runner.h — Kirinki-Global (24L FastConformer + 4L GQA Decoder) Inference Engine
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_GLOBAL_RUNNER_H
#define KIRINKI_GLOBAL_RUNNER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kbin_format.h"
#include "kbin_loader.h"
#include "kirinki.h"
#include "mel_frontend.h"
#include "nn_ops.h"
#include "thread_pool.h"
#include "tokenizer.h"

namespace kirinki {

struct GlobalRunResult {
    std::string text;
    kirinki_language_t resolved_language = KIRINKI_LANG_AUTO;
    kirinki_mode_t mode = KIRINKI_MODE_CLEAN;
    double audio_duration_sec = 0.0;
    kirinki_timings_t timings{};
    int32_t num_chunks = 0;
    std::vector<int32_t> token_ids;
};

class GlobalRunner {
public:
    GlobalRunner() = default;
    ~GlobalRunner() = default;

    GlobalRunner(const GlobalRunner&) = delete;
    GlobalRunner& operator=(const GlobalRunner&) = delete;

    /** Initialize from an already-opened KbinFile (transfers ownership of `kbin`). */
    kirinki_status_t init(
        KbinFile&& kbin,
        const kirinki_config_t& config,
        std::string* err = nullptr
    );

    /** Transcribe full audio (auto-chunks according to profile, runs Chunk-1 LID + overlap stitch). */
    kirinki_status_t transcribe(
        const float* pcm_samples,
        size_t num_samples,
        const kirinki_global_options_t& options,
        GlobalRunResult& out,
        std::string* err = nullptr
    );

    /** Decode a single acoustic window without chunking or overlap stitching. */
    kirinki_status_t transcribe_chunk(
        const float* pcm_samples,
        size_t num_samples,
        kirinki_language_t language,
        kirinki_mode_t mode,
        bool force_5s_window,
        bool return_token_ids,
        GlobalRunResult& out,
        std::string* err = nullptr
    );

    void memory_stats(kirinki_memory_stats_t& out) const noexcept;

    /** Pure utility helpers (also exposed for unit testing). */
    static std::vector<int32_t> make_prompt_ids(
        const kbin_global_config_t& cfg,
        kirinki_language_t language,
        kirinki_mode_t mode
    );
    static bool detect_repeat_loop(const std::vector<int32_t>& ids) noexcept;
    static std::vector<std::pair<size_t, size_t>> slice_chunk_ranges(
        size_t num_samples,
        double window_sec,
        double overlap_sec
    );

private:
    struct EncLayerWeights {
        TensorView n_ffn1;
        TensorView ffn1_gate_w, ffn1_gate_b;
        TensorView ffn1_up_w, ffn1_up_b;
        TensorView ffn1_down_w, ffn1_down_b;

        TensorView n_attn;
        TensorView attn_q_w, attn_k_w, attn_v_w;
        TensorView attn_o_w, attn_o_b;
        TensorView attn_qn, attn_kn;

        TensorView n_conv;
        TensorView conv_pw1_w, conv_pw1_b;
        TensorView conv_dw_w, conv_dw_b;
        TensorView conv_pw2_w, conv_pw2_b;

        TensorView n_ffn2;
        TensorView ffn2_gate_w, ffn2_gate_b;
        TensorView ffn2_up_w, ffn2_up_b;
        TensorView ffn2_down_w, ffn2_down_b;
    };

    struct DecLayerWeights {
        TensorView n_sa;
        TensorView sa_q_w, sa_k_w, sa_v_w, sa_o_w;
        TensorView sa_qn, sa_kn;

        TensorView n_ca;
        TensorView ca_q_w, ca_k_w, ca_v_w, ca_o_w;
        TensorView ca_qn, ca_kn;

        TensorView n_mlp;
        TensorView mlp_gate_w, mlp_up_w, mlp_down_w;
    };

    kirinki_status_t bind_weights(std::string* err);
    void allocate_workspace(int32_t max_mel_frames);
    void update_peak_scratch() noexcept;

    kirinki_status_t decode_window(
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
    );

    KbinFile kbin_;
    kbin_global_config_t cfg_{};
    kirinki_profile_t profile_ = KIRINKI_PROFILE_MAIN_APP_15S;
    uint32_t isa_flags_ = 0;
    std::unique_ptr<ThreadPool> pool_;

    MelFrontend mel_;
    SentencePieceDecoder tokenizer_;

    // Weight views (all zero-copy pointers into kbin_ mmap)
    FastConformerSubsamplerWeights subs_w_{};
    std::vector<EncLayerWeights> enc_layers_;
    TensorView enc_norm_w_{};
    TensorView dec_bridge_w_{};
    TensorView dec_embed_w_{};
    TensorView dec_lm_head_w_{};
    TensorView dec_norm_w_{};
    std::vector<DecLayerWeights> dec_layers_;

    // Precomputed RoPE caches
    std::vector<float> enc_rope_cos_;
    std::vector<float> enc_rope_sin_;
    std::vector<float> dec_rope_cos_;
    std::vector<float> dec_rope_sin_;

    // Reusable pre-allocated scratchpad arena (minimizes dirty RSS)
    int32_t alloc_max_mel_frames_ = 0;
    int32_t alloc_max_enc_frames_ = 0;

    std::vector<float> mel_buf_;          // [max_mel, 128]
    std::vector<float> mel_mask_buf_;     // [max_mel]
    std::vector<float> enc_mask_buf_;     // [max_enc]
    std::vector<float> enc_x_buf_;        // [max_enc, 768]
    std::vector<float> enc_norm_buf_;     // [max_enc, 768]
    std::vector<float> enc_shared_arena_; // Overlaid: subsampler scratch OR encoder layer temps (gate/up/q/k/v/conv)

    // Precomputed cross-attention K/V for all decoder layers: [L, H_dec, max_enc, Dh_dec]
    std::vector<float> cross_k_buf_;
    std::vector<float> cross_v_buf_;

    // Decoder self-attention KV cache: [L, KVH_dec, cache_len, Dh_dec]
    std::vector<float> self_k_buf_;
    std::vector<float> self_v_buf_;

    // Decoder per-step buffers (sized for prompt prefill S <= 8)
    std::vector<float> dec_x_buf_;
    std::vector<float> dec_norm_buf_;
    std::vector<float> dec_q_buf_;
    std::vector<float> dec_k_buf_;
    std::vector<float> dec_v_buf_;
    std::vector<float> dec_attn_buf_;
    std::vector<float> dec_tmp_buf_;
    std::vector<float> dec_gate_buf_;
    std::vector<float> dec_up_buf_;
    std::vector<float> logits_buf_;       // [vocab_size]

    uint64_t scratch_heap_bytes_ = 0;
    uint64_t peak_scratch_bytes_ = 0;
};

}  // namespace kirinki

#endif  // KIRINKI_GLOBAL_RUNNER_H
