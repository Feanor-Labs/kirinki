/*
 * en110m_runner.h — Kirinki-110M (17L FastConformer-TDT + 1L 640d LSTM + Lean Joint)
 *                   with optional embedded Kirinki-Edit-14M & Offline ITN v2
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_EN110M_RUNNER_H
#define KIRINKI_EN110M_RUNNER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "edit_runner.h"
#include "kbin_format.h"
#include "kbin_loader.h"
#include "kirinki.h"
#include "mel_frontend.h"
#include "nn_ops.h"
#include "thread_pool.h"
#include "tokenizer.h"

namespace kirinki {

struct En110mRunResult {
    std::string text;
    std::string raw_text;
    kirinki_mode_t mode = KIRINKI_MODE_CLEAN;
    double audio_duration_sec = 0.0;
    kirinki_timings_t timings{};
    int32_t num_chunks = 0;
    std::vector<int32_t> token_ids;
};

class En110mRunner {
public:
    En110mRunner() = default;
    ~En110mRunner() = default;

    En110mRunner(const En110mRunner&) = delete;
    En110mRunner& operator=(const En110mRunner&) = delete;

    /** Initialize from an open 110M or 110M+Edit combined KbinFile. */
    kirinki_status_t init(
        KbinFile&& kbin,
        const kirinki_config_t& config,
        std::string* err = nullptr
    );

    bool has_editor() const noexcept { return editor_loaded_; }

    /** Transcribe 16 kHz mono Float32 PCM (English ASR + optional Edit-14M + ITN v2). */
    kirinki_status_t transcribe(
        const float* pcm_samples,
        size_t num_samples,
        const kirinki_110m_options_t& options,
        En110mRunResult& out,
        std::string* err = nullptr
    );

    void memory_stats(kirinki_memory_stats_t& out) const noexcept;

    /** Compute chunk start sample offsets for 15s / 2s-overlap chunking (exposed for unit tests). */
    static std::vector<size_t> compute_chunk_starts(
        size_t num_samples,
        size_t max_audio_samples,
        size_t chunk_step_samples
    );

private:
    struct EncLayerWeights {
        TensorView norm_ffn1_w, norm_ffn1_b;
        TensorView ffn1_l1_w, ffn1_l1_b;
        TensorView ffn1_l2_w, ffn1_l2_b;

        TensorView norm_self_att_w, norm_self_att_b;
        TensorView attn_q_w, attn_q_b;
        TensorView attn_k_w, attn_k_b;
        TensorView attn_v_w, attn_v_b;
        TensorView attn_o_w, attn_o_b;
        TensorView pos_proj;
        TensorView pos_bias_u;
        TensorView pos_bias_v;

        TensorView norm_conv_w, norm_conv_b;
        TensorView conv_pw1_w, conv_pw1_b;
        TensorView conv_dw_w, conv_dw_b;
        TensorView conv_pw2_w, conv_pw2_b;

        TensorView norm_ffn2_w, norm_ffn2_b;
        TensorView ffn2_l1_w, ffn2_l1_b;
        TensorView ffn2_l2_w, ffn2_l2_b;

        TensorView norm_out_w, norm_out_b;
    };

    kirinki_status_t bind_weights(std::string* err);
    void allocate_workspace();
    void update_peak_scratch() noexcept;

    kirinki_status_t decode_chunk(
        const float* pcm_samples,
        size_t num_samples,
        double chunk_start_sec,
        std::vector<std::pair<int32_t, double>>& out_tokens,
        double& out_mel_ms,
        double& out_enc_ms,
        double& out_dec_ms,
        std::string* err
    );

    KbinFile kbin_;
    kbin_110m_config_t cfg_{};
    uint32_t isa_flags_ = 0;
    bool default_apply_itn_ = true;
    std::unique_ptr<ThreadPool> pool_;

    MelFrontend mel_;
    SentencePieceDecoder tokenizer_;

    // Optional embedded Edit-14M tagger (shares kbin_ & pool_)
    EditRunner editor_;
    bool editor_loaded_ = false;

    // Encoder weights
    FastConformerSubsamplerWeights subs_w_{};
    std::vector<EncLayerWeights> enc_layers_;

    // TDT Prediction Network (1L 640d LSTM) weights
    TensorView dec_embed_w_{};
    TensorView dec_lstm_w_ih_{};
    TensorView dec_lstm_w_hh_{};
    TensorView dec_lstm_bias_{};

    // Lean TDT Joint Network weights
    TensorView joint_enc_w_{}, joint_enc_b_{};
    TensorView joint_pred_w_{}, joint_pred_b_{};
    TensorView joint_out_w_{}, joint_out_b_{};

    // Reusable pre-allocated workspace (max 15s -> 1501 mel -> 188 enc frames)
    int32_t max_mel_frames_ = 1501;
    int32_t max_enc_frames_ = 188;

    std::vector<float> mel_buf_;          // [max_mel, 80]
    std::vector<float> enc_mask_buf_;     // [max_enc]
    std::vector<float> enc_x_buf_;        // [max_enc, 512]
    std::vector<float> enc_norm_buf_;     // [max_enc, 512]
    std::vector<float> enc_shared_arena_; // Overlaid: subsampler scratch OR layer temps

    // TDT Decoder + Joint reusable buffers
    std::vector<float> joint_enc_proj_;   // [max_enc, 640]
    std::vector<float> joint_pred_proj_;  // [640]
    std::vector<float> joint_hidden_;     // [640]
    std::vector<float> joint_logits_;     // [1030]
    std::vector<float> dec_emb_buf_;      // [640]
    std::vector<float> lstm_h_;           // [640]
    std::vector<float> lstm_c_;           // [640]
    std::vector<float> lstm_h_next_;      // [640]
    std::vector<float> lstm_c_next_;      // [640]
    std::vector<float> lstm_scratch_;     // [2560]

    uint64_t scratch_heap_bytes_ = 0;
    uint64_t peak_scratch_bytes_ = 0;
};

}  // namespace kirinki

#endif  // KIRINKI_EN110M_RUNNER_H
