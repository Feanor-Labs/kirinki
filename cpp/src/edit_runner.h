/*
 * edit_runner.h — Kirinki-Edit-14M (12L ELECTRA-small 16-class Word-Edit Tagger)
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_EDIT_RUNNER_H
#define KIRINKI_EDIT_RUNNER_H

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "kbin_format.h"
#include "kbin_loader.h"
#include "kirinki.h"
#include "thread_pool.h"
#include "tokenizer.h"

namespace kirinki {

struct EditRunResult {
    std::string text;
    double edit_ms = 0.0;
    double itn_ms = 0.0;
    int32_t num_chunks = 0;
    bool guard_reverted = false;
};

class EditRunner {
public:
    static constexpr int32_t kLabelDelete = 0;
    static constexpr int32_t kLabelKeepIdentity = 1;
    static constexpr int32_t kNumLabels = 16;

    EditRunner() = default;
    ~EditRunner() = default;

    EditRunner(const EditRunner&) = delete;
    EditRunner& operator=(const EditRunner&) = delete;

    /** Standalone initialization (owns KbinFile + ThreadPool). */
    kirinki_status_t init_standalone(
        KbinFile&& kbin,
        const kirinki_config_t& config,
        std::string* err = nullptr
    );

    /** Embedded initialization (borrows KbinFile & ThreadPool owned by En110mRunner). */
    kirinki_status_t init_borrowed(
        const KbinFile* kbin,
        ThreadPool* pool,
        const kirinki_config_t& config,
        std::string* err = nullptr
    );

    bool is_ready() const noexcept { return ready_; }
    float default_delete_threshold() const noexcept { return default_delete_threshold_; }

    /** Run Edit-14M (+ optional Offline ITN v2) on raw English text. */
    kirinki_status_t run(
        std::string_view input_utf8,
        float delete_threshold,
        bool apply_itn,
        EditRunResult& out,
        std::string* err = nullptr
    );

    void memory_stats(kirinki_memory_stats_t& out) const noexcept;
    uint64_t scratch_bytes() const noexcept { return scratch_heap_bytes_; }
    uint64_t peak_scratch_bytes() const noexcept { return peak_scratch_bytes_; }

    /* ---- Pure word-edit logic helpers (1:1 with edit_14m.py & KirinkiEditTagger.swift) ---- */

    static std::string apply_labels(
        const std::vector<std::string>& words,
        const std::vector<int32_t>& labels
    );

    static std::vector<std::vector<std::string>> chunk_words(
        const std::vector<std::string>& words,
        size_t max_chunk_words = 110u
    );

    static bool accepts_cleanup(
        std::string_view cleaned,
        std::string_view raw,
        uint32_t min_alnum = 60u,
        double min_retained_share = 0.50
    ) noexcept;

    static int32_t select_label_from_logits(
        const float* logits_16,
        double delete_threshold
    ) noexcept;

private:
    struct ElectraLayerWeights {
        TensorView attn_q_w, attn_q_b;
        TensorView attn_k_w, attn_k_b;
        TensorView attn_v_w, attn_v_b;
        TensorView attn_o_w, attn_o_b;
        TensorView attn_norm_w, attn_norm_b;

        TensorView ffn_inter_w, ffn_inter_b;
        TensorView ffn_out_w, ffn_out_b;
        TensorView ffn_norm_w, ffn_norm_b;
    };

    kirinki_status_t init_common(
        const KbinFile* kbin,
        ThreadPool* pool,
        const kirinki_config_t& config,
        std::string* err
    );
    kirinki_status_t bind_weights(std::string* err);
    void allocate_workspace();
    void update_peak_scratch() noexcept;

    void forward_chunk(const int32_t* input_ids, int32_t active_len);

    // Owned storage for standalone mode (empty when borrowed)
    KbinFile owned_kbin_;
    std::unique_ptr<ThreadPool> owned_pool_;

    const KbinFile* kbin_ = nullptr;
    ThreadPool* pool_ = nullptr;
    uint32_t isa_flags_ = 0;
    bool ready_ = false;

    kbin_edit_config_t cfg_{};
    float default_delete_threshold_ = 0.65f;
    WordPieceTokenizer tokenizer_;

    // Weights (zero-copy mmap views)
    TensorView emb_word_w_{};
    TensorView emb_pos_w_{};
    TensorView emb_tok_type_w_{};
    TensorView emb_norm_w_{}, emb_norm_b_{};
    TensorView emb_proj_w_{}, emb_proj_b_{};
    std::vector<ElectraLayerWeights> layers_;
    TensorView classifier_w_{}, classifier_b_{};

    // Cached FP32 token-type[0] embedding [embedding_size]
    std::vector<float> tok_type0_f32_;

    // Reusable scratchpad (sized for seq_len = 192 -> < 2.5 MB total)
    std::vector<float> emb_buf_;       // [seq_len, 128]
    std::vector<float> emb_norm_buf_;  // [seq_len, 128]
    std::vector<float> pos_row_buf_;   // [128]
    std::vector<float> x_buf_;         // [seq_len, 256]
    std::vector<float> q_buf_;         // [seq_len, 256]
    std::vector<float> k_buf_;         // [seq_len, 256]
    std::vector<float> v_buf_;         // [seq_len, 256]
    std::vector<float> attn_out_buf_;  // [seq_len, 256]
    std::vector<float> tmp_h_buf_;     // [seq_len, 256]
    std::vector<float> ffn_buf_;       // [seq_len, 1024]
    std::vector<float> logits_buf_;    // [seq_len, 16]

    uint64_t scratch_heap_bytes_ = 0;
    uint64_t peak_scratch_bytes_ = 0;
};

}  // namespace kirinki

#endif  // KIRINKI_EDIT_RUNNER_H
