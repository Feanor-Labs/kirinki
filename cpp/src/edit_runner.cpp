/*
 * edit_runner.cpp — Kirinki-Edit-14M (12L ELECTRA-small 16-class Word-Edit Tagger)
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "edit_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "lut_gemm.h"
#include "nn_ops.h"
#include "offline_itn.h"

namespace kirinki {

namespace {

inline double now_ms_since(std::chrono::steady_clock::time_point t0) noexcept {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

std::string edit_layer_name(uint32_t i, const char* suffix) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "edit.layers.%u%s", i, suffix);
    return std::string(buf);
}

template <typename T>
uint64_t vec_bytes(const std::vector<T>& v) noexcept {
    return static_cast<uint64_t>(v.capacity()) * sizeof(T);
}

bool is_trailing_edit_punct(char c) noexcept {
    return c == ',' || c == '.' || c == '?' || c == '!';
}

std::string to_lower_ascii_word(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c);
    }
    return out;
}

std::string strip_trailing_punct_str(std::string_view s) {
    while (!s.empty() && is_trailing_edit_punct(s.back())) {
        s.remove_suffix(1);
    }
    return std::string(s);
}

/**
 * Matches `_REPAIR_START_RE` in `edit_14m.py`:
 *   `^(?:sorry|actually|wait|no|i\s+mean|well|make\s+that|scratch\s+that|never\s+mind|rather|oops)\b`
 */
bool starts_with_repair_marker(const std::vector<std::string>& sent) {
    if (sent.empty()) return false;
    const std::string w0 = to_lower_ascii_word(strip_trailing_punct_str(sent[0]));
    if (w0 == "sorry" || w0 == "actually" || w0 == "wait" || w0 == "no" ||
        w0 == "well" || w0 == "rather" || w0 == "oops") {
        return true;
    }
    if (sent.size() >= 2u) {
        const std::string w1 = to_lower_ascii_word(strip_trailing_punct_str(sent[1]));
        if ((w0 == "i" && w1 == "mean") ||
            (w0 == "make" && w1 == "that") ||
            (w0 == "scratch" && w1 == "that") ||
            (w0 == "never" && w1 == "mind")) {
            return true;
        }
    }
    return false;
}

bool is_all_upper_acronym(std::string_view core) noexcept {
    size_t cp_count = 0;
    bool has_alpha = false;
    size_t pos = 0;
    while (pos < core.size()) {
        uint32_t cp = utf8_decode_next(core, pos);
        ++cp_count;
        uint32_t lo = unicode_to_lower(cp);
        uint32_t up = unicode_to_upper(cp);
        if (lo != up) {
            has_alpha = true;
            if (cp != up) return false;
        }
    }
    return cp_count >= 2u && has_alpha;
}

std::string capitalize_first_cp(std::string_view core) {
    if (core.empty()) return {};
    size_t pos = 0;
    uint32_t first = utf8_decode_next(core, pos);
    std::string out;
    out.reserve(core.size() + 4);
    utf8_append(out, unicode_to_upper(first));
    out.append(core.substr(pos));
    return out;
}

std::string lowercase_first_cp(std::string_view core) {
    if (core.empty()) return {};
    if (core == "I" || (core.size() >= 2u && core[0] == 'I' && core[1] == '\'') ||
        is_all_upper_acronym(core)) {
        return std::string(core);
    }
    size_t pos = 0;
    uint32_t first = utf8_decode_next(core, pos);
    std::string out;
    out.reserve(core.size() + 4);
    utf8_append(out, unicode_to_lower(first));
    out.append(core.substr(pos));
    return out;
}

size_t count_alnum_cps(std::string_view s) noexcept {
    size_t n = 0;
    size_t pos = 0;
    while (pos < s.size()) {
        if (unicode_is_alnum(utf8_decode_next(s, pos))) ++n;
    }
    return n;
}

}  // namespace

/* ========================================================================== */
/* Pure Word-Edit Helpers                                                     */
/* ========================================================================== */

std::string EditRunner::apply_labels(
    const std::vector<std::string>& words,
    const std::vector<int32_t>& labels
) {
    static constexpr const char* kPunctModes[5] = {"orig", "", ",", ".", "?"};
    const size_t n = std::min(words.size(), labels.size());
    std::string out;
    for (size_t i = 0; i < n; ++i) {
        const int32_t lab = labels[i];
        if (lab <= kLabelDelete || lab >= kNumLabels) continue;

        const int32_t idx = lab - 1;
        const int32_t case_mode = idx / 5;   // 0=as_is, 1=cap, 2=lower
        const int32_t punct_mode = idx % 5;  // 0=orig, 1="", 2=",", 3=".", 4="?"

        std::string_view word = words[i];
        std::string_view core = word;
        std::string_view orig_punct;
        if (!word.empty() && is_trailing_edit_punct(word.back())) {
            core = word.substr(0, word.size() - 1);
            orig_punct = word.substr(word.size() - 1);
        }
        if (core.empty()) continue;

        std::string new_core;
        if (case_mode == 1) {
            new_core = capitalize_first_cp(core);
        } else if (case_mode == 2) {
            new_core = lowercase_first_cp(core);
        } else {
            new_core = std::string(core);
        }

        if (!out.empty()) out.push_back(' ');
        out.append(new_core);
        if (punct_mode == 0) {
            out.append(orig_punct);
        } else {
            out.append(kPunctModes[punct_mode]);
        }
    }
    return out;
}

std::vector<std::vector<std::string>> EditRunner::chunk_words(
    const std::vector<std::string>& words,
    size_t max_chunk_words
) {
    if (words.size() <= max_chunk_words) {
        return {words};
    }

    // Split into sentences on '.', '?', '!'
    std::vector<std::vector<std::string>> sentences;
    std::vector<std::string> cur;
    for (const auto& w : words) {
        cur.push_back(w);
        if (!w.empty() && (w.back() == '.' || w.back() == '?' || w.back() == '!')) {
            sentences.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) {
        sentences.push_back(std::move(cur));
    }

    // Keep repair-starting sentences attached to preceding sentence
    std::vector<std::vector<std::string>> merged;
    for (auto& s : sentences) {
        if (!merged.empty() &&
            starts_with_repair_marker(s) &&
            (merged.back().size() + s.size() <= max_chunk_words + 25u)) {
            merged.back().insert(merged.back().end(), s.begin(), s.end());
        } else {
            merged.push_back(std::move(s));
        }
    }

    // Pack into chunks <= max_chunk_words
    std::vector<std::vector<std::string>> chunks;
    std::vector<std::string> buf;
    for (const auto& s : merged) {
        if (!buf.empty() && buf.size() + s.size() > max_chunk_words) {
            chunks.push_back(std::move(buf));
            buf = s;
        } else {
            buf.insert(buf.end(), s.begin(), s.end());
        }
    }
    if (!buf.empty()) {
        chunks.push_back(std::move(buf));
    }

    // Hard-split any oversized chunk > max_chunk_words + 25
    std::vector<std::vector<std::string>> final_chunks;
    for (auto& ch : chunks) {
        if (ch.size() <= max_chunk_words + 25u) {
            final_chunks.push_back(std::move(ch));
        } else {
            for (size_t i = 0; i < ch.size(); i += max_chunk_words) {
                const size_t e = std::min(ch.size(), i + max_chunk_words);
                final_chunks.emplace_back(
                    ch.begin() + static_cast<ptrdiff_t>(i),
                    ch.begin() + static_cast<ptrdiff_t>(e)
                );
            }
        }
    }
    return final_chunks;
}

bool EditRunner::accepts_cleanup(
    std::string_view cleaned,
    std::string_view raw,
    uint32_t min_alnum,
    double min_retained_share
) noexcept {
    const size_t raw_n = count_alnum_cps(raw);
    if (raw_n < static_cast<size_t>(min_alnum)) return true;
    const size_t clean_n = count_alnum_cps(cleaned);
    return static_cast<double>(clean_n) >= static_cast<double>(raw_n) * min_retained_share;
}

int32_t EditRunner::select_label_from_logits(
    const float* logits_16,
    double delete_threshold
) noexcept {
    double max_val = static_cast<double>(logits_16[0]);
    for (int c = 1; c < kNumLabels; ++c) {
        const double v = static_cast<double>(logits_16[c]);
        if (v > max_val) max_val = v;
    }
    double exps[kNumLabels];
    double sum_exp = 0.0;
    for (int c = 0; c < kNumLabels; ++c) {
        exps[c] = std::exp(static_cast<double>(logits_16[c]) - max_val);
        sum_exp += exps[c];
    }
    const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;

    int32_t best_idx = 0;
    double best_prob = -1.0;
    for (int c = 0; c < kNumLabels; ++c) {
        const double p = exps[c] * inv_sum;
        if (p > best_prob) {
            best_prob = p;
            best_idx = c;
        }
    }
    if (best_idx == kLabelDelete && (exps[0] * inv_sum) < delete_threshold) {
        int32_t keep_best = 1;
        double keep_prob = -1.0;
        for (int c = 1; c < kNumLabels; ++c) {
            const double p = exps[c] * inv_sum;
            if (p > keep_prob) {
                keep_prob = p;
                keep_best = c;
            }
        }
        best_idx = keep_best;
    }
    return best_idx;
}

/* ========================================================================== */
/* Initialization & Weight Binding                                            */
/* ========================================================================== */

kirinki_status_t EditRunner::init_standalone(
    KbinFile&& kbin,
    const kirinki_config_t& config,
    std::string* err
) {
    if (!kbin.is_open()) {
        if (err) *err = "KbinFile is not open";
        return KIRINKI_ERR_INVALID_ARG;
    }
    const uint32_t kind = kbin.model_kind();
    if (kind != KBIN_MODEL_KIRINKI_EDIT_14M && kind != KBIN_MODEL_KIRINKI_110M_EDIT_BUNDLE) {
        if (err) *err = "Expected Edit-14M or combined 110M+Edit .kbin container";
        return KIRINKI_ERR_MODEL_MISMATCH;
    }
    owned_kbin_ = std::move(kbin);
    const int32_t resolved_threads =
        default_threads_for_workload(config.num_threads, WorkloadProfile::kEditTagger);
    owned_pool_ = std::make_unique<ThreadPool>(resolved_threads, config.big_core_affinity != 0u);
    return init_common(&owned_kbin_, owned_pool_.get(), config, err);
}

kirinki_status_t EditRunner::init_borrowed(
    const KbinFile* kbin,
    ThreadPool* pool,
    const kirinki_config_t& config,
    std::string* err
) {
    if (kbin == nullptr || !kbin->is_open()) {
        if (err) *err = "Borrowed KbinFile is null or not open";
        return KIRINKI_ERR_INVALID_ARG;
    }
    return init_common(kbin, pool, config, err);
}

kirinki_status_t EditRunner::init_common(
    const KbinFile* kbin,
    ThreadPool* pool,
    const kirinki_config_t& config,
    std::string* err
) {
    ready_ = false;
    kbin_ = kbin;
    pool_ = pool;
    const uint32_t resolved_isa = active_isa_flags(config.isa_override_mask);
    isa_flags_ = (resolved_isa == KIRINKI_ISA_SCALAR && config.isa_override_mask != 0u)
        ? static_cast<uint32_t>(KIRINKI_ISA_FORCE_SCALAR)
        : resolved_isa;

    kirinki_status_t cfg_st = kbin_->read_edit_config(cfg_, err);
    if (cfg_st != KIRINKI_OK) {
        return KIRINKI_ERR_MISSING_COMPONENT;
    }
    if (cfg_.embedding_size == 0u || cfg_.hidden_size == 0u ||
        cfg_.num_heads == 0u || (cfg_.hidden_size % cfg_.num_heads) != 0u ||
        cfg_.seq_len < 4u || cfg_.num_labels != static_cast<uint32_t>(kNumLabels)) {
        if (err) *err = "Invalid edit.config dimensions";
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    default_delete_threshold_ = (config.delete_threshold > 0.0f && config.delete_threshold <= 1.0f)
        ? config.delete_threshold
        : cfg_.default_delete_threshold;
    if (default_delete_threshold_ <= 0.0f || default_delete_threshold_ > 1.0f) {
        default_delete_threshold_ = 0.65f;
    }

    auto vocab_asset = kbin_->find_asset("edit.vocab");
    if (!vocab_asset.has_value()) {
        vocab_asset = kbin_->find_asset_by_kind(KBIN_ASSET_WORDPIECE_VOCAB);
    }
    if (!vocab_asset.has_value() || !vocab_asset->valid()) {
        if (err) *err = "Missing edit.vocab asset in .kbin";
        return KIRINKI_ERR_MISSING_COMPONENT;
    }
    if (!tokenizer_.init_from_kbin_asset(vocab_asset->data, static_cast<size_t>(vocab_asset->bytes), err)) {
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    kirinki_status_t st = bind_weights(err);
    if (st != KIRINKI_OK) return st;

    allocate_workspace();
    ready_ = true;
    return KIRINKI_OK;
}

kirinki_status_t EditRunner::bind_weights(std::string* err) {
    auto req = [&](std::string_view name, TensorView& tv) -> bool {
        return kbin_->require_tensor(name, tv, err) == KIRINKI_OK;
    };

    if (!req("edit.emb.word.weight", emb_word_w_) ||
        !req("edit.emb.pos.weight", emb_pos_w_) ||
        !req("edit.emb.tok_type.weight", emb_tok_type_w_) ||
        !req("edit.emb.norm.weight", emb_norm_w_) ||
        !req("edit.emb.norm.bias", emb_norm_b_) ||
        !req("edit.emb.proj.weight", emb_proj_w_) ||
        !req("edit.emb.proj.bias", emb_proj_b_) ||
        !req("edit.classifier.weight", classifier_w_) ||
        !req("edit.classifier.bias", classifier_b_)) {
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    layers_.resize(cfg_.num_layers);
    for (uint32_t i = 0; i < cfg_.num_layers; ++i) {
        auto& L = layers_[i];
        if (!req(edit_layer_name(i, ".attn.q.weight"), L.attn_q_w) ||
            !req(edit_layer_name(i, ".attn.q.bias"), L.attn_q_b) ||
            !req(edit_layer_name(i, ".attn.k.weight"), L.attn_k_w) ||
            !req(edit_layer_name(i, ".attn.k.bias"), L.attn_k_b) ||
            !req(edit_layer_name(i, ".attn.v.weight"), L.attn_v_w) ||
            !req(edit_layer_name(i, ".attn.v.bias"), L.attn_v_b) ||
            !req(edit_layer_name(i, ".attn.o.weight"), L.attn_o_w) ||
            !req(edit_layer_name(i, ".attn.o.bias"), L.attn_o_b) ||
            !req(edit_layer_name(i, ".attn.norm.weight"), L.attn_norm_w) ||
            !req(edit_layer_name(i, ".attn.norm.bias"), L.attn_norm_b) ||
            !req(edit_layer_name(i, ".ffn.inter.weight"), L.ffn_inter_w) ||
            !req(edit_layer_name(i, ".ffn.inter.bias"), L.ffn_inter_b) ||
            !req(edit_layer_name(i, ".ffn.out.weight"), L.ffn_out_w) ||
            !req(edit_layer_name(i, ".ffn.out.bias"), L.ffn_out_b) ||
            !req(edit_layer_name(i, ".ffn.norm.weight"), L.ffn_norm_w) ||
            !req(edit_layer_name(i, ".ffn.norm.bias"), L.ffn_norm_b)) {
            return KIRINKI_ERR_INVALID_FORMAT;
        }
    }
    return KIRINKI_OK;
}

void EditRunner::allocate_workspace() {
    const size_t seq = static_cast<size_t>(cfg_.seq_len);
    const size_t d_emb = static_cast<size_t>(cfg_.embedding_size);
    const size_t d_hid = static_cast<size_t>(cfg_.hidden_size);
    const size_t d_ffn = static_cast<size_t>(cfg_.intermediate_size);

    tok_type0_f32_.resize(d_emb);
    dequantize_row_f32(emb_tok_type_w_, 0u, tok_type0_f32_.data(), isa_flags_);

    emb_buf_.resize(seq * d_emb);
    emb_norm_buf_.resize(seq * d_emb);
    pos_row_buf_.resize(d_emb);
    x_buf_.resize(seq * d_hid);
    q_buf_.resize(seq * d_hid);
    k_buf_.resize(seq * d_hid);
    v_buf_.resize(seq * d_hid);
    attn_out_buf_.resize(seq * d_hid);
    tmp_h_buf_.resize(seq * d_hid);
    ffn_buf_.resize(seq * d_ffn);
    logits_buf_.resize(seq * static_cast<size_t>(kNumLabels));

    update_peak_scratch();
}

void EditRunner::update_peak_scratch() noexcept {
    const uint64_t own_heap = owned_kbin_.is_open() ? owned_kbin_.heap_weight_bytes() : 0u;
    const uint64_t cur =
        own_heap +
        vec_bytes(tok_type0_f32_) + vec_bytes(emb_buf_) + vec_bytes(emb_norm_buf_) +
        vec_bytes(pos_row_buf_) + vec_bytes(x_buf_) + vec_bytes(q_buf_) +
        vec_bytes(k_buf_) + vec_bytes(v_buf_) + vec_bytes(attn_out_buf_) +
        vec_bytes(tmp_h_buf_) + vec_bytes(ffn_buf_) + vec_bytes(logits_buf_);
    scratch_heap_bytes_ = cur;
    if (cur > peak_scratch_bytes_) {
        peak_scratch_bytes_ = cur;
    }
}

void EditRunner::memory_stats(kirinki_memory_stats_t& out) const noexcept {
    out.mapped_weight_bytes = (kbin_ != nullptr) ? kbin_->mapped_weight_bytes() : 0u;
    out.scratch_heap_bytes = scratch_heap_bytes_;
    out.peak_scratch_bytes = peak_scratch_bytes_;
}

/* ========================================================================== */
/* Forward Pass & Edit Execution                                              */
/* ========================================================================== */

void EditRunner::forward_chunk(const int32_t* input_ids, int32_t S) {
    const int32_t d_emb = static_cast<int32_t>(cfg_.embedding_size);
    const int32_t d_hid = static_cast<int32_t>(cfg_.hidden_size);
    const int32_t num_h = static_cast<int32_t>(cfg_.num_heads);
    const int32_t dh = d_hid / num_h;
    const int32_t d_ffn = static_cast<int32_t>(cfg_.intermediate_size);
    const float eps = cfg_.layer_norm_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dh));

    // 1) Embeddings: word_emb + pos_emb + tok_type[0] -> LayerNorm -> Project(128 -> 256)
    embedding_lookup_batch_f32(emb_word_w_, input_ids, S, emb_buf_.data(), isa_flags_);
    for (int32_t t = 0; t < S; ++t) {
        dequantize_row_f32(emb_pos_w_, static_cast<uint32_t>(t), pos_row_buf_.data(), isa_flags_);
        float* row = emb_buf_.data() + static_cast<size_t>(t) * static_cast<size_t>(d_emb);
        for (int32_t c = 0; c < d_emb; ++c) {
            row[c] += pos_row_buf_[static_cast<size_t>(c)] + tok_type0_f32_[static_cast<size_t>(c)];
        }
    }
    layer_norm(emb_buf_.data(), emb_norm_w_, &emb_norm_b_, emb_norm_buf_.data(), S, d_emb, eps, pool_);
    linear(emb_norm_buf_.data(), emb_proj_w_, &emb_proj_b_, x_buf_.data(), S, pool_, isa_flags_);

    // 2) 12 ELECTRA-small Encoder Layers (Post-LN, Exact GELU)
    const size_t sh = static_cast<size_t>(S) * static_cast<size_t>(d_hid);
    const size_t si = static_cast<size_t>(S) * static_cast<size_t>(d_ffn);
    for (uint32_t i = 0; i < cfg_.num_layers; ++i) {
        const auto& L = layers_[i];
        linear(x_buf_.data(), L.attn_q_w, &L.attn_q_b, q_buf_.data(), S, pool_, isa_flags_);
        linear(x_buf_.data(), L.attn_k_w, &L.attn_k_b, k_buf_.data(), S, pool_, isa_flags_);
        linear(x_buf_.data(), L.attn_v_w, &L.attn_v_b, v_buf_.data(), S, pool_, isa_flags_);
        sdpa_bidirectional(
            q_buf_.data(), k_buf_.data(), v_buf_.data(),
            nullptr,
            attn_out_buf_.data(),
            S, S,
            num_h, num_h, dh,
            attn_scale,
            pool_
        );
        linear(attn_out_buf_.data(), L.attn_o_w, &L.attn_o_b, tmp_h_buf_.data(), S, pool_, isa_flags_);
        add_inplace(tmp_h_buf_.data(), x_buf_.data(), sh, 1.0f, pool_);
        layer_norm(tmp_h_buf_.data(), L.attn_norm_w, &L.attn_norm_b, x_buf_.data(), S, d_hid, eps, pool_);

        linear(x_buf_.data(), L.ffn_inter_w, &L.ffn_inter_b, ffn_buf_.data(), S, pool_, isa_flags_);
        gelu_exact_inplace(ffn_buf_.data(), si, pool_);
        linear(ffn_buf_.data(), L.ffn_out_w, &L.ffn_out_b, tmp_h_buf_.data(), S, pool_, isa_flags_);
        add_inplace(tmp_h_buf_.data(), x_buf_.data(), sh, 1.0f, pool_);
        layer_norm(tmp_h_buf_.data(), L.ffn_norm_w, &L.ffn_norm_b, x_buf_.data(), S, d_hid, eps, pool_);
    }

    // 3) 16-class word-edit classifier head
    linear(x_buf_.data(), classifier_w_, &classifier_b_, logits_buf_.data(), S, pool_, isa_flags_);
}

kirinki_status_t EditRunner::run(
    std::string_view input_utf8,
    float delete_threshold,
    bool apply_itn,
    EditRunResult& out,
    std::string* err
) {
    out = EditRunResult{};
    if (!ready_) {
        if (err) *err = "EditRunner is not initialized";
        return KIRINKI_ERR_INTERNAL;
    }

    const std::string stripped = utf8_trim(input_utf8);
    if (stripped.empty()) {
        out.text = std::string(input_utf8);
        return KIRINKI_OK;
    }

    ThreadPool::ScopedPerfAffinity perf_scope(pool_);

    const auto words = utf8_split_whitespace(stripped);
    if (words.size() <= 1u) {
        if (apply_itn) {
            const auto t_itn = std::chrono::steady_clock::now();
            out.text = format_offline_itn(stripped);
            out.itn_ms = now_ms_since(t_itn);
        } else {
            out.text = stripped;
        }
        return KIRINKI_OK;
    }

    const double tau = (delete_threshold > 0.0f && delete_threshold <= 1.0f)
        ? static_cast<double>(delete_threshold)
        : static_cast<double>(default_delete_threshold_);

    const auto chunks = (words.size() > 115u)
        ? chunk_words(words, 110u)
        : std::vector<std::vector<std::string>>{words};

    const int32_t seq_len = static_cast<int32_t>(cfg_.seq_len);
    std::vector<int32_t> input_ids;
    std::vector<int32_t> attn_mask;
    std::vector<int32_t> word_first_pos;
    std::vector<int32_t> preds;

    std::string edited_acc;
    double total_edit_ms = 0.0;

    for (const auto& ch : chunks) {
        tokenizer_.encode_words(ch, seq_len, input_ids, attn_mask, word_first_pos);

        // Determine active sequence length (up through [SEP], exact equivalence to padded seq_len)
        int32_t active_len = 0;
        while (active_len < seq_len && attn_mask[static_cast<size_t>(active_len)] != 0) {
            ++active_len;
        }
        if (active_len < 2) active_len = 2;

        const auto t0 = std::chrono::steady_clock::now();
        forward_chunk(input_ids.data(), active_len);
        total_edit_ms += now_ms_since(t0);

        preds.clear();
        preds.reserve(ch.size());
        for (int32_t pos : word_first_pos) {
            if (pos < 0 || pos >= active_len) {
                preds.push_back(kLabelKeepIdentity);
                continue;
            }
            const float* row = logits_buf_.data() + static_cast<size_t>(pos) * static_cast<size_t>(kNumLabels);
            preds.push_back(select_label_from_logits(row, tau));
        }

        const std::string part = apply_labels(ch, preds);
        if (!part.empty()) {
            if (!edited_acc.empty()) edited_acc.push_back(' ');
            edited_acc.append(part);
        }
    }

    std::string edited = utf8_trim(edited_acc);
    if (edited.empty() ||
        !accepts_cleanup(edited, stripped, cfg_.retention_min_alnum, cfg_.retention_min_share)) {
        edited = stripped;
        out.guard_reverted = true;
    }

    out.edit_ms = total_edit_ms;
    out.num_chunks = static_cast<int32_t>(chunks.size());

    if (apply_itn) {
        const auto t_itn = std::chrono::steady_clock::now();
        out.text = format_offline_itn(edited);
        out.itn_ms = now_ms_since(t_itn);
    } else {
        out.text = std::move(edited);
    }

    update_peak_scratch();
    return KIRINKI_OK;
}

}  // namespace kirinki
