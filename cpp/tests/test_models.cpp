/*
 * test_models.cpp — Comprehensive unit & end-to-end tests for Kirinki C++ runtime
 *
 * Covers:
 *   1. SentencePieceDecoder & WordPieceTokenizer (.kbin binary asset round-trips)
 *   2. OverlapStitcher (CJK fuzzy char merge, Latin word/elision merge, Core12 fallback LID)
 *   3. OfflineITN v2 (100% of test_offline_itn.py + edge cases + C ABI)
 *   4. Edit-14M word-edit label reconstruction, threshold gating, repair-safe chunking, retention guard
 *   5. Global/110M prompt IDs, repeat-loop guard, chunk slicing
 *   6. End-to-end synthetic .kbin v1 inference for Kirinki-Global, Kirinki-110M, and Kirinki-Edit-14M
 *      through the public C ABI (kirinki.h) including SHA-256 verification, tied-embedding aliasing,
 *      Chunk-1 LID callback & fallback, memory stats, and error handling.
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "edit_runner.h"
#include "en110m_runner.h"
#include "global_runner.h"
#include "kbin_format.h"
#include "kbin_loader.h"
#include "kirinki.h"
#include "lut_gemm.h"
#include "offline_itn.h"
#include "overlap_stitcher.h"
#include "tokenizer.h"

using namespace kirinki;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

#define EXPECT_EQ_STR(actual, expected) do { \
    std::string _a(actual); \
    std::string _e(expected); \
    if (_a != _e) { \
        std::fprintf(stderr, "FAIL %s:%d:\n  got:      [%s]\n  expected: [%s]\n", \
                     __FILE__, __LINE__, _a.c_str(), _e.c_str()); \
        ++g_failures; \
    } \
} while (0)

#define EXPECT_EQ_INT(actual, expected) do { \
    auto _a = (actual); \
    auto _e = (expected); \
    if (_a != _e) { \
        std::fprintf(stderr, "FAIL %s:%d: got %lld expected %lld\n", \
                     __FILE__, __LINE__, static_cast<long long>(_a), static_cast<long long>(_e)); \
        ++g_failures; \
    } \
} while (0)

/* ========================================================================== */
/* Minimal .kbin v1 Builder for Synthetic End-to-End Tests                    */
/* ========================================================================== */

class SyntheticKbinBuilder {
public:
    explicit SyntheticKbinBuilder(kbin_model_kind_t kind, uint64_t extra_flags = 0)
        : model_kind_(kind),
          flags_(KBIN_FLAG_HAS_SHA256 | KBIN_FLAG_BN_FOLDED | KBIN_FLAG_NEON_SPLIT_LUT | extra_flags) {}

    void add_asset(std::string name, kbin_asset_kind_t kind, std::vector<uint8_t> data, uint32_t flags = 0) {
        assets_.push_back({std::move(name), kind, flags, std::move(data)});
    }

    void add_fp16_tensor(
        std::string name,
        std::vector<uint32_t> shape,
        const std::vector<float>& vals,
        uint32_t flags = 0
    ) {
        std::vector<uint8_t> bytes(vals.size() * 2u);
        uint16_t* dst = reinterpret_cast<uint16_t*>(bytes.data());
        for (size_t i = 0; i < vals.size(); ++i) {
            dst[i] = f32_to_fp16(vals[i]);
        }
        TensorEntry e{};
        e.name = std::move(name);
        e.dtype = KBIN_DTYPE_FP16;
        e.ndim = static_cast<uint8_t>(shape.size());
        e.flags = flags;
        for (size_t i = 0; i < 4; ++i) e.shape[i] = (i < shape.size()) ? shape[i] : 1u;
        const uint32_t cols = e.shape[1] * e.shape[2] * e.shape[3];
        e.row_stride_bytes = (e.ndim > 1) ? kbin_row_stride_bytes(KBIN_DTYPE_FP16, cols) : 0u;
        e.data = std::move(bytes);
        tensors_.push_back(std::move(e));
    }

    void add_int8_tensor(
        std::string name,
        uint32_t rows,
        uint32_t cols,
        float scale,
        int8_t fill_q,
        uint32_t flags = 0
    ) {
        TensorEntry e{};
        e.name = std::move(name);
        e.dtype = KBIN_DTYPE_INT8_SYM_PC;
        e.ndim = 2;
        e.quant_axis = 0;
        e.group_size = 1;
        e.lut_bits = 8;
        e.flags = flags;
        e.num_groups = rows;
        e.shape[0] = rows;
        e.shape[1] = cols;
        e.shape[2] = 1;
        e.shape[3] = 1;
        e.row_stride_bytes = cols;
        e.data.resize(static_cast<size_t>(rows) * 2u);
        const uint16_t s16 = f32_to_fp16(scale);
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(e.data.data() + static_cast<size_t>(r) * 2u, &s16, 2u);
        }
        e.aux.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), static_cast<uint8_t>(fill_q));
        tensors_.push_back(std::move(e));
    }

    /** Adds a zero-or-constant LUT2/3/4/6_PGC16 tensor (all indices = 0 -> centroid 0). */
    void add_lut_tensor(
        std::string name,
        kbin_dtype_t dtype,
        std::vector<uint32_t> shape,
        float centroid0,
        uint32_t flags = 0,
        std::string alias_of = {}
    ) {
        const uint16_t bits = kbin_dtype_lut_bits(dtype);
        const uint32_t k_ent = 1u << bits;
        TensorEntry e{};
        e.name = std::move(name);
        e.dtype = dtype;
        e.ndim = static_cast<uint8_t>(shape.size());
        e.quant_axis = 0;
        e.group_size = KBIN_DEFAULT_GROUP_SIZE;
        e.lut_bits = bits;
        e.flags = flags;
        for (size_t i = 0; i < 4; ++i) e.shape[i] = (i < shape.size()) ? shape[i] : 1u;
        const uint32_t R = e.shape[0];
        const uint32_t C = e.shape[1] * e.shape[2] * e.shape[3];
        e.num_groups = kbin_num_groups(R, KBIN_DEFAULT_GROUP_SIZE);
        e.row_stride_bytes = kbin_row_stride_bytes(dtype, C);
        e.alias_of = std::move(alias_of);

        if (e.alias_of.empty()) {
            const uint32_t grp_bytes = kbin_lut_group_bytes(bits);
            e.data.assign(static_cast<size_t>(e.num_groups) * grp_bytes, 0u);
            const uint16_t c0 = f32_to_fp16(centroid0);
            for (uint32_t g = 0; g < e.num_groups; ++g) {
                uint8_t* lo = e.data.data() + static_cast<size_t>(g) * grp_bytes;
                uint8_t* hi = lo + k_ent;
                lo[0] = static_cast<uint8_t>(c0 & 0xFFu);
                hi[0] = static_cast<uint8_t>(c0 >> 8u);
            }
            e.aux.assign(static_cast<size_t>(R) * static_cast<size_t>(e.row_stride_bytes), 0u);
        } else {
            e.flags |= KBIN_TENSOR_FLAG_ALIASED;
            flags_ |= KBIN_FLAG_HAS_TIED_ALIASES;
        }
        tensors_.push_back(std::move(e));
    }

    /** Build a 64-byte-aligned .kbin v1 byte buffer (returns vector guaranteed aligned via new). */
    std::vector<uint8_t> build() {
        std::sort(assets_.begin(), assets_.end(),
                  [](const AssetEntry& a, const AssetEntry& b) { return a.name < b.name; });
        std::sort(tensors_.begin(), tensors_.end(),
                  [](const TensorEntry& a, const TensorEntry& b) { return a.name < b.name; });

        std::string strtab;
        std::vector<uint32_t> asset_name_off(assets_.size());
        for (size_t i = 0; i < assets_.size(); ++i) {
            asset_name_off[i] = static_cast<uint32_t>(strtab.size());
            strtab.append(assets_[i].name);
            strtab.push_back('\0');
        }
        std::vector<uint32_t> tensor_name_off(tensors_.size());
        for (size_t i = 0; i < tensors_.size(); ++i) {
            tensor_name_off[i] = static_cast<uint32_t>(strtab.size());
            strtab.append(tensors_[i].name);
            strtab.push_back('\0');
        }

        const uint64_t assets_off = KBIN_HEADER_SIZE;
        const uint64_t assets_end = assets_off + static_cast<uint64_t>(assets_.size()) * KBIN_ASSET_DESC_SIZE;
        const uint64_t tensors_off = kbin_align_up(assets_end, KBIN_ALIGNMENT);
        const uint64_t tensors_end = tensors_off + static_cast<uint64_t>(tensors_.size()) * KBIN_TENSOR_DESC_SIZE;
        const uint64_t strings_off = kbin_align_up(tensors_end, KBIN_ALIGNMENT);
        const uint64_t payload_off = kbin_align_up(strings_off + strtab.size(), KBIN_ALIGNMENT);

        uint64_t cursor = payload_off;
        uint64_t unique_bytes = 0;

        std::vector<kbin_asset_desc_t> asset_descs(assets_.size());
        for (size_t i = 0; i < assets_.size(); ++i) {
            auto& d = asset_descs[i];
            std::memset(&d, 0, sizeof(d));
            d.kind = static_cast<uint32_t>(assets_[i].kind);
            d.name_offset = asset_name_off[i];
            d.name_length = static_cast<uint32_t>(assets_[i].name.size());
            d.flags = assets_[i].flags;
            d.data_offset = cursor;
            d.data_bytes = assets_[i].data.size();
            Sha256::hash(assets_[i].data.data(), assets_[i].data.size(), d.sha256);
            unique_bytes += d.data_bytes;
            cursor = kbin_align_up(cursor + d.data_bytes, KBIN_ALIGNMENT);
        }

        std::vector<kbin_tensor_desc_t> tensor_descs(tensors_.size());
        for (size_t i = 0; i < tensors_.size(); ++i) {
            const auto& t = tensors_[i];
            auto& d = tensor_descs[i];
            std::memset(&d, 0, sizeof(d));
            d.name_hash = kbin_fnv1a64(t.name.data(), t.name.size());
            d.name_offset = tensor_name_off[i];
            d.name_length = static_cast<uint32_t>(t.name.size());
            d.dtype = static_cast<uint16_t>(t.dtype);
            d.ndim = t.ndim;
            d.quant_axis = t.quant_axis;
            d.group_size = t.group_size;
            d.lut_bits = t.lut_bits;
            d.flags = t.flags;
            d.num_groups = t.num_groups;
            for (int k = 0; k < 4; ++k) d.shape[k] = t.shape[k];
            d.row_stride_bytes = t.row_stride_bytes;

            if (t.alias_of.empty()) {
                d.data_offset = cursor;
                d.data_bytes = t.data.size();
                unique_bytes += d.data_bytes;
                cursor = kbin_align_up(cursor + d.data_bytes, KBIN_ALIGNMENT);
                if (!t.aux.empty()) {
                    d.aux_offset = cursor;
                    d.aux_bytes = t.aux.size();
                    unique_bytes += d.aux_bytes;
                    cursor = kbin_align_up(cursor + d.aux_bytes, KBIN_ALIGNMENT);
                }
            }
        }

        // Resolve tied aliases
        for (size_t i = 0; i < tensors_.size(); ++i) {
            if (!tensors_[i].alias_of.empty()) {
                for (size_t j = 0; j < tensors_.size(); ++j) {
                    if (tensors_[j].name == tensors_[i].alias_of) {
                        tensor_descs[i].data_offset = tensor_descs[j].data_offset;
                        tensor_descs[i].data_bytes = tensor_descs[j].data_bytes;
                        tensor_descs[i].aux_offset = tensor_descs[j].aux_offset;
                        tensor_descs[i].aux_bytes = tensor_descs[j].aux_bytes;
                        break;
                    }
                }
            }
        }

        const uint64_t file_size = kbin_align_up(cursor, KBIN_ALIGNMENT);
        std::vector<uint8_t> buf(static_cast<size_t>(file_size), 0u);

        kbin_header_t hdr{};
        hdr.magic = KBIN_MAGIC;
        hdr.version_major = KBIN_VERSION_MAJOR;
        hdr.version_minor = KBIN_VERSION_MINOR;
        hdr.header_size = KBIN_HEADER_SIZE;
        hdr.model_kind = static_cast<uint32_t>(model_kind_);
        hdr.flags = flags_;
        hdr.file_size = file_size;
        hdr.assets_offset = assets_off;
        hdr.num_assets = static_cast<uint32_t>(assets_.size());
        hdr.asset_desc_size = KBIN_ASSET_DESC_SIZE;
        hdr.tensors_offset = tensors_off;
        hdr.num_tensors = static_cast<uint32_t>(tensors_.size());
        hdr.tensor_desc_size = KBIN_TENSOR_DESC_SIZE;
        hdr.strings_offset = strings_off;
        hdr.strings_size = strtab.size();
        hdr.payload_offset = payload_off;
        hdr.unique_payload_bytes = unique_bytes;

        std::memcpy(buf.data(), &hdr, sizeof(hdr));
        if (!asset_descs.empty()) {
            std::memcpy(buf.data() + assets_off, asset_descs.data(),
                        asset_descs.size() * sizeof(kbin_asset_desc_t));
        }
        if (!tensor_descs.empty()) {
            std::memcpy(buf.data() + tensors_off, tensor_descs.data(),
                        tensor_descs.size() * sizeof(kbin_tensor_desc_t));
        }
        if (!strtab.empty()) {
            std::memcpy(buf.data() + strings_off, strtab.data(), strtab.size());
        }
        for (size_t i = 0; i < assets_.size(); ++i) {
            if (!assets_[i].data.empty()) {
                std::memcpy(buf.data() + asset_descs[i].data_offset,
                            assets_[i].data.data(), assets_[i].data.size());
            }
        }
        for (size_t i = 0; i < tensors_.size(); ++i) {
            if (!tensors_[i].alias_of.empty()) continue;
            if (!tensors_[i].data.empty()) {
                std::memcpy(buf.data() + tensor_descs[i].data_offset,
                            tensors_[i].data.data(), tensors_[i].data.size());
            }
            if (!tensors_[i].aux.empty()) {
                std::memcpy(buf.data() + tensor_descs[i].aux_offset,
                            tensors_[i].aux.data(), tensors_[i].aux.size());
            }
        }

        // Compute whole-file SHA-256 with [0x60..0x80) zeroed (already zeroed above)
        uint8_t sha[32];
        Sha256::hash(buf.data(), buf.size(), sha);
        std::memcpy(buf.data() + offsetof(kbin_header_t, content_sha256), sha, 32u);
        return buf;
    }

private:
    struct AssetEntry {
        std::string name;
        kbin_asset_kind_t kind;
        uint32_t flags;
        std::vector<uint8_t> data;
    };
    struct TensorEntry {
        std::string name;
        kbin_dtype_t dtype;
        uint8_t ndim;
        uint8_t quant_axis;
        uint16_t group_size;
        uint16_t lut_bits;
        uint32_t flags;
        uint32_t num_groups;
        uint32_t shape[4];
        uint32_t row_stride_bytes;
        std::vector<uint8_t> data;
        std::vector<uint8_t> aux;
        std::string alias_of;
    };

    kbin_model_kind_t model_kind_;
    uint64_t flags_;
    std::vector<AssetEntry> assets_;
    std::vector<TensorEntry> tensors_;
};

std::vector<uint8_t> make_sp_vocab_asset(
    const std::vector<std::string>& pieces,
    const std::vector<uint8_t>& is_special,
    uint32_t flags
) {
    const uint32_t v = static_cast<uint32_t>(pieces.size());
    const uint64_t spec_bytes = kbin_align_up(v, 4u);
    const uint32_t offsets_bytes = (v + 1u) * 4u;
    uint32_t text_bytes = 0;
    for (const auto& p : pieces) text_bytes += static_cast<uint32_t>(p.size());

    std::vector<uint8_t> out(
        static_cast<size_t>(sizeof(kbin_sp_vocab_header_t) + spec_bytes + offsets_bytes + text_bytes), 0u
    );
    kbin_sp_vocab_header_t h{v, flags, offsets_bytes, text_bytes};
    std::memcpy(out.data(), &h, sizeof(h));
    uint8_t* sp = out.data() + sizeof(h);
    for (uint32_t i = 0; i < v && i < is_special.size(); ++i) sp[i] = is_special[i];
    uint32_t* offs = reinterpret_cast<uint32_t*>(sp + spec_bytes);
    uint8_t* txt = reinterpret_cast<uint8_t*>(offs) + offsets_bytes;
    uint32_t cur = 0;
    for (uint32_t i = 0; i < v; ++i) {
        offs[i] = cur;
        if (!pieces[i].empty()) {
            std::memcpy(txt + cur, pieces[i].data(), pieces[i].size());
            cur += static_cast<uint32_t>(pieces[i].size());
        }
    }
    offs[v] = cur;
    return out;
}

std::vector<uint8_t> make_wp_vocab_asset(
    const std::vector<std::string>& vocab,
    uint32_t pad_id,
    uint32_t unk_id,
    uint32_t cls_id,
    uint32_t sep_id
) {
    const uint32_t v = static_cast<uint32_t>(vocab.size());
    const uint32_t off0 = static_cast<uint32_t>(sizeof(kbin_wp_vocab_header_t));
    const uint32_t off_bytes = (v + 1u) * 4u;
    const uint32_t sorted_off = off0 + off_bytes;
    const uint32_t text_off = sorted_off + v * 4u;
    uint32_t text_bytes = 0;
    for (const auto& s : vocab) text_bytes += static_cast<uint32_t>(s.size());

    std::vector<uint8_t> out(static_cast<size_t>(text_off) + text_bytes, 0u);
    kbin_wp_vocab_header_t h{v, pad_id, unk_id, cls_id, sep_id, sorted_off, text_off, text_bytes};
    std::memcpy(out.data(), &h, sizeof(h));
    uint32_t* offs = reinterpret_cast<uint32_t*>(out.data() + off0);
    uint32_t* sorted = reinterpret_cast<uint32_t*>(out.data() + sorted_off);
    uint8_t* txt = out.data() + text_off;
    uint32_t cur = 0;
    for (uint32_t i = 0; i < v; ++i) {
        offs[i] = cur;
        if (!vocab[i].empty()) {
            std::memcpy(txt + cur, vocab[i].data(), vocab[i].size());
            cur += static_cast<uint32_t>(vocab[i].size());
        }
        sorted[i] = i;
    }
    offs[v] = cur;
    std::sort(sorted, sorted + v, [&](uint32_t a, uint32_t b) {
        return vocab[a] < vocab[b];
    });
    return out;
}

template <typename T>
std::vector<uint8_t> struct_to_bytes(const T& s) {
    std::vector<uint8_t> b(sizeof(T));
    std::memcpy(b.data(), &s, sizeof(T));
    return b;
}

/* ========================================================================== */
/* Test 1: Tokenizers                                                         */
/* ========================================================================== */

void test_tokenizers() {
    // SentencePiece binary asset round-trip + byte fallback + UTF-8 sanitize
    const std::vector<std::string> pieces = {
        "<unk>", "<pad>", "<eos>", "<bos>",
        "\xE2\x96\x81Hello", "\xE2\x96\x81world", "!",
        "<0xC3>", "<0xA9>",          // é
        "<0xF0>", "<0x9F>", "<0x98>", "<0x80>",  // 😀
        "<0xFF>",                    // invalid UTF-8 byte -> U+FFFD
        "\xE2\x96\x81  multi\xE2\x96\x81space"
    };
    const std::vector<uint8_t> specials = {1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    auto sp_blob = make_sp_vocab_asset(
        pieces, specials, KBIN_SP_FLAG_BYTE_FALLBACK_HEX | KBIN_SP_FLAG_STRIP_LEADING_SPACE
    );

    SentencePieceDecoder sp;
    std::string err;
    EXPECT_TRUE(sp.init_from_kbin_asset(sp_blob.data(), sp_blob.size(), &err));
    EXPECT_EQ_INT(sp.vocab_size(), 15u);
    EXPECT_EQ_STR(sp.decode({3, 4, 5, 6, 2}), "Hello world!");
    EXPECT_EQ_STR(sp.decode({4, 7, 8}), "Hello\xC3\xA9");
    EXPECT_EQ_STR(sp.decode({4, 9, 10, 11, 12}), "Hello\xF0\x9F\x98\x80");
    EXPECT_EQ_STR(sp.decode({4, 13}), "Hello\xEF\xBF\xBD");
    EXPECT_EQ_STR(sp.decode_collapse_ws({4, 14, 5}), "Hello multi space world");

    // WordPiece binary asset round-trip + accent strip + punct split + ## subwords
    const std::vector<std::string> wp_vocab = {
        "[PAD]", "[UNK]", "[CLS]", "[SEP]",
        "cafe", "fast", "##api", "o", "'", "hare", ",", "?", "naive"
    };
    auto wp_blob = make_wp_vocab_asset(wp_vocab, 0, 1, 2, 3);
    WordPieceTokenizer wp;
    EXPECT_TRUE(wp.init_from_kbin_asset(wp_blob.data(), wp_blob.size(), &err));
    EXPECT_EQ_INT(wp.lookup("fast"), 5);
    EXPECT_EQ_INT(wp.lookup("##api"), 6);
    EXPECT_EQ_INT(wp.lookup("nonexistent"), -1);

    std::vector<int32_t> ids, mask, wfp;
    wp.encode_words({"Café,", "FastAPI", "O'Hare?"}, 16, ids, mask, wfp);
    // Expected: [CLS](2), cafe(4), ,(10), fast(5), ##api(6), o(7), '(8), hare(9), ?(11), [SEP](3)
    EXPECT_EQ_INT(ids[0], 2);
    EXPECT_EQ_INT(ids[1], 4);
    EXPECT_EQ_INT(ids[2], 10);
    EXPECT_EQ_INT(ids[3], 5);
    EXPECT_EQ_INT(ids[4], 6);
    EXPECT_EQ_INT(ids[5], 7);
    EXPECT_EQ_INT(ids[6], 8);
    EXPECT_EQ_INT(ids[7], 9);
    EXPECT_EQ_INT(ids[8], 11);
    EXPECT_EQ_INT(ids[9], 3);
    EXPECT_EQ_INT(ids[10], 0);
    EXPECT_EQ_INT(mask[9], 1);
    EXPECT_EQ_INT(mask[10], 0);
    EXPECT_EQ_INT(wfp[0], 1);
    EXPECT_EQ_INT(wfp[1], 3);
    EXPECT_EQ_INT(wfp[2], 5);
}

/* ========================================================================== */
/* Test 2: OverlapStitcher & Core12 Built-in LID                              */
/* ========================================================================== */

void test_overlap_stitcher_and_lid() {
    // Word-level stitching
    EXPECT_EQ_STR(
        OverlapStitcher::merge("The quick brown fox jumps over", "fox jumps over the lazy dog."),
        "The quick brown fox jumps over the lazy dog."
    );
    // Single-word >=3 char exact boundary match
    EXPECT_EQ_STR(
        OverlapStitcher::merge("We arrived yesterday", "yesterday morning early."),
        "We arrived yesterday morning early."
    );
    // Single-word <3 char MUST NOT collapse ("to" / "in")
    EXPECT_EQ_STR(
        OverlapStitcher::merge("We went to", "to the park."),
        "We went to to the park."
    );
    // Romance elision normalization (l'ordinateur <-> ordinateur)
    EXPECT_EQ_STR(
        OverlapStitcher::merge("Nous parlons de l'ordinateur", "ordinateur portable aujourd'hui."),
        "Nous parlons de l'ordinateur portable aujourd'hui."
    );
    // Trailing/leading junk drop (tDrop=1, hDrop=1)
    EXPECT_EQ_STR(
        OverlapStitcher::merge("Check the invoice number forty um", "uh invoice number forty four twenty."),
        "Check the invoice number forty four twenty."
    );
    // CJK fuzzy char merge (exact + 1 mismatch allowed for k >= 6)
    EXPECT_EQ_STR(
        OverlapStitcher::merge("今天天气非常好我们去公园", "我们去公园散步吧", KIRINKI_LANG_ZH),
        "今天天气非常好我们去公园散步吧"
    );
    EXPECT_EQ_STR(
        OverlapStitcher::merge("今日はとても良い天気なので公園に", "良い天気なので公園に行きましょう", KIRINKI_LANG_JA),
        "今日はとても良い天気なので公園に行きましょう"
    );
    EXPECT_TRUE(OverlapStitcher::is_cjk_text("今天天气非常好"));
    EXPECT_TRUE(!OverlapStitcher::is_cjk_text("The weather is great today."));

    // Core12 built-in fallback LID across ALL 12 languages!
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("The quick brown fox jumps over the lazy dog."), KIRINKI_LANG_EN);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("Los estudiantes también tienen que estudiar para el examen."), KIRINKI_LANG_ES);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("Nous avons beaucoup de travail dans cette entreprise."), KIRINKI_LANG_FR);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("Wir müssen das Problem nicht nur heute sondern auch morgen lösen."), KIRINKI_LANG_DE);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("Gli studenti sono arrivati nella scuola molto presto anche oggi."), KIRINKI_LANG_IT);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("Nós não podemos fazer isso hoje porque também temos trabalho."), KIRINKI_LANG_PT);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("Bardzo ważne jest, aby wszystko działało przez cały dzień."), KIRINKI_LANG_PL);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("今天天气非常好我们去公园散步吧"), KIRINKI_LANG_ZH);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("今日はいい天気ですね、公園に行きましょう。"), KIRINKI_LANG_JA);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("오늘 날씨가 정말 좋네요 공원에 갑시다"), KIRINKI_LANG_KO);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("الطقس جميل اليوم وسنذهب إلى الحديقة"), KIRINKI_LANG_AR);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("Hôm nay thời tiết rất đẹp chúng ta đi công viên."), KIRINKI_LANG_VI);
    EXPECT_EQ_INT(OverlapStitcher::detect_core12_language("ok"), KIRINKI_LANG_AUTO);
}

/* ========================================================================== */
/* Test 3: Offline ITN v2 (100% of test_offline_itn.py + extras + C ABI)      */
/* ========================================================================== */

void test_offline_itn() {
    // Percentages & decimals
    EXPECT_EQ_STR(format_offline_itn("Conversion is eighty five percent."), "Conversion is 85%.");
    EXPECT_EQ_STR(format_offline_itn("Up two point five percent."), "Up 2.5%.");
    EXPECT_EQ_STR(format_offline_itn("The ratio is two point four."), "The ratio is 2.4.");

    // Currency
    EXPECT_EQ_STR(format_offline_itn("It costs four dollars and ninety nine cents."), "It costs $4.99.");
    EXPECT_EQ_STR(format_offline_itn("Budget is twenty five thousand dollars."), "Budget is $25,000.");
    EXPECT_EQ_STR(format_offline_itn("Raised two point five million dollars."), "Raised $2.5 million.");
    EXPECT_EQ_STR(format_offline_itn("Revenue hit three million dollars."), "Revenue hit $3 million.");

    // Times, dates, versions, years
    EXPECT_EQ_STR(format_offline_itn("Meet at seven fifteen pm on November twenty second."),
                  "Meet at 7:15 PM on November 22nd.");
    EXPECT_EQ_STR(format_offline_itn("Call at six am."), "Call at 6 AM.");
    EXPECT_EQ_STR(format_offline_itn("Shipping v four point two today."), "Shipping v4.2 today.");
    EXPECT_EQ_STR(format_offline_itn("Released in twenty twenty six."), "Released in 2026.");
    EXPECT_EQ_STR(format_offline_itn("Since nineteen ninety nine."), "Since 1999.");
    EXPECT_EQ_INT(parse_number_words("twenty oh five").value_or(-1), 2005);

    // Emails & prose guards
    EXPECT_EQ_STR(format_offline_itn("Email john at gmail dot com please."), "Email john@gmail.com please.");
    EXPECT_EQ_STR(format_offline_itn("One of us will look at this point tomorrow."),
                  "One of us will look at this point tomorrow.");
    EXPECT_EQ_STR(format_offline_itn("Give me one or two minutes."), "Give me one or two minutes.");
    EXPECT_EQ_STR(format_offline_itn("Wait five minutes and send twenty five items."),
                  "Wait 5 minutes and send 25 items.");
    EXPECT_EQ_STR(format_offline_itn("Thanks a million for helping over the last two weeks."),
                  "Thanks a million for helping over the last two weeks.");

    // Phones, addresses, IDs, codes
    EXPECT_EQ_STR(format_offline_itn("Her number is three one two, five five five, zero one four seven."),
                  "Her number is (312) 555-0147.");
    EXPECT_EQ_STR(format_offline_itn("Fax is six one nine, five five five, zero one six four, starting Monday."),
                  "Fax is (619) 555-0164, starting Monday.");
    EXPECT_EQ_STR(format_offline_itn("Call five five five oh one four seven later."),
                  "Call 555-0147 later.");
    EXPECT_EQ_STR(format_offline_itn("Check invoice hash forty four twenty and pin four eight one nine."),
                  "Check invoice #4420 and pin 4819.");
    EXPECT_EQ_STR(format_offline_itn("The inspection for twelve forty Birchwood Lane is Friday at ten thirty."),
                  "The inspection for 1240 Birchwood Lane is Friday at 10:30.");
    EXPECT_EQ_STR(format_offline_itn("Addressed to two fourteen Maple Court, leave it around six."),
                  "Addressed to 214 Maple Court, leave it around 6.");
    EXPECT_EQ_STR(format_offline_itn("Return a four twenty nine from Q four version three at Terminal three."),
                  "Return a 429 from Q4 version 3 at Terminal 3.");
    EXPECT_EQ_STR(format_offline_itn("This started in build four point three on rails seven point one."),
                  "This started in build 4.3 on rails 7.1.");

    // Domains, files, titles, clock & slash guards
    EXPECT_EQ_STR(format_offline_itn("In billing dot ts check benefits dot acme dot co under budget slash twenty twenty six."),
                  "In billing.ts check benefits.acme.co under budget/2026.");
    EXPECT_EQ_STR(format_offline_itn("Booked with Doctor Okafor on Thursday at three fifteen."),
                  "Booked with Dr. Okafor on Thursday at 3:15.");
    EXPECT_EQ_STR(format_offline_itn("Running at ten miles per hour after two minutes."),
                  "Running at 10 miles per hour after 2 minutes.");
    EXPECT_EQ_STR(format_offline_itn("We need yes slash no answers."), "We need yes slash no answers.");

    // C ABI kirinki_itn_format
    char* out_c = nullptr;
    EXPECT_EQ_INT(kirinki_itn_format("Up two point five percent.", &out_c), KIRINKI_OK);
    EXPECT_TRUE(out_c != nullptr);
    if (out_c) {
        EXPECT_EQ_STR(out_c, "Up 2.5%.");
        kirinki_string_free(out_c);
    }
}

/* ========================================================================== */
/* Test 4: Edit-14M Word-Edit Logic, Guards, Chunking                         */
/* ========================================================================== */

void test_edit_logic() {
    // Label application: delete(0), identity(1), cap+orig(6), lower+orig(11), as_is+period(4)
    EXPECT_EQ_STR(
        EditRunner::apply_labels({"Yes,", "let's,", "no,", "let's", "wait", "on", "that."},
                                 {0, 0, 0, 6, 1, 1, 1}),
        "Let's wait on that."
    );
    // Preserve acronyms & I / I'm when lowercased (label 11 = lower + orig)
    EXPECT_EQ_STR(
        EditRunner::apply_labels({"I", "I'm", "API", "SQL", "Hello"},
                                 {11, 11, 11, 11, 11}),
        "I I'm API SQL hello"
    );

    // Threshold gating: p(delete)=0.60 < 0.65 -> falls back to best keep class
    float logits[16] = {0};
    logits[0] = std::log(0.60f);
    logits[1] = std::log(0.30f);
    for (int c = 2; c < 16; ++c) logits[c] = std::log(0.10f / 14.0f);
    EXPECT_EQ_INT(EditRunner::select_label_from_logits(logits, 0.65), 1);
    EXPECT_EQ_INT(EditRunner::select_label_from_logits(logits, 0.55), 0);

    // Retention guard (matches test_kirinki_edit.py)
    const std::string long_raw =
        "This is a sufficiently long dictation utterance with more than sixty alphanumeric characters total.";
    EXPECT_TRUE(EditRunner::accepts_cleanup(long_raw, long_raw));
    EXPECT_TRUE(!EditRunner::accepts_cleanup("Short.", long_raw));
    EXPECT_TRUE(EditRunner::accepts_cleanup("Buy water.", "Buy milk no wait buy water."));

    // Repair-preserving multi-window chunking (matches test_kirinki_edit.py)
    std::string filler;
    for (int i = 0; i < 14; ++i) {
        if (i > 0) filler += " ";
        filler += "This is a clean background sentence with eight words.";
    }
    const std::string text = filler + " The rate cutoff is january twenty third. Sorry, january twenty ninth. " + filler;
    const auto words = utf8_split_whitespace(text);
    const auto chunks = EditRunner::chunk_words(words, 110u);
    EXPECT_TRUE(chunks.size() >= 2u);
    bool kept_together = false;
    for (const auto& ch : chunks) {
        std::string j;
        for (size_t i = 0; i < ch.size(); ++i) {
            if (i > 0) j.push_back(' ');
            j += ch[i];
        }
        if (j.find("twenty third. Sorry, january twenty ninth.") != std::string::npos) {
            kept_together = true;
        }
    }
    EXPECT_TRUE(kept_together);
}

/* ========================================================================== */
/* Test 5: Global & 110M Runner Helpers                                       */
/* ========================================================================== */

void test_runner_helpers() {
    kbin_global_config_t gcfg{};
    gcfg.prompt_prefix_ids[0] = 13764;
    gcfg.prompt_prefix_ids[1] = 7;
    gcfg.prompt_prefix_ids[2] = 4;
    gcfg.prompt_prefix_ids[3] = 5;
    gcfg.mode_verbatim_id = 221;
    gcfg.mode_clean_id = 222;

    auto p_clean_en = GlobalRunner::make_prompt_ids(gcfg, KIRINKI_LANG_EN, KIRINKI_MODE_CLEAN);
    EXPECT_EQ_INT(p_clean_en.size(), 6u);
    EXPECT_EQ_INT(p_clean_en[0], 13764);
    EXPECT_EQ_INT(p_clean_en[4], 222);
    EXPECT_EQ_INT(p_clean_en[5], 62);

    auto p_verb_auto = GlobalRunner::make_prompt_ids(gcfg, KIRINKI_LANG_AUTO, KIRINKI_MODE_VERBATIM);
    EXPECT_EQ_INT(p_verb_auto[4], 221);
    EXPECT_EQ_INT(p_verb_auto[5], 21);

    // Repeat loop guard: 5 consecutive identical 4-grams -> true
    std::vector<int32_t> loop_ids;
    for (int i = 0; i < 4; ++i) {
        loop_ids.insert(loop_ids.end(), {10, 20, 30, 40});
    }
    EXPECT_TRUE(!GlobalRunner::detect_repeat_loop(loop_ids));
    loop_ids.insert(loop_ids.end(), {10, 20, 30, 40});
    EXPECT_TRUE(GlobalRunner::detect_repeat_loop(loop_ids));

    // Chunk slicing (5s window / 1s overlap on 9.0s -> 2 chunks: [0, 80000), [64000, 144000))
    auto r5 = GlobalRunner::slice_chunk_ranges(144000u, 5.0, 1.0);
    EXPECT_EQ_INT(r5.size(), 2u);
    EXPECT_EQ_INT(r5[0].first, 0u);
    EXPECT_EQ_INT(r5[0].second, 80000u);
    EXPECT_EQ_INT(r5[1].first, 64000u);
    EXPECT_EQ_INT(r5[1].second, 144000u);

    // 110M chunk starts (20s = 320,000 samples -> starts 0 and 208,000)
    auto s110 = En110mRunner::compute_chunk_starts(320000u, 240000u, 208000u);
    EXPECT_EQ_INT(s110.size(), 2u);
    EXPECT_EQ_INT(s110[0], 0u);
    EXPECT_EQ_INT(s110[1], 208000u);
}

/* ========================================================================== */
/* Test 6: End-to-End Synthetic Kirinki-Global through Public C ABI           */
/* ========================================================================== */

std::vector<uint8_t> build_synthetic_global_kbin() {
    SyntheticKbinBuilder b(KBIN_MODEL_KIRINKI_GLOBAL);

    constexpr uint32_t enc_d = 64, enc_h = 4, enc_dh = 16, enc_i = 128, subs_c = 16, n_mels = 16;
    constexpr uint32_t dec_d = 64, dec_h = 4, dec_kvh = 2, dec_dh = 16, dec_i = 128, vocab = 32;

    kbin_global_config_t gcfg{};
    gcfg.struct_size = sizeof(gcfg);
    gcfg.enc_hidden_size = enc_d;
    gcfg.enc_num_layers = 1;
    gcfg.enc_num_heads = enc_h;
    gcfg.enc_intermediate_size = enc_i;
    gcfg.enc_conv_kernel_size = 9;
    gcfg.enc_subsampling_factor = 8;
    gcfg.enc_subsampling_channels = subs_c;
    gcfg.enc_num_mel_bins = n_mels;
    gcfg.enc_ffn_residual_scale = 0.5f;
    gcfg.enc_rms_norm_eps = 2.44140625e-10f;
    gcfg.enc_rope_theta = 10000.0f;
    gcfg.dec_vocab_size = vocab;
    gcfg.dec_hidden_size = dec_d;
    gcfg.dec_num_layers = 1;
    gcfg.dec_num_heads = dec_h;
    gcfg.dec_num_kv_heads = dec_kvh;
    gcfg.dec_head_dim = dec_dh;
    gcfg.dec_intermediate_size = dec_i;
    gcfg.dec_cache_len = 32;
    gcfg.dec_rms_norm_eps = 2.44140625e-10f;
    gcfg.dec_rope_theta = 10000.0f;
    gcfg.decoder_start_id = 0;
    gcfg.bos_id = 1;
    gcfg.eos_id = 3;
    gcfg.pad_id = 2;
    gcfg.prompt_prefix_ids[0] = 0;
    gcfg.prompt_prefix_ids[1] = 1;
    gcfg.prompt_prefix_ids[2] = 1;
    gcfg.prompt_prefix_ids[3] = 1;
    gcfg.mode_verbatim_id = 4;
    gcfg.mode_clean_id = 5;
    b.add_asset("global.config", KBIN_ASSET_GLOBAL_CONFIG, struct_to_bytes(gcfg));

    std::vector<std::string> pieces(vocab, "\xE2\x96\x81hello");
    pieces[0] = "<start>"; pieces[1] = "<bos>"; pieces[2] = "<pad>"; pieces[3] = "<eos>";
    pieces[4] = "<|verbatim|>"; pieces[5] = "<|clean|>";
    std::vector<uint8_t> specials(vocab, 0u);
    for (int i = 0; i <= 5; ++i) specials[static_cast<size_t>(i)] = 1u;
    b.add_asset(
        "global.vocab", KBIN_ASSET_SP_VOCAB,
        make_sp_vocab_asset(pieces, specials, KBIN_SP_FLAG_BYTE_FALLBACK_HEX | KBIN_SP_FLAG_STRIP_LEADING_SPACE)
    );

    kbin_mel_frontend_header_t mel{};
    mel.struct_size = sizeof(mel);
    mel.sample_rate = 16000;
    mel.n_fft = 512;
    mel.win_length = 400;
    mel.hop_length = 160;
    mel.n_mels = n_mels;
    mel.n_freq_bins = 257;
    mel.flags = KBIN_MEL_FLAG_SLANEY_NORM | KBIN_MEL_FLAG_FEAT_LEN_FLOOR;
    mel.preemphasis = 0.97f;
    mel.log_zero_guard = 5.960464477539063e-8f;
    mel.norm_eps = 1e-5f;
    mel.fmin = 0.0f;
    mel.fmax = 8000.0f;
    mel.dither = 0.0f;
    b.add_asset("global.mel", KBIN_ASSET_MEL_FRONTEND, struct_to_bytes(mel));

    auto ones = [](size_t n) { return std::vector<float>(n, 1.0f); };
    auto zeros = [](size_t n) { return std::vector<float>(n, 0.0f); };

    // Subsampler
    b.add_fp16_tensor("enc.subs.c0.weight", {subs_c, 1, 3, 3}, zeros(subs_c * 9));
    b.add_fp16_tensor("enc.subs.c0.bias", {subs_c}, zeros(subs_c));
    b.add_fp16_tensor("enc.subs.dw1.weight", {subs_c, 1, 3, 3}, zeros(subs_c * 9));
    b.add_fp16_tensor("enc.subs.dw1.bias", {subs_c}, zeros(subs_c));
    b.add_lut_tensor("enc.subs.pw1.weight", KBIN_DTYPE_LUT4_PGC16, {subs_c, subs_c, 1, 1}, 0.01f);
    b.add_fp16_tensor("enc.subs.pw1.bias", {subs_c}, zeros(subs_c));
    b.add_fp16_tensor("enc.subs.dw2.weight", {subs_c, 1, 3, 3}, zeros(subs_c * 9));
    b.add_fp16_tensor("enc.subs.dw2.bias", {subs_c}, zeros(subs_c));
    b.add_lut_tensor("enc.subs.pw2.weight", KBIN_DTYPE_LUT4_PGC16, {subs_c, subs_c, 1, 1}, 0.01f);
    b.add_fp16_tensor("enc.subs.pw2.bias", {subs_c}, zeros(subs_c));
    b.add_lut_tensor("enc.subs.out.weight", KBIN_DTYPE_LUT4_PGC16, {enc_d, subs_c * (n_mels / 8)}, 0.01f);
    b.add_fp16_tensor("enc.subs.out.bias", {enc_d}, zeros(enc_d));

    // 1 Encoder layer
    b.add_fp16_tensor("enc.layers.0.n_ffn1.weight", {enc_d}, ones(enc_d));
    b.add_lut_tensor("enc.layers.0.ffn1.gate.weight", KBIN_DTYPE_LUT2_PGC16, {enc_i, enc_d}, 0.01f);
    b.add_fp16_tensor("enc.layers.0.ffn1.gate.bias", {enc_i}, zeros(enc_i));
    b.add_lut_tensor("enc.layers.0.ffn1.up.weight", KBIN_DTYPE_LUT2_PGC16, {enc_i, enc_d}, 0.01f);
    b.add_fp16_tensor("enc.layers.0.ffn1.up.bias", {enc_i}, zeros(enc_i));
    b.add_lut_tensor("enc.layers.0.ffn1.down.weight", KBIN_DTYPE_LUT2_PGC16, {enc_d, enc_i}, 0.01f);
    b.add_fp16_tensor("enc.layers.0.ffn1.down.bias", {enc_d}, zeros(enc_d));
    b.add_fp16_tensor("enc.layers.0.n_attn.weight", {enc_d}, ones(enc_d));
    b.add_lut_tensor("enc.layers.0.attn.q.weight", KBIN_DTYPE_LUT3_PGC16, {enc_d, enc_d}, 0.01f);
    b.add_lut_tensor("enc.layers.0.attn.k.weight", KBIN_DTYPE_LUT3_PGC16, {enc_d, enc_d}, 0.01f);
    b.add_lut_tensor("enc.layers.0.attn.v.weight", KBIN_DTYPE_LUT3_PGC16, {enc_d, enc_d}, 0.01f);
    b.add_lut_tensor("enc.layers.0.attn.o.weight", KBIN_DTYPE_LUT3_PGC16, {enc_d, enc_d}, 0.01f);
    b.add_fp16_tensor("enc.layers.0.attn.o.bias", {enc_d}, zeros(enc_d));
    b.add_fp16_tensor("enc.layers.0.attn.qn.weight", {enc_dh}, ones(enc_dh));
    b.add_fp16_tensor("enc.layers.0.attn.kn.weight", {enc_dh}, ones(enc_dh));
    b.add_fp16_tensor("enc.layers.0.n_conv.weight", {enc_d}, ones(enc_d));
    b.add_lut_tensor("enc.layers.0.conv.pw1.weight", KBIN_DTYPE_LUT3_PGC16, {2 * enc_d, enc_d, 1}, 0.01f);
    b.add_fp16_tensor("enc.layers.0.conv.pw1.bias", {2 * enc_d}, zeros(2 * enc_d));
    b.add_fp16_tensor("enc.layers.0.conv.dw.weight", {enc_d, 1, 9}, zeros(enc_d * 9), KBIN_TENSOR_FLAG_BN_FOLDED);
    b.add_fp16_tensor("enc.layers.0.conv.dw.bias", {enc_d}, zeros(enc_d));
    b.add_lut_tensor("enc.layers.0.conv.pw2.weight", KBIN_DTYPE_LUT3_PGC16, {enc_d, enc_d, 1}, 0.01f);
    b.add_fp16_tensor("enc.layers.0.conv.pw2.bias", {enc_d}, zeros(enc_d));
    b.add_fp16_tensor("enc.layers.0.n_ffn2.weight", {enc_d}, ones(enc_d));
    b.add_lut_tensor("enc.layers.0.ffn2.gate.weight", KBIN_DTYPE_LUT2_PGC16, {enc_i, enc_d}, 0.01f);
    b.add_fp16_tensor("enc.layers.0.ffn2.gate.bias", {enc_i}, zeros(enc_i));
    b.add_lut_tensor("enc.layers.0.ffn2.up.weight", KBIN_DTYPE_LUT2_PGC16, {enc_i, enc_d}, 0.01f);
    b.add_fp16_tensor("enc.layers.0.ffn2.up.bias", {enc_i}, zeros(enc_i));
    b.add_lut_tensor("enc.layers.0.ffn2.down.weight", KBIN_DTYPE_LUT2_PGC16, {enc_d, enc_i}, 0.01f);
    b.add_fp16_tensor("enc.layers.0.ffn2.down.bias", {enc_d}, zeros(enc_d));
    b.add_fp16_tensor("enc.norm.weight", {enc_d}, ones(enc_d));

    // Bridge, tied embed/lm_head (aliased!), decoder norm
    b.add_lut_tensor("dec.bridge.weight", KBIN_DTYPE_LUT3_PGC16, {dec_d, enc_d}, 0.01f);
    b.add_lut_tensor("dec.embed.weight", KBIN_DTYPE_LUT3_PGC16, {vocab, dec_d}, 0.05f);
    b.add_lut_tensor("dec.lm_head.weight", KBIN_DTYPE_LUT3_PGC16, {vocab, dec_d}, 0.05f, 0u, "dec.embed.weight");
    b.add_fp16_tensor("dec.norm.weight", {dec_d}, ones(dec_d));

    // 1 Decoder layer
    b.add_fp16_tensor("dec.layers.0.n_sa.weight", {dec_d}, ones(dec_d));
    b.add_lut_tensor("dec.layers.0.sa.q.weight", KBIN_DTYPE_LUT3_PGC16, {dec_d, dec_d}, 0.01f);
    b.add_lut_tensor("dec.layers.0.sa.k.weight", KBIN_DTYPE_LUT3_PGC16, {dec_kvh * dec_dh, dec_d}, 0.01f);
    b.add_lut_tensor("dec.layers.0.sa.v.weight", KBIN_DTYPE_LUT3_PGC16, {dec_kvh * dec_dh, dec_d}, 0.01f);
    b.add_lut_tensor("dec.layers.0.sa.o.weight", KBIN_DTYPE_LUT3_PGC16, {dec_d, dec_d}, 0.01f);
    b.add_fp16_tensor("dec.layers.0.sa.qn.weight", {dec_dh}, ones(dec_dh));
    b.add_fp16_tensor("dec.layers.0.sa.kn.weight", {dec_dh}, ones(dec_dh));
    b.add_fp16_tensor("dec.layers.0.n_ca.weight", {dec_d}, ones(dec_d));
    b.add_lut_tensor("dec.layers.0.ca.q.weight", KBIN_DTYPE_LUT3_PGC16, {dec_d, dec_d}, 0.01f);
    b.add_lut_tensor("dec.layers.0.ca.k.weight", KBIN_DTYPE_LUT3_PGC16, {dec_d, dec_d}, 0.01f);
    b.add_lut_tensor("dec.layers.0.ca.v.weight", KBIN_DTYPE_LUT3_PGC16, {dec_d, dec_d}, 0.01f);
    b.add_lut_tensor("dec.layers.0.ca.o.weight", KBIN_DTYPE_LUT3_PGC16, {dec_d, dec_d}, 0.01f);
    b.add_fp16_tensor("dec.layers.0.ca.qn.weight", {dec_dh}, ones(dec_dh));
    b.add_fp16_tensor("dec.layers.0.ca.kn.weight", {dec_dh}, ones(dec_dh));
    b.add_fp16_tensor("dec.layers.0.n_mlp.weight", {dec_d}, ones(dec_d));
    b.add_lut_tensor("dec.layers.0.mlp.gate.weight", KBIN_DTYPE_LUT3_PGC16, {dec_i, dec_d}, 0.01f);
    b.add_lut_tensor("dec.layers.0.mlp.up.weight", KBIN_DTYPE_LUT3_PGC16, {dec_i, dec_d}, 0.01f);
    b.add_lut_tensor("dec.layers.0.mlp.down.weight", KBIN_DTYPE_LUT3_PGC16, {dec_d, dec_i}, 0.01f);

    return b.build();
}

struct LidProbe {
    int calls = 0;
};

kirinki_language_t test_lid_cb(const char* /*chunk1*/, void* ud) {
    auto* p = static_cast<LidProbe*>(ud);
    ++p->calls;
    return KIRINKI_LANG_FR;
}

void test_synthetic_global_c_api() {
    auto blob = build_synthetic_global_kbin();
    // Ensure 64-byte aligned buffer for open_memory
    void* aligned_mem = nullptr;
    EXPECT_EQ_INT(posix_memalign(&aligned_mem, KBIN_ALIGNMENT, blob.size()), 0);
    std::memcpy(aligned_mem, blob.data(), blob.size());

    kirinki_config_t cfg = kirinki_config_default();
    cfg.profile = KIRINKI_PROFILE_KEYBOARD_RESIDENT_5S;
    cfg.verify_checksum = 1u;
    cfg.num_threads = 2;

    // Model mismatch check: opening Global blob as 110M must fail with MODEL_MISMATCH
    kirinki_110m_t* wrong_h = nullptr;
    EXPECT_EQ_INT(kirinki_110m_open_memory(aligned_mem, blob.size(), &cfg, &wrong_h), KIRINKI_ERR_MODEL_MISMATCH);
    EXPECT_TRUE(wrong_h == nullptr);
    EXPECT_TRUE(std::strlen(kirinki_last_error()) > 0u);

    // Valid open clears kirinki_last_error()
    kirinki_global_t* g = nullptr;
    EXPECT_EQ_INT(kirinki_global_open_memory(aligned_mem, blob.size(), &cfg, &g), KIRINKI_OK);
    EXPECT_TRUE(g != nullptr);
    EXPECT_EQ_STR(kirinki_last_error(), "");

    kirinki_memory_stats_t mstats{};
    EXPECT_EQ_INT(kirinki_global_memory_stats(g, &mstats), KIRINKI_OK);
    EXPECT_TRUE(mstats.scratch_heap_bytes > 0u);

    // 6.0 s synthetic sine wave -> 2 chunks in 5s keyboard mode -> invokes LID callback after Chunk 1!
    std::vector<float> pcm(96000u, 0.0f);
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.05f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(i) / 16000.0f);
    }
    LidProbe probe{};
    kirinki_global_options_t opts = kirinki_global_options_default();
    opts.language = KIRINKI_LANG_AUTO;
    opts.mode = KIRINKI_MODE_CLEAN;
    opts.lid_callback = &test_lid_cb;
    opts.lid_user_data = &probe;
    opts.return_token_ids = 1u;

    kirinki_result_t res{};
    EXPECT_EQ_INT(kirinki_global_transcribe_f32(g, pcm.data(), pcm.size(), &opts, &res), KIRINKI_OK);
    EXPECT_EQ_INT(res.num_chunks, 2);
    EXPECT_EQ_INT(probe.calls, 1);
    EXPECT_EQ_INT(res.language, KIRINKI_LANG_FR);
    EXPECT_TRUE(res.text != nullptr);
    EXPECT_TRUE(res.raw_text != nullptr);
    EXPECT_TRUE(res.timings.total_ms >= 0.0);
    kirinki_result_free(&res);
    kirinki_result_free(&res);  // Idempotent double-free safety

    // Single-chunk API + i16 API
    std::vector<int16_t> pcm16(16000u, 100);
    EXPECT_EQ_INT(kirinki_global_transcribe_i16(g, pcm16.data(), pcm16.size(), nullptr, &res), KIRINKI_OK);
    EXPECT_EQ_INT(res.num_chunks, 1);
    kirinki_result_free(&res);

    EXPECT_EQ_INT(
        kirinki_global_transcribe_chunk_f32(g, pcm.data(), 16000u, KIRINKI_LANG_EN, KIRINKI_MODE_VERBATIM, 1u, 0u, &res),
        KIRINKI_OK
    );
    EXPECT_EQ_INT(res.num_chunks, 1);
    EXPECT_EQ_INT(res.mode, KIRINKI_MODE_VERBATIM);
    kirinki_result_free(&res);

    kirinki_global_destroy(g);

    // Corrupted checksum check
    static_cast<uint8_t*>(aligned_mem)[blob.size() - 1u] ^= 0x5Au;
    EXPECT_EQ_INT(kirinki_global_open_memory(aligned_mem, blob.size(), &cfg, &g), KIRINKI_ERR_CHECKSUM_MISMATCH);
    EXPECT_TRUE(g == nullptr);
    std::free(aligned_mem);
}

/* ========================================================================== */
/* Test 7: End-to-End Synthetic 110M + Edit-14M Bundle through Public C ABI   */
/* ========================================================================== */

std::vector<uint8_t> build_synthetic_110m_edit_bundle() {
    SyntheticKbinBuilder b(KBIN_MODEL_KIRINKI_110M_EDIT_BUNDLE, KBIN_FLAG_HAS_EDIT_14M);

    // ---- Tiny 110M ASR ----
    constexpr uint32_t n_mels = 16, subs_c = 16, d_model = 64, n_heads = 4, dh = 16, ffn_d = 128;
    constexpr uint32_t vocab = 32, blank_id = 32, pred_h = 64, joint_h = 64, pos_len = 375;

    kbin_110m_config_t acfg{};
    acfg.struct_size = sizeof(acfg);
    acfg.sample_rate = 16000;
    acfg.max_audio_samples = 240000;
    acfg.chunk_step_samples = 208000;
    acfg.enc_feat_in = n_mels;
    acfg.enc_d_model = d_model;
    acfg.enc_num_layers = 1;
    acfg.enc_num_heads = n_heads;
    acfg.enc_ffn_dim = ffn_d;
    acfg.enc_conv_kernel_size = 9;
    acfg.enc_subsampling_factor = 8;
    acfg.enc_subsampling_channels = subs_c;
    acfg.enc_layer_norm_eps = 1e-5f;
    acfg.enc_ffn_residual_scale = 0.5f;
    acfg.frame_duration_sec = 0.08f;
    acfg.enc_flags = 2u;  // untie_biases=1, xscaling=0
    acfg.vocab_size = vocab;
    acfg.blank_id = blank_id;
    acfg.dec_pred_layers = 1;
    acfg.dec_pred_hidden = pred_h;
    acfg.joint_hidden = joint_h;
    acfg.num_tdt_durations = 5;
    for (uint32_t i = 0; i < 5; ++i) acfg.tdt_durations[i] = i;
    acfg.max_symbols_per_step = 10;
    acfg.enc_pos_proj_len = pos_len;
    b.add_asset("asr.config", KBIN_ASSET_110M_CONFIG, struct_to_bytes(acfg));

    std::vector<std::string> asr_pieces(vocab, "\xE2\x96\x81test");
    asr_pieces[1] = "\xE2\x96\x81two";
    asr_pieces[2] = "\xE2\x96\x81percent";
    b.add_asset("asr.vocab", KBIN_ASSET_SP_VOCAB, make_sp_vocab_asset(asr_pieces, std::vector<uint8_t>(vocab, 0u), 0u));

    kbin_mel_frontend_header_t mel{};
    mel.struct_size = sizeof(mel);
    mel.sample_rate = 16000;
    mel.n_fft = 512;
    mel.win_length = 400;
    mel.hop_length = 160;
    mel.n_mels = n_mels;
    mel.n_freq_bins = 257;
    mel.flags = KBIN_MEL_FLAG_SLANEY_NORM | KBIN_MEL_FLAG_REFLECT_PAD;
    mel.preemphasis = 0.97f;
    mel.log_zero_guard = 5.960464477539063e-8f;
    mel.norm_eps = 1e-5f;
    mel.fmin = 0.0f;
    mel.fmax = 8000.0f;
    mel.dither = 0.0f;
    b.add_asset("asr.mel", KBIN_ASSET_MEL_FRONTEND, struct_to_bytes(mel));

    auto ones = [](size_t n) { return std::vector<float>(n, 1.0f); };
    auto zeros = [](size_t n) { return std::vector<float>(n, 0.0f); };

    // Subsampler
    b.add_fp16_tensor("asr.enc.subs.c0.weight", {subs_c, 1, 3, 3}, zeros(subs_c * 9));
    b.add_fp16_tensor("asr.enc.subs.c0.bias", {subs_c}, zeros(subs_c));
    b.add_fp16_tensor("asr.enc.subs.dw1.weight", {subs_c, 1, 3, 3}, zeros(subs_c * 9));
    b.add_fp16_tensor("asr.enc.subs.dw1.bias", {subs_c}, zeros(subs_c));
    b.add_lut_tensor("asr.enc.subs.pw1.weight", KBIN_DTYPE_LUT6_PGC16, {subs_c, subs_c, 1, 1}, 0.01f);
    b.add_fp16_tensor("asr.enc.subs.pw1.bias", {subs_c}, zeros(subs_c));
    b.add_fp16_tensor("asr.enc.subs.dw2.weight", {subs_c, 1, 3, 3}, zeros(subs_c * 9));
    b.add_fp16_tensor("asr.enc.subs.dw2.bias", {subs_c}, zeros(subs_c));
    b.add_lut_tensor("asr.enc.subs.pw2.weight", KBIN_DTYPE_LUT6_PGC16, {subs_c, subs_c, 1, 1}, 0.01f);
    b.add_fp16_tensor("asr.enc.subs.pw2.bias", {subs_c}, zeros(subs_c));
    b.add_lut_tensor("asr.enc.subs.out.weight", KBIN_DTYPE_LUT6_PGC16, {d_model, subs_c * (n_mels / 8)}, 0.01f);
    b.add_fp16_tensor("asr.enc.subs.out.bias", {d_model}, zeros(d_model));

    // 1 FastConformer layer
    b.add_fp16_tensor("asr.enc.layers.0.norm_ffn1.weight", {d_model}, ones(d_model));
    b.add_fp16_tensor("asr.enc.layers.0.norm_ffn1.bias", {d_model}, zeros(d_model));
    b.add_lut_tensor("asr.enc.layers.0.ffn1.linear1.weight", KBIN_DTYPE_LUT4_PGC16, {ffn_d, d_model}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.ffn1.linear1.bias", {ffn_d}, zeros(ffn_d));
    b.add_lut_tensor("asr.enc.layers.0.ffn1.linear2.weight", KBIN_DTYPE_LUT4_PGC16, {d_model, ffn_d}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.ffn1.linear2.bias", {d_model}, zeros(d_model));
    b.add_fp16_tensor("asr.enc.layers.0.norm_self_att.weight", {d_model}, ones(d_model));
    b.add_fp16_tensor("asr.enc.layers.0.norm_self_att.bias", {d_model}, zeros(d_model));
    b.add_lut_tensor("asr.enc.layers.0.self_attn.q.weight", KBIN_DTYPE_LUT4_PGC16, {d_model, d_model}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.self_attn.q.bias", {d_model}, zeros(d_model));
    b.add_lut_tensor("asr.enc.layers.0.self_attn.k.weight", KBIN_DTYPE_LUT4_PGC16, {d_model, d_model}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.self_attn.k.bias", {d_model}, zeros(d_model));
    b.add_lut_tensor("asr.enc.layers.0.self_attn.v.weight", KBIN_DTYPE_LUT4_PGC16, {d_model, d_model}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.self_attn.v.bias", {d_model}, zeros(d_model));
    b.add_lut_tensor("asr.enc.layers.0.self_attn.o.weight", KBIN_DTYPE_LUT4_PGC16, {d_model, d_model}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.self_attn.o.bias", {d_model}, zeros(d_model));
    b.add_fp16_tensor("asr.enc.layers.0.self_attn.pos_proj", {n_heads, dh, pos_len}, zeros(n_heads * dh * pos_len));
    b.add_fp16_tensor("asr.enc.layers.0.self_attn.pos_bias_u", {n_heads, dh}, zeros(n_heads * dh));
    b.add_fp16_tensor("asr.enc.layers.0.self_attn.pos_bias_v", {n_heads, dh}, zeros(n_heads * dh));
    b.add_fp16_tensor("asr.enc.layers.0.norm_conv.weight", {d_model}, ones(d_model));
    b.add_fp16_tensor("asr.enc.layers.0.norm_conv.bias", {d_model}, zeros(d_model));
    b.add_lut_tensor("asr.enc.layers.0.conv.pw1.weight", KBIN_DTYPE_LUT6_PGC16, {2 * d_model, d_model, 1}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.conv.pw1.bias", {2 * d_model}, zeros(2 * d_model));
    b.add_fp16_tensor("asr.enc.layers.0.conv.dw.weight", {d_model, 1, 9}, zeros(d_model * 9), KBIN_TENSOR_FLAG_BN_FOLDED);
    b.add_fp16_tensor("asr.enc.layers.0.conv.dw.bias", {d_model}, zeros(d_model));
    b.add_lut_tensor("asr.enc.layers.0.conv.pw2.weight", KBIN_DTYPE_LUT6_PGC16, {d_model, d_model, 1}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.conv.pw2.bias", {d_model}, zeros(d_model));
    b.add_fp16_tensor("asr.enc.layers.0.norm_ffn2.weight", {d_model}, ones(d_model));
    b.add_fp16_tensor("asr.enc.layers.0.norm_ffn2.bias", {d_model}, zeros(d_model));
    b.add_lut_tensor("asr.enc.layers.0.ffn2.linear1.weight", KBIN_DTYPE_LUT4_PGC16, {ffn_d, d_model}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.ffn2.linear1.bias", {ffn_d}, zeros(ffn_d));
    b.add_lut_tensor("asr.enc.layers.0.ffn2.linear2.weight", KBIN_DTYPE_LUT4_PGC16, {d_model, ffn_d}, 0.01f);
    b.add_fp16_tensor("asr.enc.layers.0.ffn2.linear2.bias", {d_model}, zeros(d_model));
    b.add_fp16_tensor("asr.enc.layers.0.norm_out.weight", {d_model}, ones(d_model));
    b.add_fp16_tensor("asr.enc.layers.0.norm_out.bias", {d_model}, zeros(d_model));

    // LSTM + Lean Joint (INT8_SYM_PC, including non-16-divisible [33, 64] & [38, 64]!)
    b.add_int8_tensor("asr.dec.embed.weight", vocab + 1u, pred_h, 0.01f, 1);
    b.add_int8_tensor("asr.dec.lstm.weight_ih", 4u * pred_h, pred_h, 0.01f, 1, KBIN_TENSOR_FLAG_LSTM_IFGO);
    b.add_int8_tensor("asr.dec.lstm.weight_hh", 4u * pred_h, pred_h, 0.01f, 1, KBIN_TENSOR_FLAG_LSTM_IFGO);
    b.add_fp16_tensor("asr.dec.lstm.bias", {4u * pred_h}, zeros(4u * pred_h), KBIN_TENSOR_FLAG_LSTM_IFGO);
    b.add_int8_tensor("asr.joint.enc.weight", joint_h, d_model, 0.01f, 1);
    b.add_fp16_tensor("asr.joint.enc.bias", {joint_h}, zeros(joint_h));
    b.add_int8_tensor("asr.joint.pred.weight", joint_h, pred_h, 0.01f, 1);
    b.add_fp16_tensor("asr.joint.pred.bias", {joint_h}, zeros(joint_h));
    // Bias joint output to emit blank (id=32) + duration 1 (idx=1 -> slot 34) cleanly
    const uint32_t joint_out_dim = vocab + 1u + 5u;
    std::vector<float> jout_b(joint_out_dim, 0.0f);
    jout_b[blank_id] = 5.0f;
    jout_b[vocab + 1u + 1u] = 5.0f;
    b.add_int8_tensor("asr.joint.out.weight", joint_out_dim, joint_h, 0.001f, 0);
    b.add_fp16_tensor("asr.joint.out.bias", {joint_out_dim}, jout_b);

    // ---- Tiny Edit-14M (1L ELECTRA) ----
    constexpr uint32_t e_vocab = 16, e_d_emb = 32, e_d_hid = 64, e_h = 4, e_ffn = 128, e_seq = 32;
    kbin_edit_config_t ecfg{};
    ecfg.struct_size = sizeof(ecfg);
    ecfg.vocab_size = e_vocab;
    ecfg.padded_vocab_size = e_vocab;
    ecfg.embedding_size = e_d_emb;
    ecfg.hidden_size = e_d_hid;
    ecfg.num_layers = 1;
    ecfg.num_heads = e_h;
    ecfg.intermediate_size = e_ffn;
    ecfg.max_position_embeddings = e_seq;
    ecfg.type_vocab_size = 1;
    ecfg.seq_len = e_seq;
    ecfg.num_labels = 16;
    ecfg.layer_norm_eps = 1e-12f;
    ecfg.default_delete_threshold = 0.65f;
    ecfg.retention_min_alnum = 60;
    ecfg.retention_min_share = 0.50f;
    b.add_asset("edit.config", KBIN_ASSET_EDIT_CONFIG, struct_to_bytes(ecfg));

    const std::vector<std::string> edit_vocab = {
        "[PAD]", "[UNK]", "[CLS]", "[SEP]",
        "up", "two", "point", "five", "percent", ".", "um", "hello", "world", ",", "?", "!"
    };
    b.add_asset("edit.vocab", KBIN_ASSET_WORDPIECE_VOCAB, make_wp_vocab_asset(edit_vocab, 0, 1, 2, 3));

    b.add_lut_tensor("edit.emb.word.weight", KBIN_DTYPE_LUT4_PGC16, {e_vocab, e_d_emb}, 0.01f);
    b.add_fp16_tensor("edit.emb.pos.weight", {e_seq, e_d_emb}, zeros(e_seq * e_d_emb));
    b.add_fp16_tensor("edit.emb.tok_type.weight", {1, e_d_emb}, zeros(e_d_emb));
    b.add_fp16_tensor("edit.emb.norm.weight", {e_d_emb}, ones(e_d_emb));
    b.add_fp16_tensor("edit.emb.norm.bias", {e_d_emb}, zeros(e_d_emb));
    b.add_lut_tensor("edit.emb.proj.weight", KBIN_DTYPE_LUT4_PGC16, {e_d_hid, e_d_emb}, 0.01f);
    b.add_fp16_tensor("edit.emb.proj.bias", {e_d_hid}, zeros(e_d_hid));
    b.add_lut_tensor("edit.layers.0.attn.q.weight", KBIN_DTYPE_LUT4_PGC16, {e_d_hid, e_d_hid}, 0.01f);
    b.add_fp16_tensor("edit.layers.0.attn.q.bias", {e_d_hid}, zeros(e_d_hid));
    b.add_lut_tensor("edit.layers.0.attn.k.weight", KBIN_DTYPE_LUT4_PGC16, {e_d_hid, e_d_hid}, 0.01f);
    b.add_fp16_tensor("edit.layers.0.attn.k.bias", {e_d_hid}, zeros(e_d_hid));
    b.add_lut_tensor("edit.layers.0.attn.v.weight", KBIN_DTYPE_LUT4_PGC16, {e_d_hid, e_d_hid}, 0.01f);
    b.add_fp16_tensor("edit.layers.0.attn.v.bias", {e_d_hid}, zeros(e_d_hid));
    b.add_lut_tensor("edit.layers.0.attn.o.weight", KBIN_DTYPE_LUT4_PGC16, {e_d_hid, e_d_hid}, 0.01f);
    b.add_fp16_tensor("edit.layers.0.attn.o.bias", {e_d_hid}, zeros(e_d_hid));
    b.add_fp16_tensor("edit.layers.0.attn.norm.weight", {e_d_hid}, ones(e_d_hid));
    b.add_fp16_tensor("edit.layers.0.attn.norm.bias", {e_d_hid}, zeros(e_d_hid));
    b.add_lut_tensor("edit.layers.0.ffn.inter.weight", KBIN_DTYPE_LUT4_PGC16, {e_ffn, e_d_hid}, 0.01f);
    b.add_fp16_tensor("edit.layers.0.ffn.inter.bias", {e_ffn}, zeros(e_ffn));
    b.add_lut_tensor("edit.layers.0.ffn.out.weight", KBIN_DTYPE_LUT4_PGC16, {e_d_hid, e_ffn}, 0.01f);
    b.add_fp16_tensor("edit.layers.0.ffn.out.bias", {e_d_hid}, zeros(e_d_hid));
    b.add_fp16_tensor("edit.layers.0.ffn.norm.weight", {e_d_hid}, ones(e_d_hid));
    b.add_fp16_tensor("edit.layers.0.ffn.norm.bias", {e_d_hid}, zeros(e_d_hid));
    // Classifier biased strongly toward LABEL_KEEP_IDENTITY (1)
    std::vector<float> cls_b(16, 0.0f);
    cls_b[1] = 8.0f;
    b.add_lut_tensor("edit.classifier.weight", KBIN_DTYPE_LUT4_PGC16, {16, e_d_hid}, 0.0f);
    b.add_fp16_tensor("edit.classifier.bias", {16}, cls_b);

    return b.build();
}

void test_synthetic_110m_and_edit_c_api() {
    auto blob = build_synthetic_110m_edit_bundle();
    void* aligned_mem = nullptr;
    EXPECT_EQ_INT(posix_memalign(&aligned_mem, KBIN_ALIGNMENT, blob.size()), 0);
    std::memcpy(aligned_mem, blob.data(), blob.size());

    kirinki_config_t cfg = kirinki_config_default();
    cfg.verify_checksum = 1u;
    cfg.num_threads = 2;

    // 1) Open as Kirinki-110M + embedded Edit-14M
    kirinki_110m_t* m110 = nullptr;
    EXPECT_EQ_INT(kirinki_110m_open_memory(aligned_mem, blob.size(), &cfg, &m110), KIRINKI_OK);
    EXPECT_TRUE(m110 != nullptr);

    std::vector<float> pcm(32000u, 0.02f);
    kirinki_result_t res{};
    EXPECT_EQ_INT(kirinki_110m_transcribe_f32(m110, pcm.data(), pcm.size(), nullptr, &res), KIRINKI_OK);
    EXPECT_EQ_INT(res.language, KIRINKI_LANG_EN);
    EXPECT_EQ_INT(res.num_chunks, 1);
    EXPECT_TRUE(res.text != nullptr);
    kirinki_result_free(&res);

    kirinki_memory_stats_t ms110{};
    EXPECT_EQ_INT(kirinki_110m_memory_stats(m110, &ms110), KIRINKI_OK);
    EXPECT_TRUE(ms110.scratch_heap_bytes > 0u);
    kirinki_110m_destroy(m110);

    // 2) Open the EXACT SAME combined bundle as standalone Kirinki-Edit-14M
    kirinki_edit_t* ed = nullptr;
    EXPECT_EQ_INT(kirinki_edit_open_memory(aligned_mem, blob.size(), &cfg, &ed), KIRINKI_OK);
    EXPECT_TRUE(ed != nullptr);

    kirinki_edit_result_t eres{};
    EXPECT_EQ_INT(kirinki_edit_run(ed, "Up two point five percent.", 0.0f, 1u, &eres), KIRINKI_OK);
    EXPECT_TRUE(eres.text != nullptr);
    if (eres.text) {
        EXPECT_EQ_STR(eres.text, "Up 2.5%.");
    }
    EXPECT_EQ_INT(eres.num_chunks, 1);
    EXPECT_EQ_INT(eres.guard_reverted, 0);
    kirinki_edit_result_free(&eres);

    kirinki_edit_destroy(ed);
    std::free(aligned_mem);
}

/* ========================================================================== */
/* Test 8: C ABI Diagnostics, Language Helpers & Invalid-Arg Checks           */
/* ========================================================================== */

void test_c_api_diagnostics() {
    EXPECT_EQ_STR(kirinki_version(), "1.0.0");
    EXPECT_EQ_STR(kirinki_status_string(KIRINKI_OK), "KIRINKI_OK");

    // Accepts uninitialized out_info (a23ff2f contract)
    kirinki_isa_info_t info;
    std::memset(&info, 0xCC, sizeof(info));
    EXPECT_EQ_INT(kirinki_isa_info(&info), KIRINKI_OK);
    EXPECT_EQ_INT(info.struct_size, sizeof(kirinki_isa_info_t));
    EXPECT_TRUE(info.cpu_cores_total >= 1u);
    EXPECT_TRUE(info.isa_name != nullptr && std::strlen(info.isa_name) > 0u);
    EXPECT_EQ_INT(kirinki_isa_info(nullptr), KIRINKI_ERR_INVALID_ARG);

    // Language helpers
    EXPECT_EQ_INT(kirinki_language_from_code(nullptr), KIRINKI_LANG_AUTO);
    EXPECT_EQ_INT(kirinki_language_from_code(""), KIRINKI_LANG_AUTO);
    EXPECT_EQ_INT(kirinki_language_from_code("auto"), KIRINKI_LANG_AUTO);
    EXPECT_EQ_INT(kirinki_language_from_code("EN-US"), KIRINKI_LANG_EN);
    EXPECT_EQ_INT(kirinki_language_from_code("zh-Hans"), KIRINKI_LANG_ZH);
    EXPECT_EQ_INT(kirinki_language_from_code("xx"), KIRINKI_LANG_INVALID);
    EXPECT_EQ_STR(kirinki_language_code(KIRINKI_LANG_VI), "vi");
    EXPECT_TRUE(kirinki_language_code(KIRINKI_LANG_INVALID) == nullptr);
    EXPECT_EQ_INT(kirinki_language_prompt_token_id(KIRINKI_LANG_EN), 62);
    EXPECT_EQ_INT(kirinki_language_prompt_token_id(KIRINKI_LANG_AUTO), 21);
    EXPECT_EQ_INT(kirinki_language_prompt_token_id(KIRINKI_LANG_INVALID), -1);

    // Bad struct_size rejection
    kirinki_config_t bad_cfg = kirinki_config_default();
    bad_cfg.struct_size = 4u;
    kirinki_global_t* g = nullptr;
    EXPECT_EQ_INT(kirinki_global_open("/nonexistent.kbin", &bad_cfg, &g), KIRINKI_ERR_INVALID_ARG);
    EXPECT_TRUE(std::strlen(kirinki_last_error()) > 0u);
}

}  // namespace

int main() {
    test_tokenizers();
    test_overlap_stitcher_and_lid();
    test_offline_itn();
    test_edit_logic();
    test_runner_helpers();
    test_synthetic_global_c_api();
    test_synthetic_110m_and_edit_c_api();
    test_c_api_diagnostics();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d assertion(s) failed in test_models\n", g_failures);
        return 1;
    }
    std::printf("PASS: all test_models suites succeeded (0 failures)\n");
    return 0;
}
