/*
 * tokenizer.h — Zero-copy SentencePiece decoder & mmap WordPiece tokenizer
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_TOKENIZER_H
#define KIRINKI_TOKENIZER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "kbin_format.h"

namespace kirinki {

/**
 * Zero-copy SentencePiece decode table backed directly by a `.kbin`
 * `KBIN_ASSET_SP_VOCAB` mmap payload (or an in-memory buffer for unit tests).
 *
 * Supports both:
 *   - Kirinki-Global (`16,384` vocab, `<0xXX>` UTF-8 byte fallback, leading space strip)
 *   - Kirinki-110M   (`1,024` vocab, SentencePiece ▁ -> space with whitespace collapse)
 */
class SentencePieceDecoder {
public:
    SentencePieceDecoder() = default;

    /** Bind to an mmap'd `KBIN_ASSET_SP_VOCAB` asset slice (caller keeps memory alive). */
    bool init_from_kbin_asset(const uint8_t* data, size_t size, std::string* err = nullptr);

    /** Build an in-memory decoder from piece strings (primarily for unit tests). */
    void init_from_pieces(
        const std::vector<std::string>& pieces,
        const std::vector<uint8_t>& is_special,
        uint32_t flags = KBIN_SP_FLAG_BYTE_FALLBACK_HEX | KBIN_SP_FLAG_STRIP_LEADING_SPACE
    );

    bool valid() const noexcept { return vocab_size_ > 0; }
    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t flags() const noexcept { return flags_; }

    bool is_special(int32_t id) const noexcept;
    std::string_view piece(int32_t id) const noexcept;

    /**
     * Decode token IDs using Kirinki-Global rules (skips special IDs, expands `<0xXX>`
     * hex byte fallback when flagged, replaces U+2581 with ASCII space, strips leading
     * space when flagged, trims leading/trailing whitespace, replaces invalid UTF-8 with U+FFFD).
     */
    std::string decode(const int32_t* ids, size_t count) const;
    std::string decode(const std::vector<int32_t>& ids) const {
        return decode(ids.data(), ids.size());
    }

    /**
     * Decode token IDs using Kirinki-110M rules (concatenates non-special pieces,
     * replaces U+2581 with space, collapses runs of whitespace to a single space, trims).
     */
    std::string decode_collapse_ws(const int32_t* ids, size_t count) const;
    std::string decode_collapse_ws(const std::vector<int32_t>& ids) const {
        return decode_collapse_ws(ids.data(), ids.size());
    }

private:
    uint32_t vocab_size_ = 0;
    uint32_t flags_ = 0;
    const uint8_t* is_special_ = nullptr;
    const uint32_t* piece_offsets_ = nullptr;
    const uint8_t* utf8_blob_ = nullptr;
    uint32_t text_bytes_ = 0;

    // Optional owned backing storage used only by init_from_pieces()
    std::vector<uint8_t> owned_blob_;
};

/**
 * Zero-heap mmap uncased BERT / ELECTRA WordPiece tokenizer backed directly by a
 * `.kbin` `KBIN_ASSET_WORDPIECE_VOCAB` asset (pre-sorted UTF-8 index for O(log V)
 * binary search with zero per-token heap tables).
 */
class WordPieceTokenizer {
public:
    WordPieceTokenizer() = default;

    /** Bind to an mmap'd `KBIN_ASSET_WORDPIECE_VOCAB` asset slice (caller keeps memory alive). */
    bool init_from_kbin_asset(const uint8_t* data, size_t size, std::string* err = nullptr);

    /** Build an in-memory WordPiece vocab (primarily for unit tests). */
    void init_from_vocab(
        const std::vector<std::string>& vocab,
        uint32_t pad_id = 0,
        uint32_t unk_id = 100,
        uint32_t cls_id = 101,
        uint32_t sep_id = 102
    );

    bool valid() const noexcept { return vocab_size_ > 0; }
    uint32_t vocab_size() const noexcept { return vocab_size_; }
    int32_t pad_id() const noexcept { return static_cast<int32_t>(pad_id_); }
    int32_t unk_id() const noexcept { return static_cast<int32_t>(unk_id_); }
    int32_t cls_id() const noexcept { return static_cast<int32_t>(cls_id_); }
    int32_t sep_id() const noexcept { return static_cast<int32_t>(sep_id_); }

    /** O(log V) mmap binary search; returns token ID or -1 if absent. */
    int32_t lookup(std::string_view token) const noexcept;

    /** Return token string for an ID (empty if out of bounds). */
    std::string_view token_for_id(uint32_t id) const noexcept;

    /**
     * Uncased BERT basic tokenizer for a single whitespace-delimited word:
     * lowercases, strips accents (NFD Mn removal), strips control/whitespace/0/0xFFFD,
     * and splits BERT punctuation into standalone tokens.
     */
    static std::vector<std::string> basic_tokenize_word(std::string_view word);

    /** Greedy longest-match-first WordPiece subword tokenization of a basic token. */
    void tokenize_subtoken(std::string_view token, std::vector<int32_t>& out) const;

    /**
     * Encode whitespace words into fixed-length `seq_len` `[CLS] ... [SEP] [PAD]...` arrays,
     * recording the first subword position in `[1 .. seq_len-2]` for each input word (or -1).
     */
    void encode_words(
        const std::vector<std::string>& words,
        int32_t seq_len,
        std::vector<int32_t>& out_input_ids,
        std::vector<int32_t>& out_attention_mask,
        std::vector<int32_t>& out_word_first_pos
    ) const;

private:
    uint32_t vocab_size_ = 0;
    uint32_t pad_id_ = 0;
    uint32_t unk_id_ = 100;
    uint32_t cls_id_ = 101;
    uint32_t sep_id_ = 102;

    const uint32_t* id_offsets_ = nullptr;
    const uint32_t* sorted_ids_ = nullptr;
    const uint8_t* utf8_blob_ = nullptr;
    uint32_t text_bytes_ = 0;

    std::vector<uint8_t> owned_blob_;
};

/* ========================================================================== */
/* Shared lightweight UTF-8 / Unicode helpers (used across tokenizer & stitch) */
/* ========================================================================== */

/** Decode one UTF-8 codepoint starting at `s[pos]`, advancing `pos`. Invalid bytes yield U+FFFD. */
uint32_t utf8_decode_next(std::string_view s, size_t& pos) noexcept;

/** Append one Unicode scalar value as UTF-8 bytes into `out`. */
void utf8_append(std::string& out, uint32_t cp);

/** Sanitize raw byte buffer into valid UTF-8 (replacing invalid sequences with U+FFFD). */
std::string utf8_sanitize(const uint8_t* data, size_t len);

/** True if `cp` is Unicode whitespace (ASCII whitespace + common Unicode spaces). */
bool unicode_is_whitespace(uint32_t cp) noexcept;

/** True if `cp` is Unicode punctuation (General Category P*). */
bool unicode_is_punctuation(uint32_t cp) noexcept;

/** True if `cp` is Unicode symbol (General Category S*). */
bool unicode_is_symbol(uint32_t cp) noexcept;

/** True if `cp` is Unicode control character (Cc / Cf relevant for BERT basic tokenizer). */
bool unicode_is_control(uint32_t cp) noexcept;

/** True if `cp` is Unicode nonspacing combining mark (Mn). */
bool unicode_is_nonspacing_mark(uint32_t cp) noexcept;

/** True if `cp` is alphanumeric (ASCII/Latin/Cyrillic/Greek/Arabic/CJK/Hangul/digits). */
bool unicode_is_alnum(uint32_t cp) noexcept;

/** Simple Unicode lowercase mapping (ASCII + Latin-1/Ext + Greek + Cyrillic + Vietnamese). */
uint32_t unicode_to_lower(uint32_t cp) noexcept;

/** Simple Unicode uppercase mapping (ASCII + Latin-1/Ext + Greek + Cyrillic + Vietnamese). */
uint32_t unicode_to_upper(uint32_t cp) noexcept;

/**
 * Strip diacritics from a lowercased codepoint (NFD base character extraction for
 * Latin-1, Latin Extended-A/B, and Latin Extended Additional / Vietnamese).
 * Returns 0 if the codepoint itself is a combining mark to drop; otherwise returns base scalar.
 */
uint32_t unicode_strip_accent_lower(uint32_t cp) noexcept;

/** Trim leading and trailing Unicode whitespace. */
std::string utf8_trim(std::string_view s);

/** Split UTF-8 text on Unicode whitespace into non-empty tokens. */
std::vector<std::string> utf8_split_whitespace(std::string_view s);

}  // namespace kirinki

#endif  // KIRINKI_TOKENIZER_H
