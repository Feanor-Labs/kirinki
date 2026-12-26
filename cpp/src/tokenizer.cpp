/*
 * tokenizer.cpp — Zero-copy SentencePiece decoder & mmap WordPiece tokenizer
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tokenizer.h"

#include <algorithm>
#include <cstring>
#include <numeric>

namespace kirinki {

namespace {

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline bool is_bert_punct(uint32_t cp) noexcept {
    if ((cp >= 33u && cp <= 47u) || (cp >= 58u && cp <= 64u) ||
        (cp >= 91u && cp <= 96u) || (cp >= 123u && cp <= 126u)) {
        return true;
    }
    return unicode_is_punctuation(cp);
}

}  // namespace

/* ========================================================================== */
/* UTF-8 & Unicode Helpers                                                    */
/* ========================================================================== */

uint32_t utf8_decode_next(std::string_view s, size_t& pos) noexcept {
    if (pos >= s.size()) return 0;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (pos + 1 < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
            if ((b1 & 0xC0u) == 0x80u) {
                uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                              static_cast<uint32_t>(b1 & 0x3Fu);
                if (cp >= 0x80u) {
                    pos += 2;
                    return cp;
                }
            }
        }
        ++pos;
        return 0xFFFDu;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (pos + 2 < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                              (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                              static_cast<uint32_t>(b2 & 0x3Fu);
                if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                    pos += 3;
                    return cp;
                }
            }
        }
        ++pos;
        return 0xFFFDu;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (pos + 3 < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
            const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                              (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                              (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) |
                              static_cast<uint32_t>(b3 & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                    pos += 4;
                    return cp;
                }
            }
        }
        ++pos;
        return 0xFFFDu;
    }
    ++pos;
    return 0xFFFDu;
}

void utf8_append(std::string& out, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        cp = 0xFFFDu;
    }
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string utf8_sanitize(const uint8_t* data, size_t len) {
    std::string out;
    out.reserve(len);
    std::string_view sv(reinterpret_cast<const char*>(data), len);
    size_t pos = 0;
    while (pos < len) {
        uint32_t cp = utf8_decode_next(sv, pos);
        utf8_append(out, cp);
    }
    return out;
}

bool unicode_is_whitespace(uint32_t cp) noexcept {
    if (cp <= 0x20u) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v';
    }
    return cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
           (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
           cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

bool unicode_is_nonspacing_mark(uint32_t cp) noexcept {
    return (cp >= 0x0300u && cp <= 0x036Fu) ||
           (cp >= 0x064Bu && cp <= 0x065Fu) ||
           cp == 0x0670u ||
           (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
           (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

bool unicode_is_control(uint32_t cp) noexcept {
    if (cp == '\t' || cp == '\n' || cp == '\r') return false;
    return (cp <= 0x1Fu) || (cp >= 0x7Fu && cp <= 0x9Fu) ||
           cp == 0x00ADu || cp == 0x200Bu || cp == 0x200Cu || cp == 0x200Du ||
           cp == 0x200Eu || cp == 0x200Fu || cp == 0xFEFFu;
}

bool unicode_is_punctuation(uint32_t cp) noexcept {
    if (cp < 0x80u) {
        return (cp >= 33u && cp <= 35u) || (cp >= 37u && cp <= 42u) ||
               (cp >= 44u && cp <= 47u) || cp == 58u || cp == 59u ||
               cp == 63u || cp == 64u || (cp >= 91u && cp <= 93u) ||
               cp == 95u || cp == 123u || cp == 125u;
    }
    if (cp == 0x00A1u || cp == 0x00A7u || cp == 0x00ABu || cp == 0x00B6u ||
        cp == 0x00B7u || cp == 0x00BBu || cp == 0x00BFu) {
        return true;
    }
    if (cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu || cp == 0x066Au ||
        cp == 0x066Bu || cp == 0x066Cu || cp == 0x06D4u) {
        return true;
    }
    // General Punctuation (dashes, quotes, ellipsis, bullets, etc.)
    if ((cp >= 0x2010u && cp <= 0x2027u) || (cp >= 0x2030u && cp <= 0x205Eu)) {
        return true;
    }
    // CJK Symbols & Punctuation (excluding U+3000 ideographic space)
    if ((cp >= 0x3001u && cp <= 0x3003u) || (cp >= 0x3008u && cp <= 0x3011u) ||
        (cp >= 0x3014u && cp <= 0x301Fu) || cp == 0x3030u || cp == 0x303Du ||
        cp == 0x30A0u || cp == 0x30FBu) {
        return true;
    }
    // Fullwidth ASCII punctuation + CJK compatibility punctuation
    if ((cp >= 0xFE10u && cp <= 0xFE19u) || (cp >= 0xFE30u && cp <= 0xFE52u) ||
        (cp >= 0xFE54u && cp <= 0xFE61u) || cp == 0xFE63u || cp == 0xFE68u ||
        cp == 0xFE6Au || cp == 0xFE6Bu ||
        (cp >= 0xFF01u && cp <= 0xFF03u) || (cp >= 0xFF05u && cp <= 0xFF0Au) ||
        (cp >= 0xFF0Cu && cp <= 0xFF0Fu) || cp == 0xFF1Au || cp == 0xFF1Bu ||
        cp == 0xFF1Fu || cp == 0xFF20u || (cp >= 0xFF3Bu && cp <= 0xFF3Du) ||
        cp == 0xFF3Fu || cp == 0xFF5Bu || cp == 0xFF5Du ||
        (cp >= 0xFF5Fu && cp <= 0xFF65u)) {
        return true;
    }
    return false;
}

bool unicode_is_symbol(uint32_t cp) noexcept {
    if (cp < 0x80u) {
        return cp == '$' || cp == '+' || cp == '<' || cp == '=' || cp == '>' ||
               cp == '^' || cp == '`' || cp == '|' || cp == '~';
    }
    if ((cp >= 0x00A2u && cp <= 0x00A6u) || cp == 0x00A8u || cp == 0x00A9u ||
        cp == 0x00ACu || (cp >= 0x00AEu && cp <= 0x00B1u) || cp == 0x00B4u ||
        cp == 0x00B8u || cp == 0x00D7u || cp == 0x00F7u) {
        return true;
    }
    if ((cp >= 0x20A0u && cp <= 0x20CFu) ||  // Currency symbols
        (cp >= 0x2100u && cp <= 0x214Fu) ||  // Letterlike symbols
        (cp >= 0x2190u && cp <= 0x27BFu) ||  // Arrows, Math, Misc symbols, Dingbats
        (cp >= 0x3004u && cp <= 0x3007u) || cp == 0x3012u || cp == 0x3013u ||
        (cp >= 0xFF04u && cp == 0xFF04u) || cp == 0xFF0Bu ||
        (cp >= 0xFF1Cu && cp <= 0xFF1Eu) || cp == 0xFF3Eu || cp == 0xFF40u ||
        cp == 0xFF5Cu || cp == 0xFF5Eu || (cp >= 0xFFE0u && cp <= 0xFFEEu) ||
        (cp >= 0x1F300u && cp <= 0x1FAFFu)) {
        return true;
    }
    return false;
}

bool unicode_is_alnum(uint32_t cp) noexcept {
    if ((cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
        return true;
    }
    if (cp < 0x80u) return false;
    if (unicode_is_whitespace(cp) || unicode_is_punctuation(cp) ||
        unicode_is_symbol(cp) || unicode_is_control(cp) || unicode_is_nonspacing_mark(cp)) {
        return false;
    }
    // Latin-1 / Latin Extended / Vietnamese
    if ((cp >= 0x00C0u && cp <= 0x024Fu) || (cp >= 0x1E00u && cp <= 0x1EFFu)) return true;
    // Greek, Cyrillic, Arabic, Devanagari, Thai, CJK, Hangul, Kana, Fullwidth alnum
    if ((cp >= 0x0370u && cp <= 0x052Fu) ||
        (cp >= 0x0620u && cp <= 0x06FFu) ||
        (cp >= 0x3041u && cp <= 0x309Fu) ||
        (cp >= 0x30A1u && cp <= 0x30FAu) ||
        (cp >= 0x30FCu && cp <= 0x30FFu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0xFF10u && cp <= 0xFF19u) ||
        (cp >= 0xFF21u && cp <= 0xFF3Au) ||
        (cp >= 0xFF41u && cp <= 0xFF5Au)) {
        return true;
    }
    return false;
}

uint32_t unicode_to_lower(uint32_t cp) noexcept {
    if (cp >= 'A' && cp <= 'Z') return cp + 32u;
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu)) return cp + 32u;
    // Latin Extended-A alternating upper/lower pairs (0x0100..0x012F, 0x0132..0x0137, etc.)
    if (cp >= 0x0100u && cp <= 0x017Eu) {
        if (cp == 0x0130u) return 'i';  // İ -> i
        if (cp == 0x0178u) return 0x00FFu;  // Ÿ -> ÿ
        if ((cp <= 0x012Eu && (cp & 1u) == 0u) ||
            (cp >= 0x0132u && cp <= 0x0136u && (cp & 1u) == 0u) ||
            (cp >= 0x0139u && cp <= 0x0147u && (cp & 1u) == 1u) ||
            (cp >= 0x014Au && cp <= 0x0176u && (cp & 1u) == 0u) ||
            (cp >= 0x0179u && cp <= 0x017Du && (cp & 1u) == 1u)) {
            return cp + 1u;
        }
        return cp;
    }
    // Vietnamese horn letters Ơ/ơ (0x01A0/0x01A1), Ư/ư (0x01AF/0x01B0)
    if (cp == 0x01A0u || cp == 0x01AFu) return cp + 1u;
    // Latin Extended Additional (Vietnamese precomposed, alternating even=upper, odd=lower)
    if (cp >= 0x1E00u && cp <= 0x1EF8u && (cp & 1u) == 0u) return cp + 1u;
    // Greek
    if (cp >= 0x0391u && cp <= 0x03ABu && cp != 0x03A2u) return cp + 32u;
    // Cyrillic
    if (cp >= 0x0410u && cp <= 0x042Fu) return cp + 32u;
    if (cp == 0x0401u) return 0x0451u;
    // Fullwidth ASCII
    if (cp >= 0xFF21u && cp <= 0xFF3Au) return cp + 32u;
    return cp;
}

uint32_t unicode_to_upper(uint32_t cp) noexcept {
    if (cp >= 'a' && cp <= 'z') return cp - 32u;
    if ((cp >= 0x00E0u && cp <= 0x00F6u) || (cp >= 0x00F8u && cp <= 0x00FEu)) return cp - 32u;
    if (cp == 0x00FFu) return 0x0178u;
    if (cp >= 0x0101u && cp <= 0x017Eu) {
        if ((cp <= 0x012Fu && (cp & 1u) == 1u) ||
            (cp >= 0x0133u && cp <= 0x0137u && (cp & 1u) == 1u) ||
            (cp >= 0x013Au && cp <= 0x0148u && (cp & 1u) == 0u) ||
            (cp >= 0x014Bu && cp <= 0x0177u && (cp & 1u) == 1u) ||
            (cp >= 0x017Au && cp <= 0x017Eu && (cp & 1u) == 0u)) {
            return cp - 1u;
        }
        return cp;
    }
    if (cp == 0x01A1u || cp == 0x01B0u) return cp - 1u;
    if (cp >= 0x1E01u && cp <= 0x1EF9u && (cp & 1u) == 1u) return cp - 1u;
    if (cp >= 0x03B1u && cp <= 0x03CBu && cp != 0x03C2u) return cp - 32u;
    if (cp >= 0x0430u && cp <= 0x044Fu) return cp - 32u;
    if (cp == 0x0451u) return 0x0401u;
    if (cp >= 0xFF41u && cp <= 0xFF5Au) return cp - 32u;
    return cp;
}

uint32_t unicode_strip_accent_lower(uint32_t cp) noexcept {
    cp = unicode_to_lower(cp);
    if (cp < 0x80u) return cp;
    if (unicode_is_nonspacing_mark(cp)) return 0u;
    switch (cp) {
        // Latin-1 lowercase accented
        case 0x00E0u: case 0x00E1u: case 0x00E2u: case 0x00E3u: case 0x00E4u: case 0x00E5u: return 'a';
        case 0x00E7u: return 'c';
        case 0x00E8u: case 0x00E9u: case 0x00EAu: case 0x00EBu: return 'e';
        case 0x00ECu: case 0x00EDu: case 0x00EEu: case 0x00EFu: return 'i';
        case 0x00F1u: return 'n';
        case 0x00F2u: case 0x00F3u: case 0x00F4u: case 0x00F5u: case 0x00F6u: return 'o';
        case 0x00F9u: case 0x00FAu: case 0x00FBu: case 0x00FCu: return 'u';
        case 0x00FDu: case 0x00FFu: return 'y';
        // Latin Extended-A
        case 0x0101u: case 0x0103u: case 0x0105u: return 'a';
        case 0x0107u: case 0x0109u: case 0x010Bu: case 0x010Du: return 'c';
        case 0x010Fu: return 'd';
        case 0x0113u: case 0x0115u: case 0x0117u: case 0x0119u: case 0x011Bu: return 'e';
        case 0x011Du: case 0x011Fu: case 0x0121u: case 0x0123u: return 'g';
        case 0x0125u: return 'h';
        case 0x0129u: case 0x012Bu: case 0x012Du: case 0x012Fu: return 'i';
        case 0x0135u: return 'j';
        case 0x0137u: return 'k';
        case 0x013Au: case 0x013Cu: case 0x013Eu: return 'l';
        case 0x0144u: case 0x0146u: case 0x0148u: return 'n';
        case 0x014Du: case 0x014Fu: case 0x0151u: return 'o';
        case 0x0155u: case 0x0157u: case 0x0159u: return 'r';
        case 0x015Bu: case 0x015Du: case 0x015Fu: case 0x0161u: return 's';
        case 0x0163u: case 0x0165u: return 't';
        case 0x0169u: case 0x016Bu: case 0x016Du: case 0x016Fu: case 0x0171u: case 0x0173u: return 'u';
        case 0x0175u: return 'w';
        case 0x0177u: return 'y';
        case 0x017Au: case 0x017Cu: case 0x017Eu: return 'z';
        // Vietnamese horn base vowels (in NFD, ơ -> o + U+031B, ư -> u + U+031B)
        case 0x01A1u: return 'o';
        case 0x01B0u: return 'u';
        default: break;
    }
    // Vietnamese Latin Extended Additional (0x1EA0..0x1EF9, already lowercased so odd)
    if (cp >= 0x1EA1u && cp <= 0x1EB7u) return 'a';
    if (cp >= 0x1EB9u && cp <= 0x1EC7u) return 'e';
    if (cp >= 0x1EC9u && cp <= 0x1ECBu) return 'i';
    if (cp >= 0x1ECDu && cp <= 0x1EE3u) return 'o';
    if (cp >= 0x1EE5u && cp <= 0x1EF1u) return 'u';
    if (cp >= 0x1EF3u && cp <= 0x1EF9u) return 'y';
    return cp;
}

std::string utf8_trim(std::string_view s) {
    size_t start = 0;
    while (start < s.size()) {
        size_t next = start;
        uint32_t cp = utf8_decode_next(s, next);
        if (!unicode_is_whitespace(cp)) break;
        start = next;
    }
    if (start >= s.size()) return {};

    size_t last_non_ws_end = start;
    size_t pos = start;
    while (pos < s.size()) {
        size_t next = pos;
        uint32_t cp = utf8_decode_next(s, next);
        if (!unicode_is_whitespace(cp)) {
            last_non_ws_end = next;
        }
        pos = next;
    }
    return std::string(s.substr(start, last_non_ws_end - start));
}

std::vector<std::string> utf8_split_whitespace(std::string_view s) {
    std::vector<std::string> out;
    size_t pos = 0;
    size_t tok_start = std::string_view::npos;
    while (pos < s.size()) {
        size_t next = pos;
        uint32_t cp = utf8_decode_next(s, next);
        if (unicode_is_whitespace(cp)) {
            if (tok_start != std::string_view::npos) {
                out.emplace_back(s.substr(tok_start, pos - tok_start));
                tok_start = std::string_view::npos;
            }
        } else if (tok_start == std::string_view::npos) {
            tok_start = pos;
        }
        pos = next;
    }
    if (tok_start != std::string_view::npos) {
        out.emplace_back(s.substr(tok_start));
    }
    return out;
}

/* ========================================================================== */
/* SentencePieceDecoder                                                       */
/* ========================================================================== */

bool SentencePieceDecoder::init_from_kbin_asset(const uint8_t* data, size_t size, std::string* err) {
    vocab_size_ = 0;
    flags_ = 0;
    is_special_ = nullptr;
    piece_offsets_ = nullptr;
    utf8_blob_ = nullptr;
    text_bytes_ = 0;
    owned_blob_.clear();

    if (data == nullptr || size < sizeof(kbin_sp_vocab_header_t)) {
        if (err) *err = "SP vocab asset too small for header";
        return false;
    }

    kbin_sp_vocab_header_t hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.vocab_size == 0u) {
        if (err) *err = "SP vocab has zero vocab_size";
        return false;
    }
    const uint64_t expected_offsets_bytes = (static_cast<uint64_t>(hdr.vocab_size) + 1u) * 4u;
    if (hdr.offsets_bytes != expected_offsets_bytes) {
        if (err) *err = "SP vocab offsets_bytes mismatch";
        return false;
    }

    const uint64_t spec_bytes = kbin_align_up(hdr.vocab_size, 4u);
    const uint64_t offsets_off = sizeof(kbin_sp_vocab_header_t) + spec_bytes;
    const uint64_t text_off = offsets_off + hdr.offsets_bytes;
    const uint64_t total_needed = text_off + hdr.text_bytes;
    if (total_needed > size) {
        if (err) *err = "SP vocab asset truncated";
        return false;
    }

    const uint8_t* spec_ptr = data + sizeof(kbin_sp_vocab_header_t);
    const uint32_t* off_ptr = reinterpret_cast<const uint32_t*>(data + offsets_off);
    const uint8_t* blob_ptr = data + text_off;

    // Validate monotonic piece offsets within text_bytes
    uint32_t prev = read_u32_le(reinterpret_cast<const uint8_t*>(&off_ptr[0]));
    if (prev != 0u) {
        if (err) *err = "SP vocab first piece_offset must be 0";
        return false;
    }
    for (uint32_t i = 1; i <= hdr.vocab_size; ++i) {
        uint32_t cur = read_u32_le(reinterpret_cast<const uint8_t*>(&off_ptr[i]));
        if (cur < prev || cur > hdr.text_bytes) {
            if (err) *err = "SP vocab piece_offsets non-monotonic or out of bounds";
            return false;
        }
        prev = cur;
    }

    vocab_size_ = hdr.vocab_size;
    flags_ = hdr.flags;
    is_special_ = spec_ptr;
    piece_offsets_ = off_ptr;
    utf8_blob_ = blob_ptr;
    text_bytes_ = hdr.text_bytes;
    return true;
}

void SentencePieceDecoder::init_from_pieces(
    const std::vector<std::string>& pieces,
    const std::vector<uint8_t>& is_special,
    uint32_t flags
) {
    const uint32_t v = static_cast<uint32_t>(pieces.size());
    const uint64_t spec_bytes = kbin_align_up(v, 4u);
    const uint32_t offsets_bytes = (v + 1u) * 4u;
    uint32_t text_bytes = 0;
    for (const auto& p : pieces) {
        text_bytes += static_cast<uint32_t>(p.size());
    }

    owned_blob_.assign(
        static_cast<size_t>(sizeof(kbin_sp_vocab_header_t) + spec_bytes + offsets_bytes + text_bytes),
        0u
    );
    kbin_sp_vocab_header_t hdr{};
    hdr.vocab_size = v;
    hdr.flags = flags;
    hdr.offsets_bytes = offsets_bytes;
    hdr.text_bytes = text_bytes;
    std::memcpy(owned_blob_.data(), &hdr, sizeof(hdr));

    uint8_t* spec_dst = owned_blob_.data() + sizeof(kbin_sp_vocab_header_t);
    for (uint32_t i = 0; i < v && i < is_special.size(); ++i) {
        spec_dst[i] = is_special[i] ? 1u : 0u;
    }

    uint32_t* off_dst = reinterpret_cast<uint32_t*>(spec_dst + spec_bytes);
    uint8_t* text_dst = reinterpret_cast<uint8_t*>(off_dst) + offsets_bytes;
    uint32_t cur = 0;
    for (uint32_t i = 0; i < v; ++i) {
        off_dst[i] = cur;
        if (!pieces[i].empty()) {
            std::memcpy(text_dst + cur, pieces[i].data(), pieces[i].size());
            cur += static_cast<uint32_t>(pieces[i].size());
        }
    }
    off_dst[v] = cur;

    vocab_size_ = v;
    flags_ = flags;
    is_special_ = spec_dst;
    piece_offsets_ = off_dst;
    utf8_blob_ = text_dst;
    text_bytes_ = text_bytes;
}

bool SentencePieceDecoder::is_special(int32_t id) const noexcept {
    if (id < 0 || static_cast<uint32_t>(id) >= vocab_size_) return true;
    return is_special_[id] != 0u;
}

std::string_view SentencePieceDecoder::piece(int32_t id) const noexcept {
    if (id < 0 || static_cast<uint32_t>(id) >= vocab_size_) return {};
    const uint32_t start = piece_offsets_[id];
    const uint32_t end = piece_offsets_[id + 1];
    return std::string_view(reinterpret_cast<const char*>(utf8_blob_ + start), end - start);
}

std::string SentencePieceDecoder::decode(const int32_t* ids, size_t count) const {
    if (!valid() || ids == nullptr || count == 0) return {};

    std::vector<uint8_t> bytes;
    bytes.reserve(count * 4u);

    const bool allow_hex = (flags_ & KBIN_SP_FLAG_BYTE_FALLBACK_HEX) != 0u;

    for (size_t idx = 0; idx < count; ++idx) {
        const int32_t id = ids[idx];
        if (id < 0 || static_cast<uint32_t>(id) >= vocab_size_) continue;
        if (is_special_[id] != 0u) continue;

        const std::string_view p = piece(id);
        if (allow_hex && p.size() == 6u && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
            const int hi = hex_nibble(p[3]);
            const int lo = hex_nibble(p[4]);
            if (hi >= 0 && lo >= 0) {
                bytes.push_back(static_cast<uint8_t>((hi << 4) | lo));
                continue;
            }
        }

        // Replace U+2581 (0xE2 0x96 0x81) with ASCII space ' '
        for (size_t i = 0; i < p.size();) {
            if (i + 2 < p.size() &&
                static_cast<uint8_t>(p[i]) == 0xE2u &&
                static_cast<uint8_t>(p[i + 1]) == 0x96u &&
                static_cast<uint8_t>(p[i + 2]) == 0x81u) {
                bytes.push_back(static_cast<uint8_t>(' '));
                i += 3;
            } else {
                bytes.push_back(static_cast<uint8_t>(p[i]));
                ++i;
            }
        }
    }

    std::string text = utf8_sanitize(bytes.data(), bytes.size());
    if ((flags_ & KBIN_SP_FLAG_STRIP_LEADING_SPACE) != 0u && !text.empty() && text[0] == ' ') {
        text.erase(text.begin());
    }
    return utf8_trim(text);
}

std::string SentencePieceDecoder::decode_collapse_ws(const int32_t* ids, size_t count) const {
    if (!valid() || ids == nullptr || count == 0) return {};

    std::vector<uint8_t> bytes;
    bytes.reserve(count * 4u);

    for (size_t idx = 0; idx < count; ++idx) {
        const int32_t id = ids[idx];
        if (id < 0 || static_cast<uint32_t>(id) >= vocab_size_) continue;
        if (is_special_[id] != 0u) continue;
        const std::string_view p = piece(id);
        for (size_t i = 0; i < p.size();) {
            if (i + 2 < p.size() &&
                static_cast<uint8_t>(p[i]) == 0xE2u &&
                static_cast<uint8_t>(p[i + 1]) == 0x96u &&
                static_cast<uint8_t>(p[i + 2]) == 0x81u) {
                bytes.push_back(static_cast<uint8_t>(' '));
                i += 3;
            } else {
                bytes.push_back(static_cast<uint8_t>(p[i]));
                ++i;
            }
        }
    }

    const std::string raw = utf8_sanitize(bytes.data(), bytes.size());
    const auto words = utf8_split_whitespace(raw);
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < words.size(); ++i) {
        if (i > 0) out.push_back(' ');
        out.append(words[i]);
    }
    return out;
}

/* ========================================================================== */
/* WordPieceTokenizer                                                         */
/* ========================================================================== */

bool WordPieceTokenizer::init_from_kbin_asset(const uint8_t* data, size_t size, std::string* err) {
    vocab_size_ = 0;
    id_offsets_ = nullptr;
    sorted_ids_ = nullptr;
    utf8_blob_ = nullptr;
    text_bytes_ = 0;
    owned_blob_.clear();

    if (data == nullptr || size < sizeof(kbin_wp_vocab_header_t)) {
        if (err) *err = "WordPiece vocab asset too small for header";
        return false;
    }

    kbin_wp_vocab_header_t hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.vocab_size == 0u) {
        if (err) *err = "WordPiece vocab has zero vocab_size";
        return false;
    }

    const uint64_t offsets_off = sizeof(kbin_wp_vocab_header_t);
    const uint64_t offsets_bytes = (static_cast<uint64_t>(hdr.vocab_size) + 1u) * 4u;
    const uint64_t sorted_bytes = static_cast<uint64_t>(hdr.vocab_size) * 4u;

    if (offsets_off + offsets_bytes > size ||
        hdr.sorted_index_offset < offsets_off + offsets_bytes ||
        static_cast<uint64_t>(hdr.sorted_index_offset) + sorted_bytes > size ||
        static_cast<uint64_t>(hdr.text_offset) + hdr.text_bytes > size ||
        (hdr.sorted_index_offset % 4u) != 0u) {
        if (err) *err = "WordPiece vocab layout out of bounds or misaligned";
        return false;
    }

    const uint32_t* off_ptr = reinterpret_cast<const uint32_t*>(data + offsets_off);
    const uint32_t* sorted_ptr = reinterpret_cast<const uint32_t*>(data + hdr.sorted_index_offset);
    const uint8_t* blob_ptr = data + hdr.text_offset;

    uint32_t prev = read_u32_le(reinterpret_cast<const uint8_t*>(&off_ptr[0]));
    if (prev != 0u) {
        if (err) *err = "WordPiece vocab first id_offset must be 0";
        return false;
    }
    for (uint32_t i = 1; i <= hdr.vocab_size; ++i) {
        uint32_t cur = read_u32_le(reinterpret_cast<const uint8_t*>(&off_ptr[i]));
        if (cur < prev || cur > hdr.text_bytes) {
            if (err) *err = "WordPiece vocab id_offsets non-monotonic or out of bounds";
            return false;
        }
        prev = cur;
    }
    for (uint32_t i = 0; i < hdr.vocab_size; ++i) {
        uint32_t id = read_u32_le(reinterpret_cast<const uint8_t*>(&sorted_ptr[i]));
        if (id >= hdr.vocab_size) {
            if (err) *err = "WordPiece vocab sorted_ids entry out of range";
            return false;
        }
    }

    vocab_size_ = hdr.vocab_size;
    pad_id_ = hdr.pad_id;
    unk_id_ = hdr.unk_id;
    cls_id_ = hdr.cls_id;
    sep_id_ = hdr.sep_id;
    id_offsets_ = off_ptr;
    sorted_ids_ = sorted_ptr;
    utf8_blob_ = blob_ptr;
    text_bytes_ = hdr.text_bytes;
    return true;
}

void WordPieceTokenizer::init_from_vocab(
    const std::vector<std::string>& vocab,
    uint32_t pad_id,
    uint32_t unk_id,
    uint32_t cls_id,
    uint32_t sep_id
) {
    const uint32_t v = static_cast<uint32_t>(vocab.size());
    const uint32_t offsets_off = static_cast<uint32_t>(sizeof(kbin_wp_vocab_header_t));
    const uint32_t offsets_bytes = (v + 1u) * 4u;
    const uint32_t sorted_off = offsets_off + offsets_bytes;
    const uint32_t sorted_bytes = v * 4u;
    const uint32_t text_off = sorted_off + sorted_bytes;
    uint32_t text_bytes = 0;
    for (const auto& tok : vocab) {
        text_bytes += static_cast<uint32_t>(tok.size());
    }

    owned_blob_.assign(static_cast<size_t>(text_off) + text_bytes, 0u);
    kbin_wp_vocab_header_t hdr{};
    hdr.vocab_size = v;
    hdr.pad_id = pad_id;
    hdr.unk_id = unk_id;
    hdr.cls_id = cls_id;
    hdr.sep_id = sep_id;
    hdr.sorted_index_offset = sorted_off;
    hdr.text_offset = text_off;
    hdr.text_bytes = text_bytes;
    std::memcpy(owned_blob_.data(), &hdr, sizeof(hdr));

    uint32_t* off_dst = reinterpret_cast<uint32_t*>(owned_blob_.data() + offsets_off);
    uint32_t* sorted_dst = reinterpret_cast<uint32_t*>(owned_blob_.data() + sorted_off);
    uint8_t* text_dst = owned_blob_.data() + text_off;

    uint32_t cur = 0;
    for (uint32_t i = 0; i < v; ++i) {
        off_dst[i] = cur;
        if (!vocab[i].empty()) {
            std::memcpy(text_dst + cur, vocab[i].data(), vocab[i].size());
            cur += static_cast<uint32_t>(vocab[i].size());
        }
        sorted_dst[i] = i;
    }
    off_dst[v] = cur;

    std::sort(sorted_dst, sorted_dst + v, [&](uint32_t a, uint32_t b) {
        std::string_view sa(reinterpret_cast<const char*>(text_dst + off_dst[a]), off_dst[a + 1] - off_dst[a]);
        std::string_view sb(reinterpret_cast<const char*>(text_dst + off_dst[b]), off_dst[b + 1] - off_dst[b]);
        if (sa != sb) return sa < sb;
        return a < b;
    });

    vocab_size_ = v;
    pad_id_ = pad_id;
    unk_id_ = unk_id;
    cls_id_ = cls_id;
    sep_id_ = sep_id;
    id_offsets_ = off_dst;
    sorted_ids_ = sorted_dst;
    utf8_blob_ = text_dst;
    text_bytes_ = text_bytes;
}

std::string_view WordPieceTokenizer::token_for_id(uint32_t id) const noexcept {
    if (id >= vocab_size_) return {};
    const uint32_t s = id_offsets_[id];
    const uint32_t e = id_offsets_[id + 1];
    return std::string_view(reinterpret_cast<const char*>(utf8_blob_ + s), e - s);
}

int32_t WordPieceTokenizer::lookup(std::string_view token) const noexcept {
    if (!valid()) return -1;
    uint32_t lo = 0;
    uint32_t hi = vocab_size_;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint32_t id = sorted_ids_[mid];
        const std::string_view cand = token_for_id(id);
        const int cmp = cand.compare(token);
        if (cmp == 0) return static_cast<int32_t>(id);
        if (cmp < 0) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return -1;
}

std::vector<std::string> WordPieceTokenizer::basic_tokenize_word(std::string_view word) {
    std::vector<std::string> tokens;
    std::string buf;
    size_t pos = 0;
    while (pos < word.size()) {
        const uint32_t raw_cp = utf8_decode_next(word, pos);
        const uint32_t cp = unicode_strip_accent_lower(raw_cp);
        if (cp == 0u) continue;  // Combining mark dropped (or NUL)
        if (cp == 0xFFFDu || unicode_is_control(cp) || unicode_is_whitespace(cp)) {
            if (!buf.empty()) {
                tokens.push_back(std::move(buf));
                buf.clear();
            }
            continue;
        }
        if (is_bert_punct(cp)) {
            if (!buf.empty()) {
                tokens.push_back(std::move(buf));
                buf.clear();
            }
            std::string p;
            utf8_append(p, cp);
            tokens.push_back(std::move(p));
        } else {
            utf8_append(buf, cp);
        }
    }
    if (!buf.empty()) {
        tokens.push_back(std::move(buf));
    }
    return tokens;
}

void WordPieceTokenizer::tokenize_subtoken(std::string_view token, std::vector<int32_t>& out) const {
    if (token.empty()) return;

    // Collect UTF-8 byte offsets of each Unicode codepoint in `token`
    std::vector<size_t> cp_offsets;
    cp_offsets.reserve(token.size() + 1);
    size_t pos = 0;
    while (pos < token.size()) {
        cp_offsets.push_back(pos);
        (void)utf8_decode_next(token, pos);
    }
    cp_offsets.push_back(token.size());

    const size_t n_chars = cp_offsets.size() - 1;
    if (n_chars > 100u) {
        out.push_back(unk_id());
        return;
    }

    std::vector<int32_t> sub_ids;
    std::string cand;
    cand.reserve(token.size() + 2);

    size_t start = 0;
    while (start < n_chars) {
        size_t end = n_chars;
        int32_t matched = -1;
        while (start < end) {
            const size_t byte_start = cp_offsets[start];
            const size_t byte_end = cp_offsets[end];
            const std::string_view sub = token.substr(byte_start, byte_end - byte_start);
            if (start > 0) {
                cand.assign("##");
                cand.append(sub);
                matched = lookup(cand);
            } else {
                matched = lookup(sub);
            }
            if (matched >= 0) break;
            --end;
        }
        if (matched < 0) {
            out.push_back(unk_id());
            return;
        }
        sub_ids.push_back(matched);
        start = end;
    }
    out.insert(out.end(), sub_ids.begin(), sub_ids.end());
}

void WordPieceTokenizer::encode_words(
    const std::vector<std::string>& words,
    int32_t seq_len,
    std::vector<int32_t>& out_input_ids,
    std::vector<int32_t>& out_attention_mask,
    std::vector<int32_t>& out_word_first_pos
) const {
    const int32_t safe_seq = std::max<int32_t>(2, seq_len);
    const size_t max_subwords = static_cast<size_t>(safe_seq - 2);

    std::vector<int32_t> subwords;
    subwords.reserve(max_subwords);
    out_word_first_pos.assign(words.size(), -1);

    std::vector<int32_t> tmp_ids;
    bool stop = false;
    for (size_t wid = 0; wid < words.size() && !stop; ++wid) {
        const auto basics = basic_tokenize_word(words[wid]);
        for (const auto& basic : basics) {
            tmp_ids.clear();
            tokenize_subtoken(basic, tmp_ids);
            for (int32_t pid : tmp_ids) {
                if (subwords.size() >= max_subwords) {
                    stop = true;
                    break;
                }
                const int32_t pos = static_cast<int32_t>(1 + subwords.size());
                if (out_word_first_pos[wid] == -1) {
                    out_word_first_pos[wid] = pos;
                }
                subwords.push_back(pid);
            }
            if (stop) break;
        }
    }

    out_input_ids.assign(static_cast<size_t>(safe_seq), pad_id());
    out_attention_mask.assign(static_cast<size_t>(safe_seq), 0);
    out_input_ids[0] = cls_id();
    out_attention_mask[0] = 1;
    for (size_t i = 0; i < subwords.size(); ++i) {
        out_input_ids[i + 1] = subwords[i];
        out_attention_mask[i + 1] = 1;
    }
    const size_t sep_pos = 1 + subwords.size();
    out_input_ids[sep_pos] = sep_id();
    out_attention_mask[sep_pos] = 1;
}

}  // namespace kirinki
