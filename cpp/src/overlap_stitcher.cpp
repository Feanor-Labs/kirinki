/*
 * overlap_stitcher.cpp — Script-aware overlap stitching & built-in Core12 fallback LID
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "overlap_stitcher.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>
#include <vector>

#include "tokenizer.h"

namespace kirinki {

namespace {

struct CodepointSpan {
    uint32_t cp;
    size_t byte_start;
    size_t byte_end;
};

std::vector<CodepointSpan> decode_spans(std::string_view s) {
    std::vector<CodepointSpan> out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        size_t st = pos;
        uint32_t cp = utf8_decode_next(s, pos);
        out.push_back({cp, st, pos});
    }
    return out;
}

bool is_cjk_norm_ignore(uint32_t cp) noexcept {
    return unicode_is_whitespace(cp) || unicode_is_punctuation(cp) || unicode_is_symbol(cp);
}

std::vector<uint32_t> norm_word_cps(std::string_view word) {
    std::vector<uint32_t> cps;
    cps.reserve(word.size());
    size_t pos = 0;
    while (pos < word.size()) {
        cps.push_back(unicode_to_lower(utf8_decode_next(word, pos)));
    }
    size_t lo = 0;
    size_t hi = cps.size();
    while (lo < hi && (unicode_is_punctuation(cps[lo]) || unicode_is_symbol(cps[lo]))) {
        ++lo;
    }
    while (hi > lo && (unicode_is_punctuation(cps[hi - 1]) || unicode_is_symbol(cps[hi - 1]))) {
        --hi;
    }
    std::vector<uint32_t> trimmed(cps.begin() + static_cast<ptrdiff_t>(lo),
                                  cps.begin() + static_cast<ptrdiff_t>(hi));
    // Romance elision normalization: strip 1..2-char prefix before ' or U+2019 (d', l', qu', c', j')
    for (size_t i = 0; i < trimmed.size(); ++i) {
        if (trimmed[i] == '\'' || trimmed[i] == 0x2019u) {
            if (i >= 1 && i <= 2 && i + 1 < trimmed.size()) {
                trimmed.erase(trimmed.begin(), trimmed.begin() + static_cast<ptrdiff_t>(i + 1));
            }
            break;
        }
    }
    return trimmed;
}

/* ========================================================================== */
/* Compact Core12 Latin-Script (en, es, fr, de, it, pt, pl) LID Profiles      */
/* ========================================================================== */

enum LatinIdx : size_t {
    L_EN = 0,
    L_ES = 1,
    L_FR = 2,
    L_DE = 3,
    L_IT = 4,
    L_PT = 5,
    L_PL = 6,
    L_COUNT = 7
};

constexpr kirinki_language_t kLatinLangs[L_COUNT] = {
    KIRINKI_LANG_EN,
    KIRINKI_LANG_ES,
    KIRINKI_LANG_FR,
    KIRINKI_LANG_DE,
    KIRINKI_LANG_IT,
    KIRINKI_LANG_PT,
    KIRINKI_LANG_PL,
};

struct WeightedCue {
    const char* s;
    float w;
};

// High-discriminative function words (lowercased UTF-8) per Latin language
constexpr WeightedCue kEnWords[] = {
    {"the", 4.5f}, {"and", 3.5f}, {"that", 3.5f}, {"this", 3.2f}, {"with", 3.2f},
    {"for", 2.5f}, {"you", 3.2f}, {"are", 2.8f}, {"was", 3.2f}, {"were", 3.2f},
    {"have", 3.2f}, {"from", 3.2f}, {"they", 3.5f}, {"their", 3.5f}, {"there", 3.2f},
    {"what", 3.2f}, {"when", 3.0f}, {"which", 3.5f}, {"will", 3.0f}, {"would", 3.5f},
    {"about", 3.2f}, {"could", 3.2f}, {"should", 3.2f}, {"because", 3.5f}, {"into", 2.8f},
    {"also", 2.0f}, {"just", 2.8f}, {"some", 2.6f}, {"more", 2.4f}, {"other", 3.0f},
    {"been", 3.2f}, {"it's", 3.5f}, {"don't", 3.8f}, {"i'm", 3.5f}, {"we're", 3.5f},
    {"is", 1.8f}, {"of", 2.2f}, {"to", 1.6f}, {"not", 2.6f}, {"but", 2.8f}, {"can", 2.4f},
};

constexpr WeightedCue kEsWords[] = {
    {"el", 2.8f}, {"los", 3.8f}, {"las", 3.8f}, {"una", 2.2f}, {"unos", 3.5f},
    {"unas", 3.5f}, {"del", 2.2f}, {"que", 2.2f}, {"por", 2.5f}, {"para", 2.8f},
    {"con", 2.5f}, {"como", 2.4f}, {"pero", 3.5f}, {"más", 3.8f}, {"también", 4.5f},
    {"está", 3.2f}, {"están", 4.2f}, {"este", 2.6f}, {"esta", 2.5f}, {"esto", 3.5f},
    {"sobre", 2.6f}, {"entre", 2.0f}, {"muy", 4.2f}, {"porque", 3.2f}, {"cuando", 4.0f},
    {"donde", 3.8f}, {"desde", 3.2f}, {"hasta", 4.2f}, {"todos", 2.8f}, {"todo", 2.6f},
    {"tiene", 4.0f}, {"puede", 4.0f}, {"hacer", 3.8f}, {"años", 4.5f}, {"así", 4.0f},
    {"sí", 3.2f}, {"hay", 3.8f}, {"ser", 2.2f}, {"son", 2.2f}, {"fue", 3.5f}, {"y", 2.8f},
};

constexpr WeightedCue kFrWords[] = {
    {"le", 2.8f}, {"les", 3.5f}, {"des", 3.2f}, {"une", 3.2f}, {"est", 2.8f},
    {"sont", 3.8f}, {"dans", 4.2f}, {"pour", 4.2f}, {"avec", 4.2f}, {"sur", 3.2f},
    {"pas", 3.5f}, {"plus", 3.0f}, {"mais", 4.0f}, {"nous", 4.2f}, {"vous", 4.2f},
    {"ils", 3.8f}, {"elles", 4.0f}, {"qui", 3.0f}, {"que", 2.0f}, {"cette", 4.2f},
    {"tout", 3.5f}, {"tous", 3.5f}, {"aussi", 4.2f}, {"être", 4.5f}, {"avoir", 4.2f},
    {"fait", 3.5f}, {"très", 4.5f}, {"comme", 3.8f}, {"leur", 4.0f}, {"leurs", 4.0f},
    {"aux", 4.0f}, {"chez", 4.0f}, {"entre", 2.0f}, {"sans", 3.8f}, {"bien", 3.0f},
    {"où", 4.2f}, {"même", 4.5f}, {"donc", 4.0f}, {"et", 2.6f}, {"du", 2.8f}, {"au", 2.6f},
    {"depuis", 4.5f}, {"pendant", 4.2f}, {"après", 4.5f}, {"avant", 4.0f}, {"sous", 4.0f},
    {"encore", 4.0f}, {"toujours", 4.2f}, {"beaucoup", 4.2f}, {"peut", 4.0f}, {"par", 3.2f},
    {"s'est", 4.5f}, {"n'est", 4.5f}, {"c'est", 4.5f}, {"qu'il", 4.5f}, {"qu'elle", 4.5f},
};

constexpr WeightedCue kDeWords[] = {
    {"der", 3.8f}, {"die", 3.8f}, {"das", 4.2f}, {"und", 4.2f}, {"ist", 3.8f},
    {"sind", 4.2f}, {"ein", 3.5f}, {"eine", 4.2f}, {"einen", 4.2f}, {"einem", 4.2f},
    {"einer", 4.2f}, {"nicht", 4.5f}, {"mit", 3.8f}, {"auf", 4.0f}, {"für", 4.5f},
    {"von", 3.8f}, {"zu", 3.2f}, {"den", 3.2f}, {"dem", 3.5f}, {"des", 1.8f},
    {"sich", 4.2f}, {"auch", 4.2f}, {"als", 3.0f}, {"aber", 4.0f}, {"noch", 4.2f},
    {"nach", 4.2f}, {"wird", 4.2f}, {"werden", 4.2f}, {"wurde", 4.2f}, {"haben", 4.0f},
    {"hat", 3.2f}, {"war", 2.8f}, {"ich", 4.0f}, {"wir", 4.0f}, {"sie", 3.5f},
    {"über", 4.5f}, {"oder", 4.0f}, {"wenn", 4.2f}, {"durch", 4.2f}, {"kann", 4.0f},
};

constexpr WeightedCue kItWords[] = {
    {"il", 2.8f}, {"lo", 2.2f}, {"gli", 4.5f}, {"della", 4.2f}, {"delle", 4.2f},
    {"dello", 4.2f}, {"degli", 4.5f}, {"nella", 4.2f}, {"nelle", 4.2f}, {"nel", 3.8f},
    {"che", 3.8f}, {"non", 3.5f}, {"per", 3.0f}, {"con", 2.2f}, {"sono", 4.0f},
    {"come", 3.2f}, {"anche", 4.5f}, {"più", 4.5f}, {"questo", 4.2f}, {"questa", 4.2f},
    {"questi", 4.2f}, {"queste", 4.2f}, {"tutto", 4.0f}, {"tutti", 4.2f}, {"essere", 4.2f},
    {"stato", 4.0f}, {"fatto", 4.0f}, {"molto", 4.2f}, {"perché", 4.5f}, {"quando", 3.8f},
    {"dove", 3.8f}, {"dopo", 4.0f}, {"prima", 3.2f}, {"tra", 3.2f}, {"fra", 3.5f},
    {"suo", 3.5f}, {"sua", 2.6f}, {"loro", 4.2f}, {"è", 4.2f}, {"ed", 3.0f}, {"dal", 3.8f},
};

constexpr WeightedCue kPtWords[] = {
    {"os", 3.2f}, {"as", 2.2f}, {"um", 3.5f}, {"uma", 4.2f}, {"uns", 4.0f},
    {"umas", 4.2f}, {"do", 2.4f}, {"da", 2.2f}, {"dos", 3.8f}, {"das", 2.2f},
    {"no", 1.5f}, {"na", 1.8f}, {"nos", 2.6f}, {"nas", 3.5f}, {"ao", 3.5f},
    {"aos", 4.0f}, {"não", 4.8f}, {"com", 3.8f}, {"para", 2.8f}, {"por", 2.4f},
    {"pelo", 4.0f}, {"pela", 4.0f}, {"mais", 3.2f}, {"mas", 3.2f}, {"como", 2.4f},
    {"também", 4.8f}, {"são", 4.8f}, {"está", 3.2f}, {"estão", 4.8f}, {"foi", 4.2f},
    {"muito", 4.5f}, {"quando", 3.5f}, {"onde", 3.8f}, {"sobre", 2.6f}, {"entre", 2.0f},
    {"isso", 4.5f}, {"este", 2.4f}, {"esta", 2.4f}, {"você", 4.8f}, {"tem", 4.0f},
    {"pode", 4.0f}, {"fazer", 4.2f}, {"até", 4.5f}, {"já", 4.5f}, {"ou", 3.0f}, {"e", 2.2f},
};

constexpr WeightedCue kPlWords[] = {
    {"nie", 4.2f}, {"się", 5.0f}, {"sie", 3.2f}, {"jest", 4.5f}, {"są", 5.0f},
    {"że", 5.0f}, {"ze", 2.8f}, {"na", 2.2f}, {"do", 2.2f}, {"po", 2.8f},
    {"od", 3.5f}, {"za", 3.5f}, {"przez", 4.8f}, {"dla", 4.5f}, {"oraz", 4.8f},
    {"jak", 4.2f}, {"ale", 3.5f}, {"czy", 4.8f}, {"już", 5.0f}, {"juz", 4.0f},
    {"tak", 4.0f}, {"tego", 4.5f}, {"tym", 4.5f}, {"tylko", 4.8f}, {"może", 5.0f},
    {"moze", 4.0f}, {"bardzo", 4.8f}, {"który", 5.0f}, {"która", 5.0f}, {"które", 5.0f},
    {"ktory", 4.2f}, {"był", 5.0f}, {"była", 5.0f}, {"było", 5.0f}, {"byl", 4.0f},
    {"być", 5.0f}, {"będzie", 5.0f}, {"bedzie", 4.2f}, {"też", 5.0f}, {"tez", 4.0f},
    {"przy", 4.5f}, {"przed", 4.5f}, {"wszystko", 4.8f}, {"w", 2.8f}, {"z", 2.6f}, {"i", 1.8f},
};

// High-signal character trigrams (space-padded word boundaries `_`)
constexpr WeightedCue kEnTrigrams[] = {
    {"the", 1.8f}, {"th_", 1.2f}, {"_th", 1.6f}, {"ing", 1.8f}, {"ng_", 1.5f},
    {"and", 1.5f}, {"_an", 1.0f}, {"ion", 0.8f}, {"tio", 1.0f}, {"ght", 1.8f},
    {"ould", 0.0f}, {"wh", 0.0f}, {"_wh", 1.6f}, {"sh_", 1.0f}, {"_sh", 1.2f},
    {"ck_", 1.4f}, {"you", 1.5f}, {"ver", 0.8f}, {"hat", 1.0f}, {"her", 0.8f},
    {"ed_", 1.3f}, {"ly_", 1.3f}, {"_wi", 1.1f}, {"ith", 1.3f}, {"ave", 1.1f},
};

constexpr WeightedCue kEsTrigrams[] = {
    {"os_", 1.3f}, {"as_", 1.2f}, {"es_", 1.0f}, {"ión", 2.0f}, {"ció", 2.2f},
    {"ue_", 1.0f}, {"_el", 1.0f}, {"_la", 1.0f}, {"_lo", 1.0f}, {"ado", 1.3f},
    {"ido", 1.2f}, {"dad", 1.4f}, {"nte", 0.9f}, {"est", 0.9f}, {"por", 1.1f},
    {"par", 1.0f}, {"con", 0.9f}, {"que", 1.0f}, {"_de", 0.8f}, {"_en", 0.8f},
    {"ien", 1.0f}, {"mbi", 1.2f}, {"ñ", 0.0f}, {"ero", 1.0f}, {"sta", 1.0f},
};

constexpr WeightedCue kFrTrigrams[] = {
    {"les", 1.2f}, {"des", 1.2f}, {"ent", 1.1f}, {"ait", 1.4f}, {"ais", 1.3f},
    {"eux", 1.8f}, {"aux", 1.8f}, {"eau", 1.8f}, {"eur", 1.4f}, {"ous", 1.5f},
    {"our", 1.3f}, {"que", 1.0f}, {"qui", 1.2f}, {"_le", 1.0f}, {"_du", 1.1f},
    {"_au", 1.1f}, {"_un", 1.0f}, {"_de", 0.8f}, {"_pa", 1.0f}, {"oir", 1.5f},
    {"tre", 1.0f}, {"che", 1.0f}, {"dan", 1.2f}, {"ans", 1.2f}, {"_ce", 1.1f},
};

constexpr WeightedCue kDeTrigrams[] = {
    {"sch", 2.2f}, {"ich", 2.0f}, {"cht", 2.0f}, {"ein", 1.6f}, {"und", 1.8f},
    {"der", 1.5f}, {"die", 1.5f}, {"das", 1.6f}, {"ung", 1.8f}, {"gen", 1.5f},
    {"ten", 1.3f}, {"den", 1.2f}, {"ver", 1.2f}, {"ber", 1.1f}, {"ach", 1.6f},
    {"uch", 1.6f}, {"eit", 1.5f}, {"ige", 1.4f}, {"_ge", 1.4f}, {"_be", 1.2f},
    {"_zu", 1.4f}, {"_au", 1.2f}, {"en_", 1.4f}, {"er_", 1.1f}, {"ch_", 1.5f},
};

constexpr WeightedCue kItTrigrams[] = {
    {"che", 1.4f}, {"gli", 2.0f}, {"ell", 1.5f}, {"tto", 1.6f}, {"tti", 1.6f},
    {"zio", 2.0f}, {"ion", 0.9f}, {"ato", 1.3f}, {"ata", 1.3f}, {"ito", 1.3f},
    {"ono", 1.5f}, {"ano", 1.3f}, {"are", 1.2f}, {"ere", 1.2f}, {"ire", 1.1f},
    {"non", 1.3f}, {"per", 1.1f}, {"con", 0.9f}, {"_il", 1.1f}, {"_di", 1.2f},
    {"_in", 0.9f}, {"_un", 0.9f}, {"_pe", 1.0f}, {"cc", 0.0f}, {"ggi", 1.8f},
};

constexpr WeightedCue kPtTrigrams[] = {
    {"ção", 2.6f}, {"ões", 2.6f}, {"nha", 2.0f}, {"nho", 2.0f}, {"lho", 2.0f},
    {"lha", 2.0f}, {"que", 1.0f}, {"ado", 1.2f}, {"ido", 1.1f}, {"com", 1.3f},
    {"uma", 1.6f}, {"dos", 1.4f}, {"das", 1.1f}, {"ais", 1.2f}, {"eis", 1.3f},
    {"ndo", 1.3f}, {"ent", 0.9f}, {"est", 0.9f}, {"par", 1.0f}, {"por", 1.0f},
    {"_do", 1.1f}, {"_da", 1.0f}, {"_um", 1.3f}, {"_co", 1.0f}, {"ão_", 2.5f},
};

constexpr WeightedCue kPlTrigrams[] = {
    {"prz", 2.5f}, {"cz", 0.0f}, {"czy", 2.4f}, {"sze", 2.2f}, {"szy", 2.2f},
    {"nie", 1.8f}, {"ego", 2.0f}, {"ych", 2.4f}, {"ach", 1.5f}, {"ami", 1.6f},
    {"owi", 2.0f}, {"owa", 1.8f}, {"ani", 1.4f}, {"eni", 1.5f}, {"kie", 2.0f},
    {"ski", 2.0f}, {"rze", 2.4f}, {"dzi", 2.4f}, {"cie", 1.6f}, {"jest", 0.0f},
    {"_pr", 1.8f}, {"_wy", 2.0f}, {"_po", 1.4f}, {"_za", 1.5f}, {"_na", 1.2f},
};

template <size_t N>
void score_word_table(const std::vector<std::string>& words, const WeightedCue (&tbl)[N], float& acc) noexcept {
    for (const auto& w : words) {
        for (size_t i = 0; i < N; ++i) {
            if (w == tbl[i].s) {
                acc += tbl[i].w;
                break;
            }
        }
    }
}

template <size_t N>
void score_trigram_table(std::string_view padded, const WeightedCue (&tbl)[N], float& acc) noexcept {
    if (padded.size() < 3) return;
    for (size_t i = 0; i < N; ++i) {
        if (tbl[i].w <= 0.0f) continue;
        std::string_view pat(tbl[i].s);
        if (pat.empty()) continue;
        size_t pos = 0;
        while ((pos = padded.find(pat, pos)) != std::string_view::npos) {
            acc += tbl[i].w;
            pos += 1;
        }
    }
}

}  // namespace

/* ========================================================================== */
/* OverlapStitcher Public Methods                                             */
/* ========================================================================== */

bool OverlapStitcher::is_cjk_scalar(uint32_t cp) noexcept {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0x3040u && cp <= 0x30FFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu);
}

bool OverlapStitcher::is_cjk_text(std::string_view text, kirinki_language_t language_hint) noexcept {
    if (language_hint == KIRINKI_LANG_ZH || language_hint == KIRINKI_LANG_JA) {
        return true;
    }
    size_t total = 0;
    size_t cjk = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        uint32_t cp = utf8_decode_next(text, pos);
        if (unicode_is_whitespace(cp) || unicode_is_punctuation(cp)) continue;
        ++total;
        if (is_cjk_scalar(cp)) ++cjk;
    }
    return total > 0 && (cjk * 4u >= total);
}

std::string OverlapStitcher::merge_cjk(std::string_view accumulated, std::string_view next_text) {
    const std::string a = utf8_trim(accumulated);
    const std::string b = utf8_trim(next_text);
    if (a.empty()) return b;
    if (b.empty()) return a;

    const auto a_chars = decode_spans(a);
    const auto b_chars = decode_spans(b);

    struct NormChar {
        uint32_t cp;
        size_t orig_idx;
    };
    std::vector<NormChar> a_norm;
    a_norm.reserve(a_chars.size());
    for (size_t i = 0; i < a_chars.size(); ++i) {
        if (!is_cjk_norm_ignore(a_chars[i].cp)) {
            a_norm.push_back({unicode_to_lower(a_chars[i].cp), i});
        }
    }
    std::vector<NormChar> b_norm;
    b_norm.reserve(b_chars.size());
    for (size_t i = 0; i < b_chars.size(); ++i) {
        if (!is_cjk_norm_ignore(b_chars[i].cp)) {
            b_norm.push_back({unicode_to_lower(b_chars[i].cp), i});
        }
    }

    const size_t na = a_norm.size();
    const size_t nb = b_norm.size();
    if (na == 0) return b;
    if (nb == 0) return a;

    int best_score = -1;
    size_t best_t_drop = 0;
    size_t best_h_drop = 0;
    size_t best_k = 0;

    const size_t max_t_drop = std::min<size_t>(3, na);
    const size_t max_h_drop = std::min<size_t>(3, nb);
    for (size_t t_drop = 0; t_drop <= max_t_drop; ++t_drop) {
        const size_t a_avail = na - t_drop;
        if (a_avail < 2) continue;
        for (size_t h_drop = 0; h_drop <= max_h_drop; ++h_drop) {
            const size_t b_avail = nb - h_drop;
            if (b_avail < 2) continue;
            const size_t max_k = std::min<size_t>(20, std::min(a_avail, b_avail));
            for (size_t k = max_k; k >= 2; --k) {
                const int max_allowed = (k >= 6) ? 1 : 0;
                int mismatches = 0;
                for (size_t j = 0; j < k; ++j) {
                    if (a_norm[a_avail - k + j].cp != b_norm[h_drop + j].cp) {
                        ++mismatches;
                        if (mismatches > max_allowed) break;
                    }
                }
                if (mismatches <= max_allowed) {
                    if (k == 2 && (t_drop + h_drop) > 2) continue;
                    const int score = static_cast<int>(k) * 10
                                    - static_cast<int>(t_drop + h_drop) * 2
                                    - mismatches * 6;
                    if (score > best_score) {
                        best_score = score;
                        best_t_drop = t_drop;
                        best_h_drop = h_drop;
                        best_k = k;
                    }
                    break;
                }
            }
        }
    }

    if (best_score > 0 && best_k >= 2) {
        const size_t a_end_orig = a_norm[na - best_t_drop - 1].orig_idx;
        const std::string prefix = a.substr(0, a_chars[a_end_orig].byte_end);
        const size_t b_next_norm_idx = best_h_drop + best_k;
        if (b_next_norm_idx >= nb) {
            return prefix;
        }
        const size_t b_start_orig = b_norm[b_next_norm_idx].orig_idx;
        return prefix + b.substr(b_chars[b_start_orig].byte_start);
    }
    return a + b;
}

std::string OverlapStitcher::merge_words(std::string_view accumulated, std::string_view next_text) {
    const std::string a = utf8_trim(accumulated);
    const std::string b = utf8_trim(next_text);
    if (a.empty()) return b;
    if (b.empty()) return a;

    const auto a_words = utf8_split_whitespace(a);
    const auto b_words = utf8_split_whitespace(b);
    const size_t na = a_words.size();
    const size_t nb = b_words.size();
    if (na == 0) return b;
    if (nb == 0) return a;

    std::vector<std::vector<uint32_t>> a_norm(na);
    std::vector<std::vector<uint32_t>> b_norm(nb);
    for (size_t i = 0; i < na; ++i) a_norm[i] = norm_word_cps(a_words[i]);
    for (size_t i = 0; i < nb; ++i) b_norm[i] = norm_word_cps(b_words[i]);

    int best_score = -1;
    size_t best_t_drop = 0;
    size_t best_h_drop = 0;
    size_t best_k = 0;

    const size_t max_t_drop = std::min<size_t>(2, na);
    const size_t max_h_drop = std::min<size_t>(2, nb);
    for (size_t t_drop = 0; t_drop <= max_t_drop; ++t_drop) {
        const size_t a_avail = na - t_drop;
        if (a_avail < 1) continue;
        for (size_t h_drop = 0; h_drop <= max_h_drop; ++h_drop) {
            const size_t b_avail = nb - h_drop;
            if (b_avail < 1) continue;
            const size_t max_k = std::min<size_t>(12, std::min(a_avail, b_avail));
            for (size_t k = max_k; k >= 1; --k) {
                if (k == 1) {
                    if (t_drop != 0 || h_drop != 0) continue;
                    if (a_norm[a_avail - 1].size() < 3) continue;
                }
                bool matched = true;
                for (size_t j = 0; j < k; ++j) {
                    if (a_norm[a_avail - k + j].empty() ||
                        a_norm[a_avail - k + j] != b_norm[h_drop + j]) {
                        matched = false;
                        break;
                    }
                }
                if (matched) {
                    const int score = static_cast<int>(k) * 10
                                    - static_cast<int>(t_drop + h_drop) * 2;
                    if (score > best_score) {
                        best_score = score;
                        best_t_drop = t_drop;
                        best_h_drop = h_drop;
                        best_k = k;
                    }
                    break;
                }
            }
        }
    }

    if (best_score > 0 && best_k >= 1) {
        std::string out;
        out.reserve(a.size() + b.size() + 1);
        const size_t left_end = na - best_t_drop;
        const size_t right_start = best_h_drop + best_k;
        bool first = true;
        for (size_t i = 0; i < left_end; ++i) {
            if (!first) out.push_back(' ');
            out.append(a_words[i]);
            first = false;
        }
        for (size_t i = right_start; i < nb; ++i) {
            if (!first) out.push_back(' ');
            out.append(b_words[i]);
            first = false;
        }
        return out;
    }
    return a + " " + b;
}

std::string OverlapStitcher::merge(
    std::string_view accumulated,
    std::string_view next_text,
    kirinki_language_t language_hint
) {
    std::string combined;
    combined.reserve(accumulated.size() + next_text.size());
    combined.append(accumulated);
    combined.append(next_text);
    if (is_cjk_text(combined, language_hint)) {
        return merge_cjk(accumulated, next_text);
    }
    return merge_words(accumulated, next_text);
}

kirinki_language_t OverlapStitcher::detect_core12_language(std::string_view text) noexcept {
    const std::string trimmed = utf8_trim(text);
    if (trimmed.empty()) return KIRINKI_LANG_AUTO;

    size_t non_ws_chars = 0;
    size_t arabic_cnt = 0;
    size_t hangul_cnt = 0;
    size_t kana_cnt = 0;
    size_t han_cnt = 0;
    size_t vi_unique_cnt = 0;
    size_t latin_cnt = 0;

    std::array<float, L_COUNT> scores{};
    std::string lower_padded;
    lower_padded.reserve(trimmed.size() + 4);
    lower_padded.push_back('_');

    std::vector<std::string> norm_words;
    std::string cur_word;

    size_t pos = 0;
    while (pos < trimmed.size()) {
        const uint32_t raw_cp = utf8_decode_next(trimmed, pos);
        if (unicode_is_whitespace(raw_cp)) {
            if (!cur_word.empty()) {
                norm_words.push_back(std::move(cur_word));
                cur_word.clear();
            }
            if (!lower_padded.empty() && lower_padded.back() != '_') {
                lower_padded.push_back('_');
            }
            continue;
        }
        ++non_ws_chars;
        const uint32_t cp = unicode_to_lower(raw_cp);

        // Non-Latin scripts
        if ((cp >= 0x0600u && cp <= 0x06FFu) || (cp >= 0x0750u && cp <= 0x077Fu) ||
            (cp >= 0x08A0u && cp <= 0x08FFu) || (cp >= 0xFB50u && cp <= 0xFDFFu) ||
            (cp >= 0xFE70u && cp <= 0xFEFFu)) {
            ++arabic_cnt;
            continue;
        }
        if ((cp >= 0xAC00u && cp <= 0xD7AFu) || (cp >= 0x1100u && cp <= 0x11FFu) ||
            (cp >= 0x3130u && cp <= 0x318Fu)) {
            ++hangul_cnt;
            continue;
        }
        if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x31F0u && cp <= 0x31FFu)) {
            ++kana_cnt;
            continue;
        }
        if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
            (cp >= 0xF900u && cp <= 0xFAFFu)) {
            ++han_cnt;
            continue;
        }

        // Distinctive Vietnamese codepoints (Latin Extended Additional, đ, ơ, ư, ă)
        if ((cp >= 0x1EA0u && cp <= 0x1EF9u) || cp == 0x0111u || cp == 0x01A1u ||
            cp == 0x01B0u || cp == 0x0103u) {
            ++vi_unique_cnt;
            ++latin_cnt;
        } else if ((cp >= 'a' && cp <= 'z') || (cp >= 0x00C0u && cp <= 0x024Fu)) {
            ++latin_cnt;
        }

        // Distinctive European diacritics / punctuation
        switch (cp) {
            // Polish exclusive
            case 0x0105u: case 0x0107u: case 0x0119u: case 0x0142u:
            case 0x0144u: case 0x015Bu: case 0x017Au: case 0x017Cu:
                scores[L_PL] += 6.0f;
                break;
            // German exclusive / strong
            case 0x00DFu:  // ß
                scores[L_DE] += 9.0f;
                break;
            case 0x00E4u: case 0x00F6u: case 0x00FCu:  // ä ö ü
                scores[L_DE] += 4.5f;
                break;
            // Spanish exclusive
            case 0x00F1u: case 0x00BFu: case 0x00A1u:  // ñ ¿ ¡
                scores[L_ES] += 7.0f;
                break;
            // Portuguese exclusive
            case 0x00E3u: case 0x00F5u:  // ã õ
                scores[L_PT] += 7.5f;
                break;
            // French strong
            case 0x0153u: case 0x00EBu: case 0x00EFu:  // œ ë ï
                scores[L_FR] += 5.5f;
                break;
            case 0x00EAu: case 0x00EEu: case 0x00FBu:  // ê î û
                scores[L_FR] += 3.0f;
                scores[L_PT] += 1.0f;
                break;
            case 0x00E7u:  // ç (fr + pt)
                scores[L_FR] += 2.5f;
                scores[L_PT] += 3.0f;
                break;
            // Grave accents (fr + it + pt)
            case 0x00E8u: case 0x00ECu: case 0x00F2u: case 0x00F9u:  // è ì ò ù
                scores[L_IT] += 2.5f;
                scores[L_FR] += 1.5f;
                break;
            case 0x00E0u:  // à
                scores[L_FR] += 2.0f;
                scores[L_IT] += 2.0f;
                scores[L_PT] += 1.2f;
                break;
            // Acute accents (es + pt + fr + pl)
            case 0x00E9u:  // é
                scores[L_FR] += 1.8f;
                scores[L_ES] += 1.2f;
                scores[L_PT] += 1.4f;
                scores[L_IT] += 0.8f;
                break;
            case 0x00E1u: case 0x00EDu: case 0x00FAu:  // á í ú
                scores[L_ES] += 2.0f;
                scores[L_PT] += 1.8f;
                break;
            case 0x00F3u:  // ó (es + pt + pl)
                scores[L_ES] += 1.5f;
                scores[L_PT] += 1.5f;
                scores[L_PL] += 1.8f;
                break;
            default:
                break;
        }

        if (unicode_is_punctuation(raw_cp) || unicode_is_symbol(raw_cp)) {
            if (raw_cp == '\'' || raw_cp == 0x2019u) {
                // Keep ASCII apostrophe inside contractions/elisions for word matching
                if (!cur_word.empty()) cur_word.push_back('\'');
            } else {
                if (!cur_word.empty()) {
                    norm_words.push_back(std::move(cur_word));
                    cur_word.clear();
                }
                if (!lower_padded.empty() && lower_padded.back() != '_') {
                    lower_padded.push_back('_');
                }
            }
        } else {
            utf8_append(cur_word, cp);
            utf8_append(lower_padded, cp);
        }
    }
    if (!cur_word.empty()) {
        norm_words.push_back(std::move(cur_word));
    }
    if (!lower_padded.empty() && lower_padded.back() != '_') {
        lower_padded.push_back('_');
    }

    if (non_ws_chars < 4) return KIRINKI_LANG_AUTO;

    // 1. Unambiguous non-Latin script detection
    if (arabic_cnt >= 2 && arabic_cnt * 3 >= non_ws_chars) return KIRINKI_LANG_AR;
    if (hangul_cnt >= 2 && hangul_cnt * 3 >= non_ws_chars) return KIRINKI_LANG_KO;
    if (kana_cnt >= 1 && (kana_cnt + han_cnt) * 3 >= non_ws_chars) return KIRINKI_LANG_JA;
    if (han_cnt >= 2 && han_cnt * 3 >= non_ws_chars) return KIRINKI_LANG_ZH;

    // 2. Vietnamese via distinctive diacritics
    if (vi_unique_cnt >= 2 || (vi_unique_cnt >= 1 && latin_cnt <= 20)) {
        return KIRINKI_LANG_VI;
    }

    // 3. Latin-script 7-way scoring (en, es, fr, de, it, pt, pl)
    if (latin_cnt < 4) return KIRINKI_LANG_AUTO;

    // Handle French/Italian elisions like l'homme / d'un / c'est / dell'anno
    for (const auto& w : norm_words) {
        if (w.size() >= 3 && (w[1] == '\'' || (w.size() >= 4 && w[2] == '\''))) {
            if (w.rfind("c'", 0) == 0 || w.rfind("j'", 0) == 0 || w.rfind("qu'", 0) == 0 ||
                w.rfind("n'", 0) == 0 || w.rfind("s'", 0) == 0) {
                scores[L_FR] += 2.8f;
            } else if (w.rfind("d'", 0) == 0 || w.rfind("l'", 0) == 0) {
                scores[L_FR] += 1.5f;
                scores[L_IT] += 1.5f;
            }
        }
        if (w.rfind("dell'", 0) == 0 || w.rfind("nell'", 0) == 0 || w.rfind("all'", 0) == 0) {
            scores[L_IT] += 3.5f;
        }
    }

    score_word_table(norm_words, kEnWords, scores[L_EN]);
    score_word_table(norm_words, kEsWords, scores[L_ES]);
    score_word_table(norm_words, kFrWords, scores[L_FR]);
    score_word_table(norm_words, kDeWords, scores[L_DE]);
    score_word_table(norm_words, kItWords, scores[L_IT]);
    score_word_table(norm_words, kPtWords, scores[L_PT]);
    score_word_table(norm_words, kPlWords, scores[L_PL]);

    score_trigram_table(lower_padded, kEnTrigrams, scores[L_EN]);
    score_trigram_table(lower_padded, kEsTrigrams, scores[L_ES]);
    score_trigram_table(lower_padded, kFrTrigrams, scores[L_FR]);
    score_trigram_table(lower_padded, kDeTrigrams, scores[L_DE]);
    score_trigram_table(lower_padded, kItTrigrams, scores[L_IT]);
    score_trigram_table(lower_padded, kPtTrigrams, scores[L_PT]);
    score_trigram_table(lower_padded, kPlTrigrams, scores[L_PL]);

    size_t best_idx = 0;
    float best_score = scores[0];
    float second_score = -1.0f;
    for (size_t i = 1; i < L_COUNT; ++i) {
        if (scores[i] > best_score) {
            second_score = best_score;
            best_score = scores[i];
            best_idx = i;
        } else if (scores[i] > second_score) {
            second_score = scores[i];
        }
    }

    if (best_score < 2.5f || (best_score - second_score) < 0.5f) {
        return KIRINKI_LANG_AUTO;
    }
    return kLatinLangs[best_idx];
}

}  // namespace kirinki
