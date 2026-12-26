/*
 * offline_itn.cpp — Deterministic English Offline Inverse Text Normalization (ITN v2)
 *
 * Exact zero-dependency C++20 port of `offline_itn.py` (`public_repo/python/kirinki/itn.py`).
 * Uses fast deterministic scanners (zero std::regex overhead / zero lookbehind portability bugs).
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "offline_itn.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kirinki {

namespace {

/* ========================================================================== */
/* ASCII Character & String Utilities                                         */
/* ========================================================================== */

inline bool is_ascii_alpha(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool is_ascii_upper(char c) noexcept {
    return c >= 'A' && c <= 'Z';
}

inline bool is_ascii_lower(char c) noexcept {
    return c >= 'a' && c <= 'z';
}

inline bool is_ascii_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

inline bool is_ascii_alnum(char c) noexcept {
    return is_ascii_alpha(c) || is_ascii_digit(c);
}

inline bool is_word_char(char c) noexcept {
    return is_ascii_alnum(c) || c == '_';
}

inline bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

inline char to_lower_ascii(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

std::string to_lower_str(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(to_lower_ascii(c));
    return out;
}

inline bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (to_lower_ascii(a[i]) != to_lower_ascii(b[i])) return false;
    }
    return true;
}

inline bool at_word_start(std::string_view s, size_t pos) noexcept {
    if (pos >= s.size() || !is_word_char(s[pos])) return false;
    return pos == 0 || !is_word_char(s[pos - 1]);
}

inline bool at_word_end(std::string_view s, size_t end_pos) noexcept {
    if (end_pos == 0 || end_pos > s.size() || !is_word_char(s[end_pos - 1])) return false;
    return end_pos == s.size() || !is_word_char(s[end_pos]);
}

size_t skip_spaces(std::string_view s, size_t pos) noexcept {
    while (pos < s.size() && is_space(s[pos])) ++pos;
    return pos;
}

size_t skip_space_or_hyphen(std::string_view s, size_t pos) noexcept {
    while (pos < s.size() && (is_space(s[pos]) || s[pos] == '-')) ++pos;
    return pos;
}

size_t skip_space_comma_hyphen(std::string_view s, size_t pos) noexcept {
    while (pos < s.size() && (is_space(s[pos]) || s[pos] == ',' || s[pos] == '-')) ++pos;
    return pos;
}

/** Read next ASCII alpha word at `pos` (requiring word boundary at end). Returns end_pos or npos. */
size_t read_alpha_word(std::string_view s, size_t pos, std::string_view& out_word) noexcept {
    if (pos >= s.size() || !is_ascii_alpha(s[pos])) return std::string_view::npos;
    size_t e = pos;
    while (e < s.size() && is_ascii_alpha(s[e])) ++e;
    if (e < s.size() && is_word_char(s[e])) return std::string_view::npos;
    out_word = s.substr(pos, e - pos);
    return e;
}

std::string next_lower_alpha_word_after(std::string_view s, size_t pos) {
    size_t p = skip_spaces(s, pos);
    std::string_view w;
    if (read_alpha_word(s, p, w) != std::string_view::npos) {
        return to_lower_str(w);
    }
    return {};
}

bool starts_with_meridiem_after(std::string_view s, size_t pos) noexcept {
    size_t p = skip_spaces(s, pos);
    if (p >= s.size()) return false;
    char c0 = to_lower_ascii(s[p]);
    if (c0 != 'a' && c0 != 'p') return false;
    size_t q = p + 1;
    if (q < s.size() && s[q] == '.') ++q;
    if (q >= s.size() || to_lower_ascii(s[q]) != 'm') return false;
    ++q;
    // Matches `a\.?m\.?\b`
    if (q < s.size() && s[q] == '.') {
        if (q + 1 < s.size() && is_word_char(s[q + 1])) return true;
        return true;  // `\b` matches right after `m` before `.`
    }
    return q == s.size() || !is_word_char(s[q]);
}

/* ========================================================================== */
/* Lookup Tables (1:1 with offline_itn.py)                                    */
/* ========================================================================== */

struct WordVal {
    const char* word;
    int64_t val;
};

constexpr WordVal kUnits[] = {
    {"zero", 0}, {"oh", 0}, {"one", 1}, {"two", 2}, {"three", 3},
    {"four", 4}, {"five", 5}, {"six", 6}, {"seven", 7}, {"eight", 8}, {"nine", 9},
};

constexpr WordVal kTeens[] = {
    {"ten", 10}, {"eleven", 11}, {"twelve", 12}, {"thirteen", 13}, {"fourteen", 14},
    {"fifteen", 15}, {"sixteen", 16}, {"seventeen", 17}, {"eighteen", 18}, {"nineteen", 19},
};

constexpr WordVal kTens[] = {
    {"twenty", 20}, {"thirty", 30}, {"forty", 40}, {"fifty", 50},
    {"sixty", 60}, {"seventy", 70}, {"eighty", 80}, {"ninety", 90},
};

constexpr WordVal kScales[] = {
    {"hundred", 100},
    {"thousand", 1000},
    {"million", 1000000},
    {"billion", 1000000000},
};

struct OrdEntry {
    const char* word;
    int val;
    const char* formatted;
};

constexpr OrdEntry kOrdinalWords[] = {
    {"first", 1, "1st"}, {"second", 2, "2nd"}, {"third", 3, "3rd"}, {"fourth", 4, "4th"},
    {"fifth", 5, "5th"}, {"sixth", 6, "6th"}, {"seventh", 7, "7th"}, {"eighth", 8, "8th"},
    {"ninth", 9, "9th"}, {"tenth", 10, "10th"}, {"eleventh", 11, "11th"}, {"twelfth", 12, "12th"},
    {"thirteenth", 13, "13th"}, {"fourteenth", 14, "14th"}, {"fifteenth", 15, "15th"},
    {"sixteenth", 16, "16th"}, {"seventeenth", 17, "17th"}, {"eighteenth", 18, "18th"},
    {"nineteenth", 19, "19th"}, {"twentieth", 20, "20th"}, {"thirtieth", 30, "30th"},
};

constexpr const char* kMonths[] = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
};

constexpr const char* kUnitNouns[] = {
    "seconds", "second", "minutes", "minute", "hours", "hour",
    "miles", "mile", "feet", "foot", "inches", "inch",
    "pounds", "grams", "kilograms", "meters", "kilometers",
    "gb", "mb", "kb", "tb", "ms", "hz", "khz", "px",
};

constexpr const char* kEmailBlocklist[] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "to", "of", "in", "on", "for", "with", "by", "from", "or",
    "and", "but", "if", "it", "we", "he", "she", "they", "you", "i",
    "this", "that", "look", "looking", "meet", "meeting", "back",
    "live", "work", "working", "stay", "staying", "start", "starting",
    "end", "ending", "arrived", "arrive",
};

constexpr const char* kEmailTlds[] = {
    "com", "org", "net", "io", "ai", "dev", "app", "edu", "gov", "co",
};

constexpr const char* kDomainExts[] = {
    "com", "org", "net", "io", "ai", "co", "dev", "app", "edu", "gov",
    "ts", "tsx", "js", "jsx", "py", "swift", "rs", "go", "json", "yaml",
    "yml", "toml", "md", "sql", "sh", "html", "css",
};

constexpr const char* kSlashBlocklist[] = {
    "and", "or", "yes", "no", "true", "false", "he", "she", "they", "him", "her", "his",
    "it", "a", "an", "the", "to", "in", "on", "at", "for", "with", "by", "of", "is", "are",
    "was", "were", "be", "if", "so", "not", "this", "that", "either", "neither", "both",
};

constexpr const char* kTimeFollowExtra[] = {
    "hundred", "thousand", "million", "billion", "percent", "dollars", "dollar",
    "cents", "cent", "days", "day", "weeks", "week", "months", "month", "years", "year",
    "requests", "commits", "people", "items", "times", "blocks", "floors", "rooms",
    "street", "st", "avenue", "ave", "road", "rd", "lane", "ln", "court", "ct",
    "drive", "dr", "boulevard", "blvd", "way", "place", "pl",
};

constexpr const char* kStreetSuffixes[] = {
    "Street", "St", "Avenue", "Ave", "Road", "Rd", "Lane", "Ln", "Court", "Ct",
    "Drive", "Dr", "Boulevard", "Blvd", "Way", "Place", "Pl", "Parkway", "Pkwy",
    "Circle", "Cir", "Trail", "Trl",
};

constexpr const char* kLabeledIds[] = {
    "invoice", "order", "ticket", "issue", "case", "confirmation",
    "ext", "extension", "pin", "port", "code",
};

constexpr const char* kLabeledSmallInts[] = {
    "version", "build", "terminal", "gate", "tier", "phase",
    "step", "part", "chapter", "room", "floor",
};

constexpr const char* kTimePreps[] = {
    "at", "around", "by", "until", "till", "before", "after",
};

template <size_t N>
bool in_list_ci(std::string_view w, const char* const (&arr)[N]) noexcept {
    for (size_t i = 0; i < N; ++i) {
        if (iequals(w, arr[i])) return true;
    }
    return false;
}

template <size_t N>
bool in_list_cs(std::string_view w, const char* const (&arr)[N]) noexcept {
    for (size_t i = 0; i < N; ++i) {
        if (w == arr[i]) return true;
    }
    return false;
}

template <size_t N>
std::optional<int64_t> lookup_val_ci(std::string_view w, const WordVal (&arr)[N]) noexcept {
    for (size_t i = 0; i < N; ++i) {
        if (iequals(w, arr[i].word)) return arr[i].val;
    }
    return std::nullopt;
}

bool is_digit_word(std::string_view w) noexcept {
    return lookup_val_ci(w, kUnits).has_value();
}

bool is_nonzero_digit_word(std::string_view w) noexcept {
    auto v = lookup_val_ci(w, kUnits);
    return v.has_value() && *v >= 1 && *v <= 9;
}

bool is_hour_word(std::string_view w) noexcept {
    if (is_nonzero_digit_word(w)) return true;
    return iequals(w, "ten") || iequals(w, "eleven") || iequals(w, "twelve");
}

bool is_num_word_no_a(std::string_view w) noexcept {
    if (iequals(w, "oh")) return false;
    return lookup_val_ci(w, kUnits).has_value() ||
           lookup_val_ci(w, kTeens).has_value() ||
           lookup_val_ci(w, kTens).has_value() ||
           lookup_val_ci(w, kScales).has_value();
}

bool is_time_follow_blocked(std::string_view w) noexcept {
    return in_list_ci(w, kUnitNouns) || in_list_ci(w, kTimeFollowExtra);
}

/* ========================================================================== */
/* Formatting Helpers                                                         */
/* ========================================================================== */

std::string format_with_commas(int64_t n) {
    bool neg = n < 0;
    uint64_t u = neg ? static_cast<uint64_t>(-n) : static_cast<uint64_t>(n);
    std::string raw = std::to_string(u);
    std::string out;
    out.reserve(raw.size() + raw.size() / 3 + 1);
    if (neg) out.push_back('-');
    const size_t len = raw.size();
    for (size_t i = 0; i < len; ++i) {
        if (i > 0 && ((len - i) % 3) == 0) out.push_back(',');
        out.push_back(raw[i]);
    }
    return out;
}

std::string format_int(int64_t n) {
    if (n >= 10000 || n <= -10000) return format_with_commas(n);
    return std::to_string(n);
}

std::string format_currency_amount(int64_t n, std::optional<int64_t> cents = std::nullopt) {
    if (cents.has_value()) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), ".%02lld", static_cast<long long>(*cents));
        if (n >= 10000) return "$" + format_with_commas(n) + buf;
        return "$" + std::to_string(n) + buf;
    }
    if (n >= 1000000LL && (n % 1000000LL) == 0) {
        return "$" + std::to_string(n / 1000000LL) + " million";
    }
    if (n >= 1000000000LL && (n % 1000000000LL) == 0) {
        return "$" + std::to_string(n / 1000000000LL) + " billion";
    }
    if (n >= 1000) return "$" + format_with_commas(n);
    return "$" + std::to_string(n);
}

std::string ordinal_suffix(int n) {
    int mod100 = n % 100;
    if (mod100 >= 11 && mod100 <= 13) return std::to_string(n) + "th";
    switch (n % 10) {
        case 1: return std::to_string(n) + "st";
        case 2: return std::to_string(n) + "nd";
        case 3: return std::to_string(n) + "rd";
        default: return std::to_string(n) + "th";
    }
}

std::vector<std::string> split_space_hyphen_lower(std::string_view s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (is_space(s[i]) || s[i] == '-')) ++i;
        size_t st = i;
        while (i < s.size() && !is_space(s[i]) && s[i] != '-') ++i;
        if (i > st) out.push_back(to_lower_str(s.substr(st, i - st)));
    }
    return out;
}

std::vector<std::string> split_space_comma_hyphen_lower(std::string_view s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (is_space(s[i]) || s[i] == ',' || s[i] == '-')) ++i;
        size_t st = i;
        while (i < s.size() && !is_space(s[i]) && s[i] != ',' && s[i] != '-') ++i;
        if (i > st) out.push_back(to_lower_str(s.substr(st, i - st)));
    }
    return out;
}

std::optional<std::string> parse_decimal_phrase(std::string_view int_part, std::string_view frac_part) {
    auto int_val = parse_number_words(int_part);
    if (!int_val.has_value()) return std::nullopt;
    auto frac_toks = split_space_hyphen_lower(frac_part);
    if (frac_toks.empty()) return std::nullopt;

    bool all_digits = true;
    std::string digits;
    for (const auto& t : frac_toks) {
        auto dv = lookup_val_ci(t, kUnits);
        if (!dv.has_value()) {
            all_digits = false;
            break;
        }
        digits.push_back(static_cast<char>('0' + *dv));
    }
    if (all_digits) {
        return std::to_string(*int_val) + "." + digits;
    }
    auto frac_val = parse_number_words(frac_part);
    if (frac_val.has_value() && *frac_val >= 0 && *frac_val < 1000) {
        return std::to_string(*int_val) + "." + std::to_string(*frac_val);
    }
    return std::nullopt;
}

std::optional<std::string> parse_ordinal(std::string_view text) {
    auto toks = split_space_hyphen_lower(text);
    if (toks.size() == 1) {
        for (const auto& e : kOrdinalWords) {
            if (toks[0] == e.word) return std::string(e.formatted);
        }
        return std::nullopt;
    }
    if (toks.size() == 2) {
        auto tval = lookup_val_ci(toks[0], kTens);
        if (tval.has_value()) {
            for (const auto& e : kOrdinalWords) {
                if (toks[1] == e.word) {
                    return ordinal_suffix(static_cast<int>(*tval) + e.val);
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<std::string> parse_digit_run_or_pair(std::string_view phrase) {
    auto tokens = split_space_comma_hyphen_lower(phrase);
    if (tokens.empty()) return std::nullopt;

    if (tokens.size() >= 3) {
        bool all_d = true;
        std::string digits;
        for (const auto& t : tokens) {
            auto dv = lookup_val_ci(t, kUnits);
            if (!dv.has_value()) {
                all_d = false;
                break;
            }
            digits.push_back(static_cast<char>('0' + *dv));
        }
        if (all_d) return digits;
    }

    auto parse_10_99 = [](const std::vector<std::string>& toks, size_t s, size_t len) -> std::optional<int> {
        if (len == 1) {
            if (auto v = lookup_val_ci(toks[s], kTeens)) return static_cast<int>(*v);
            if (auto v = lookup_val_ci(toks[s], kTens)) return static_cast<int>(*v);
        } else if (len == 2) {
            auto tv = lookup_val_ci(toks[s], kTens);
            auto uv = lookup_val_ci(toks[s + 1], kUnits);
            if (tv.has_value() && uv.has_value() && toks[s + 1] != "oh") {
                return static_cast<int>(*tv + *uv);
            }
        }
        return std::nullopt;
    };

    auto parse_second_pair = [&](const std::vector<std::string>& toks, size_t s, size_t len) -> std::optional<std::string> {
        if (len == 2 && toks[s] == "oh") {
            auto uv = lookup_val_ci(toks[s + 1], kUnits);
            if (uv.has_value() && toks[s + 1] != "oh") {
                return "0" + std::to_string(*uv);
            }
        }
        if (auto v = parse_10_99(toks, s, len)) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "%02d", *v);
            return std::string(buf);
        }
        return std::nullopt;
    };

    // 3-digit: [1..9] + second_pair
    if (tokens.size() >= 2 && tokens[0] != "oh") {
        if (auto u0 = lookup_val_ci(tokens[0], kUnits)) {
            if (*u0 >= 1 && *u0 <= 9) {
                if (auto sec = parse_second_pair(tokens, 1, tokens.size() - 1)) {
                    return std::to_string(*u0) + *sec;
                }
            }
        }
    }

    // 4-digit: first_pair(10..99) + second_pair(01..99)
    for (size_t split_i : {size_t(1), size_t(2)}) {
        if (split_i < tokens.size()) {
            auto first = parse_10_99(tokens, 0, split_i);
            auto sec = parse_second_pair(tokens, split_i, tokens.size() - split_i);
            if (first.has_value() && sec.has_value()) {
                return std::to_string(*first) + *sec;
            }
        }
    }

    if (auto val = parse_number_words(phrase)) {
        return std::to_string(*val);
    }
    return std::nullopt;
}

/* ========================================================================== */
/* Phrase Scanners (matching Python regex building blocks exactly)            */
/* ========================================================================== */

/**
 * Match `_NUM_PHRASE_PATTERN` starting at `pos` (must be at word start).
 * Returns greedy longest end position, or `npos` if no match.
 */
size_t match_num_phrase(std::string_view s, size_t pos) noexcept {
    if (!at_word_start(s, pos)) return std::string_view::npos;
    std::string_view w0;
    size_t e = read_alpha_word(s, pos, w0);
    if (e == std::string_view::npos) return std::string_view::npos;

    size_t cur = std::string_view::npos;
    if (iequals(w0, "a")) {
        size_t p1 = skip_spaces(s, e);
        if (p1 > e) {
            std::string_view w1;
            size_t e1 = read_alpha_word(s, p1, w1);
            if (e1 != std::string_view::npos && lookup_val_ci(w1, kScales).has_value()) {
                cur = e1;
            }
        }
    } else if (is_num_word_no_a(w0)) {
        cur = e;
    }
    if (cur == std::string_view::npos) return std::string_view::npos;

    // Repeat `(?:[\s-]+(?:and[\s-]+)?<num_word>)*`
    while (true) {
        size_t sep_end = skip_space_or_hyphen(s, cur);
        if (sep_end == cur) break;
        std::string_view w;
        size_t we = read_alpha_word(s, sep_end, w);
        if (we == std::string_view::npos) break;
        if (iequals(w, "and")) {
            size_t sep2 = skip_space_or_hyphen(s, we);
            if (sep2 == we) break;
            std::string_view w2;
            size_t we2 = read_alpha_word(s, sep2, w2);
            if (we2 == std::string_view::npos || !is_num_word_no_a(w2)) break;
            cur = we2;
        } else if (is_num_word_no_a(w)) {
            cur = we;
        } else {
            break;
        }
    }
    return cur;
}

/**
 * Enumerate all valid `_NUM_PHRASE_PATTERN` prefix end positions starting at `pos`
 * (longest first, mirroring regex backtracking when followed by e.g. `point` / `dollars`).
 */
std::vector<size_t> match_num_phrase_ends_desc(std::string_view s, size_t pos) {
    std::vector<size_t> ends;
    if (!at_word_start(s, pos)) return ends;
    std::string_view w0;
    size_t e = read_alpha_word(s, pos, w0);
    if (e == std::string_view::npos) return ends;

    size_t cur = std::string_view::npos;
    if (iequals(w0, "a")) {
        size_t p1 = skip_spaces(s, e);
        if (p1 > e) {
            std::string_view w1;
            size_t e1 = read_alpha_word(s, p1, w1);
            if (e1 != std::string_view::npos && lookup_val_ci(w1, kScales).has_value()) {
                cur = e1;
            }
        }
    } else if (is_num_word_no_a(w0)) {
        cur = e;
    }
    if (cur == std::string_view::npos) return ends;

    ends.push_back(cur);
    while (true) {
        size_t sep_end = skip_space_or_hyphen(s, cur);
        if (sep_end == cur) break;
        std::string_view w;
        size_t we = read_alpha_word(s, sep_end, w);
        if (we == std::string_view::npos) break;
        if (iequals(w, "and")) {
            size_t sep2 = skip_space_or_hyphen(s, we);
            if (sep2 == we) break;
            std::string_view w2;
            size_t we2 = read_alpha_word(s, sep2, w2);
            if (we2 == std::string_view::npos || !is_num_word_no_a(w2)) break;
            cur = we2;
            ends.push_back(cur);
        } else if (is_num_word_no_a(w)) {
            cur = we;
            ends.push_back(cur);
        } else {
            break;
        }
    }
    std::reverse(ends.begin(), ends.end());
    return ends;
}

/** Match `_TEN_TO_99_RE_PART` starting at `pos`. */
size_t match_ten_to_99(std::string_view s, size_t pos) noexcept {
    std::string_view w;
    size_t e = read_alpha_word(s, pos, w);
    if (e == std::string_view::npos) return std::string_view::npos;
    if (lookup_val_ci(w, kTeens).has_value()) return e;
    if (lookup_val_ci(w, kTens).has_value()) {
        size_t sep = skip_space_or_hyphen(s, e);
        if (sep > e) {
            std::string_view w2;
            size_t e2 = read_alpha_word(s, sep, w2);
            if (e2 != std::string_view::npos && is_nonzero_digit_word(w2)) {
                return e2;
            }
        }
        return e;
    }
    return std::string_view::npos;
}

/** Match `_MINUTE_WORD_RE_PART` starting at `pos`. */
size_t match_minute_word(std::string_view s, size_t pos) noexcept {
    std::string_view w;
    size_t e = read_alpha_word(s, pos, w);
    if (e == std::string_view::npos) return std::string_view::npos;
    if (iequals(w, "oh")) {
        size_t p1 = skip_spaces(s, e);
        if (p1 > e) {
            std::string_view w2;
            size_t e2 = read_alpha_word(s, p1, w2);
            if (e2 != std::string_view::npos && is_nonzero_digit_word(w2)) return e2;
        }
        return std::string_view::npos;
    }
    if (lookup_val_ci(w, kTeens).has_value()) return e;
    if (iequals(w, "twenty") || iequals(w, "thirty") || iequals(w, "forty") || iequals(w, "fifty")) {
        size_t sep = skip_space_or_hyphen(s, e);
        if (sep > e) {
            std::string_view w2;
            size_t e2 = read_alpha_word(s, sep, w2);
            if (e2 != std::string_view::npos && is_nonzero_digit_word(w2)) return e2;
        }
        return e;
    }
    return std::string_view::npos;
}

/** Match `oh <1..9> | <ten_to_99>` starting at `pos`. */
size_t match_second_pair_part(std::string_view s, size_t pos) noexcept {
    std::string_view w;
    size_t e = read_alpha_word(s, pos, w);
    if (e != std::string_view::npos && iequals(w, "oh")) {
        size_t p1 = skip_spaces(s, e);
        if (p1 > e) {
            std::string_view w2;
            size_t e2 = read_alpha_word(s, p1, w2);
            if (e2 != std::string_view::npos && is_nonzero_digit_word(w2)) return e2;
        }
    }
    return match_ten_to_99(s, pos);
}

/**
 * Match `_DIGIT_RUN_OR_PAIR_RE_PART` starting at `pos`:
 *   1) 3..8 single-digit words separated by `[\s,-]+`
 *   2) `<ten_to_99> [\s-]+ (oh <1..9> | <ten_to_99>)`
 *   3) `<1..9> [\s-]+ (oh <1..9> | <ten_to_99>)`
 */
size_t match_digit_run_or_pair(std::string_view s, size_t pos) noexcept {
    if (!at_word_start(s, pos)) return std::string_view::npos;

    // Branch 1: digit ([\s,-]+ digit){2,7}
    {
        std::string_view w;
        size_t e = read_alpha_word(s, pos, w);
        if (e != std::string_view::npos && is_digit_word(w)) {
            int count = 1;
            size_t cur = e;
            while (count < 8) {
                size_t sep = skip_space_comma_hyphen(s, cur);
                if (sep == cur) break;
                std::string_view wn;
                size_t en = read_alpha_word(s, sep, wn);
                if (en == std::string_view::npos || !is_digit_word(wn)) break;
                cur = en;
                ++count;
            }
            if (count >= 3) return cur;
        }
    }

    // Branch 2: ten_to_99 [\s-]+ second_pair
    {
        // Try full ten_to_99 first (e.g. "forty four" + "twenty"), then single tens word (e.g. "twenty" + "forty")
        std::string_view w0;
        size_t e0 = read_alpha_word(s, pos, w0);
        if (e0 != std::string_view::npos) {
            size_t cand_first_ends[2] = {std::string_view::npos, std::string_view::npos};
            int n_cands = 0;
            if (lookup_val_ci(w0, kTeens).has_value()) {
                cand_first_ends[n_cands++] = e0;
            } else if (lookup_val_ci(w0, kTens).has_value()) {
                size_t sep = skip_space_or_hyphen(s, e0);
                if (sep > e0) {
                    std::string_view w1;
                    size_t e1 = read_alpha_word(s, sep, w1);
                    if (e1 != std::string_view::npos && is_nonzero_digit_word(w1)) {
                        cand_first_ends[n_cands++] = e1;
                    }
                }
                cand_first_ends[n_cands++] = e0;
            }
            for (int i = 0; i < n_cands; ++i) {
                size_t fe = cand_first_ends[i];
                size_t sep = skip_space_or_hyphen(s, fe);
                if (sep > fe) {
                    size_t se = match_second_pair_part(s, sep);
                    if (se != std::string_view::npos) return se;
                }
            }
        }
    }

    // Branch 3: nonzero_digit [\s-]+ second_pair
    {
        std::string_view w0;
        size_t e0 = read_alpha_word(s, pos, w0);
        if (e0 != std::string_view::npos && is_nonzero_digit_word(w0)) {
            size_t sep = skip_space_or_hyphen(s, e0);
            if (sep > e0) {
                size_t se = match_second_pair_part(s, sep);
                if (se != std::string_view::npos) return se;
            }
        }
    }

    return std::string_view::npos;
}

/** Match `(?:digit(?:\s+digit)*)` starting at `pos`. */
size_t match_space_digit_words(std::string_view s, size_t pos) noexcept {
    std::string_view w;
    size_t e = read_alpha_word(s, pos, w);
    if (e == std::string_view::npos || !is_digit_word(w)) return std::string_view::npos;
    size_t cur = e;
    while (true) {
        size_t sp = skip_spaces(s, cur);
        if (sp == cur) break;
        std::string_view wn;
        size_t en = read_alpha_word(s, sp, wn);
        if (en == std::string_view::npos || !is_digit_word(wn)) break;
        cur = en;
    }
    return cur;
}

/** Match `a\.?m\.?|p\.?m\.?` ending at word boundary (without eating trailing sentence period). */
bool match_meridiem(std::string_view s, size_t pos, size_t& out_end, std::string& out_norm) {
    if (pos >= s.size()) return false;
    char c0 = to_lower_ascii(s[pos]);
    if (c0 != 'a' && c0 != 'p') return false;
    size_t q = pos + 1;
    if (q < s.size() && s[q] == '.') ++q;
    if (q >= s.size() || to_lower_ascii(s[q]) != 'm') return false;
    ++q;
    // Match trailing optional dot ONLY if a word char follows (Wait: in Python `a\.?m\.?\b`:
    // if text is `"7:15 a.m. tomorrow"`, after `.` is `' '` (non-word) so `\.` CANNOT end at `\b`;
    // Python backtracks `\.?` so match ends at `m`! Wait: if text is `"a.m.x"`, `\b` matches between `.` and `x`.)
    if (q < s.size() && s[q] == '.') {
        if (q + 1 < s.size() && is_word_char(s[q + 1])) {
            out_end = q + 1;
            out_norm = (c0 == 'a') ? "AM" : "PM";
            return true;
        }
        // Backtrack: `\b` matches between `m` (word) and `.` (non-word)
        out_end = q;
        out_norm = (c0 == 'a') ? "AM" : "PM";
        return true;
    }
    if (q < s.size() && is_word_char(s[q])) return false;
    out_end = q;
    out_norm = (c0 == 'a') ? "AM" : "PM";
    return true;
}

/* ========================================================================== */
/* Ordered Transformation Passes (1:1 with offline_itn.py)                    */
/* ========================================================================== */

std::string replace_emails(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        if (at_word_start(text, i) && is_ascii_alpha(text[i])) {
            size_t u_end = i + 1;
            while (u_end < n && (u_end - i) < 31 &&
                   (is_ascii_alnum(text[u_end]) || text[u_end] == '.' ||
                    text[u_end] == '_' || text[u_end] == '-')) {
                ++u_end;
            }
            if ((u_end - i) >= 2) {
                size_t p = skip_spaces(text, u_end);
                std::string_view at_w;
                size_t at_end = (p > u_end) ? read_alpha_word(text, p, at_w) : std::string_view::npos;
                if (at_end != std::string_view::npos && iequals(at_w, "at")) {
                    size_t d_start = skip_spaces(text, at_end);
                    if (d_start > at_end && d_start < n && is_ascii_alpha(text[d_start])) {
                        size_t d_end = d_start + 1;
                        while (d_end < n && (d_end - d_start) < 31 &&
                               (is_ascii_alnum(text[d_end]) || text[d_end] == '-')) {
                            ++d_end;
                        }
                        if ((d_end - d_start) >= 2) {
                            size_t p2 = skip_spaces(text, d_end);
                            std::string_view dot_w;
                            size_t dot_end = (p2 > d_end) ? read_alpha_word(text, p2, dot_w) : std::string_view::npos;
                            if (dot_end != std::string_view::npos && iequals(dot_w, "dot")) {
                                size_t t_start = skip_spaces(text, dot_end);
                                std::string_view tld_w;
                                size_t t_end = (t_start > dot_end) ? read_alpha_word(text, t_start, tld_w) : std::string_view::npos;
                                if (t_end != std::string_view::npos && in_list_ci(tld_w, kEmailTlds)) {
                                    std::string_view user = std::string_view(text).substr(i, u_end - i);
                                    std::string_view dom = std::string_view(text).substr(d_start, d_end - d_start);
                                    if (!in_list_ci(user, kEmailBlocklist) && !in_list_ci(dom, kEmailBlocklist)) {
                                        out.append(to_lower_str(user));
                                        out.push_back('@');
                                        out.append(to_lower_str(dom));
                                        out.push_back('.');
                                        out.append(to_lower_str(tld_w));
                                        i = t_end;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out.push_back(text[i++]);
    }
    return out;
}

std::string replace_domains_and_files(const std::string& text) {
    auto read_ident = [&](size_t st) -> size_t {
        if (st >= text.size() || !is_ascii_alpha(text[st])) return std::string_view::npos;
        size_t e = st + 1;
        while (e < text.size() && (e - st) < 31 &&
               (is_ascii_alnum(text[e]) || text[e] == '_' || text[e] == '-')) {
            ++e;
        }
        return ((e - st) >= 2) ? e : std::string_view::npos;
    };

    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        if (at_word_start(text, i) && (i == 0 || text[i - 1] != '@')) {
            size_t p1_end = read_ident(i);
            if (p1_end != std::string_view::npos) {
                size_t sp1 = skip_spaces(text, p1_end);
                std::string_view dot1;
                size_t d1_end = (sp1 > p1_end) ? read_alpha_word(text, sp1, dot1) : std::string_view::npos;
                if (d1_end != std::string_view::npos && iequals(dot1, "dot")) {
                    size_t next1 = skip_spaces(text, d1_end);
                    if (next1 > d1_end) {
                        bool matched = false;
                        // Try 3-part first: p1 dot p2 dot ext
                        size_t p2_end = read_ident(next1);
                        if (p2_end != std::string_view::npos) {
                            size_t sp2 = skip_spaces(text, p2_end);
                            std::string_view dot2;
                            size_t d2_end = (sp2 > p2_end) ? read_alpha_word(text, sp2, dot2) : std::string_view::npos;
                            if (d2_end != std::string_view::npos && iequals(dot2, "dot")) {
                                size_t next2 = skip_spaces(text, d2_end);
                                std::string_view ext;
                                size_t ext_end = (next2 > d2_end) ? read_alpha_word(text, next2, ext) : std::string_view::npos;
                                if (ext_end != std::string_view::npos && in_list_ci(ext, kDomainExts)) {
                                    std::string_view s1 = std::string_view(text).substr(i, p1_end - i);
                                    std::string_view s2 = std::string_view(text).substr(next1, p2_end - next1);
                                    if (!in_list_ci(s1, kEmailBlocklist) && !in_list_ci(s2, kEmailBlocklist)) {
                                        out.append(to_lower_str(s1));
                                        out.push_back('.');
                                        out.append(to_lower_str(s2));
                                        out.push_back('.');
                                        out.append(to_lower_str(ext));
                                        i = ext_end;
                                        matched = true;
                                    }
                                }
                            }
                        }
                        if (matched) continue;

                        // Try 2-part: p1 dot ext
                        std::string_view ext;
                        size_t ext_end = read_alpha_word(text, next1, ext);
                        if (ext_end != std::string_view::npos && in_list_ci(ext, kDomainExts)) {
                            std::string_view s1 = std::string_view(text).substr(i, p1_end - i);
                            if (!in_list_ci(s1, kEmailBlocklist)) {
                                out.append(to_lower_str(s1));
                                out.push_back('.');
                                out.append(to_lower_str(ext));
                                i = ext_end;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        out.push_back(text[i++]);
    }
    return out;
}

std::string replace_doctor_title(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        if (at_word_start(text, i) && i + 6 <= n &&
            std::string_view(text).substr(i, 6) == "Doctor" &&
            at_word_end(text, i + 6)) {
            size_t sp = skip_spaces(text, i + 6);
            if (sp > i + 6 && sp < n && is_ascii_upper(text[sp])) {
                size_t e = sp + 1;
                while (e < n && (e - sp) < 31 &&
                       (is_ascii_alpha(text[e]) || text[e] == '\'' || text[e] == '-')) {
                    ++e;
                }
                if ((e - sp) >= 2 && at_word_end(text, e)) {
                    out.append("Dr. ");
                    out.append(text, sp, e - sp);
                    i = e;
                    continue;
                }
            }
        }
        out.push_back(text[i++]);
    }
    return out;
}

std::string replace_phone_numbers(const std::string& text) {
    // Pass 1: 10-digit spoken phone
    std::string mid;
    mid.reserve(text.size());
    {
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            if (at_word_start(text, i)) {
                char digits[10];
                size_t cur = i;
                bool ok = true;
                for (int k = 0; k < 10; ++k) {
                    if (k > 0) {
                        size_t sep = skip_space_comma_hyphen(text, cur);
                        if (sep == cur) { ok = false; break; }
                        cur = sep;
                    }
                    std::string_view w;
                    size_t we = read_alpha_word(text, cur, w);
                    if (we == std::string_view::npos) { ok = false; break; }
                    auto dv = lookup_val_ci(w, kUnits);
                    if (!dv.has_value()) { ok = false; break; }
                    digits[k] = static_cast<char>('0' + *dv);
                    cur = we;
                }
                if (ok) {
                    mid.push_back('(');
                    mid.append(digits, 3);
                    mid.append(") ");
                    mid.append(digits + 3, 3);
                    mid.push_back('-');
                    mid.append(digits + 6, 4);
                    i = cur;
                    continue;
                }
            }
            mid.push_back(text[i++]);
        }
    }

    // Pass 2: 7-digit contextual phone
    std::string out;
    out.reserve(mid.size());
    {
        size_t i = 0;
        const size_t n = mid.size();
        while (i < n) {
            if (at_word_start(mid, i)) {
                std::string_view w0;
                size_t e0 = read_alpha_word(mid, i, w0);
                if (e0 != std::string_view::npos) {
                    size_t prefix_end = std::string_view::npos;
                    if (iequals(w0, "number") || iequals(w0, "phone") || iequals(w0, "fax")) {
                        prefix_end = e0;
                        size_t sp = skip_spaces(mid, e0);
                        if (sp > e0) {
                            std::string_view w1;
                            size_t e1 = read_alpha_word(mid, sp, w1);
                            if (e1 != std::string_view::npos && iequals(w1, "is")) {
                                prefix_end = e1;
                            }
                        }
                    } else if (iequals(w0, "call") || iequals(w0, "text") || iequals(w0, "dial")) {
                        prefix_end = e0;
                    }
                    if (prefix_end != std::string_view::npos) {
                        size_t cur = skip_spaces(mid, prefix_end);
                        if (cur > prefix_end) {
                            char digits[7];
                            bool ok = true;
                            for (int k = 0; k < 7; ++k) {
                                if (k > 0) {
                                    size_t sep = skip_space_comma_hyphen(mid, cur);
                                    if (sep == cur) { ok = false; break; }
                                    cur = sep;
                                }
                                std::string_view w;
                                size_t we = read_alpha_word(mid, cur, w);
                                if (we == std::string_view::npos) { ok = false; break; }
                                auto dv = lookup_val_ci(w, kUnits);
                                if (!dv.has_value()) { ok = false; break; }
                                digits[k] = static_cast<char>('0' + *dv);
                                cur = we;
                            }
                            if (ok) {
                                out.append(mid, i, prefix_end - i);
                                out.push_back(' ');
                                out.append(digits, 3);
                                out.push_back('-');
                                out.append(digits + 3, 4);
                                i = cur;
                                continue;
                            }
                        }
                    }
                }
            }
            out.push_back(mid[i++]);
        }
    }
    return out;
}

std::string replace_identifiers(const std::string& text) {
    // 1) _HASH_ID_RE: (hash|pound) (digit_run_or_pair | num_phrase)
    std::string s1;
    s1.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i)) {
            std::string_view w0;
            size_t e0 = read_alpha_word(text, i, w0);
            if (e0 != std::string_view::npos && (iequals(w0, "hash") || iequals(w0, "pound"))) {
                size_t p = skip_spaces(text, e0);
                if (p > e0) {
                    size_t end_m = match_digit_run_or_pair(text, p);
                    if (end_m == std::string_view::npos) {
                        end_m = match_num_phrase(text, p);
                    }
                    if (end_m != std::string_view::npos) {
                        auto parsed = parse_digit_run_or_pair(std::string_view(text).substr(p, end_m - p));
                        if (parsed.has_value()) {
                            s1.push_back('#');
                            s1.append(*parsed);
                            i = end_m;
                            continue;
                        }
                    }
                }
            }
        }
        s1.push_back(text[i++]);
    }

    // 2) _LABELED_ID_RE
    std::string s2;
    s2.reserve(s1.size());
    for (size_t i = 0; i < s1.size();) {
        if (at_word_start(s1, i)) {
            std::string_view label;
            size_t e0 = read_alpha_word(s1, i, label);
            if (e0 != std::string_view::npos && in_list_ci(label, kLabeledIds)) {
                size_t p = skip_spaces(s1, e0);
                if (p > e0) {
                    std::string_view sep_kw;
                    size_t num_start = p;
                    std::string_view maybe_kw;
                    size_t kw_end = read_alpha_word(s1, p, maybe_kw);
                    if (kw_end != std::string_view::npos &&
                        (iequals(maybe_kw, "number") || iequals(maybe_kw, "hash") || iequals(maybe_kw, "pound"))) {
                        size_t p2 = skip_spaces(s1, kw_end);
                        if (p2 > kw_end) {
                            sep_kw = maybe_kw;
                            num_start = p2;
                        }
                    }
                    size_t end_m = match_digit_run_or_pair(s1, num_start);
                    if (end_m != std::string_view::npos) {
                        auto parsed = parse_digit_run_or_pair(std::string_view(s1).substr(num_start, end_m - num_start));
                        if (parsed.has_value()) {
                            s2.append(label);
                            if (iequals(sep_kw, "hash") || iequals(sep_kw, "pound")) {
                                s2.append(" #");
                            } else {
                                s2.push_back(' ');
                            }
                            s2.append(*parsed);
                            i = end_m;
                            continue;
                        }
                    }
                }
            }
        }
        s2.push_back(s1[i++]);
    }

    // 3) _QUARTER_RE: `\b(Q)\s+(one|two|three|four)\b` (case-sensitive!)
    std::string s3;
    s3.reserve(s2.size());
    for (size_t i = 0; i < s2.size();) {
        if (at_word_start(s2, i) && s2[i] == 'Q' && at_word_end(s2, i + 1)) {
            size_t p = skip_spaces(s2, i + 1);
            if (p > i + 1) {
                std::string_view qnum;
                size_t qe = read_alpha_word(s2, p, qnum);
                if (qe != std::string_view::npos &&
                    (qnum == "one" || qnum == "two" || qnum == "three" || qnum == "four")) {
                    auto v = lookup_val_ci(qnum, kUnits);
                    s3.push_back('Q');
                    s3.append(std::to_string(*v));
                    i = qe;
                    continue;
                }
            }
        }
        s3.push_back(s2[i++]);
    }

    // 4) _LABELED_SMALL_INT_RE: label + (one..nine)(?!\s+point\b)
    std::string s4;
    s4.reserve(s3.size());
    for (size_t i = 0; i < s3.size();) {
        if (at_word_start(s3, i)) {
            std::string_view label;
            size_t e0 = read_alpha_word(s3, i, label);
            if (e0 != std::string_view::npos && in_list_ci(label, kLabeledSmallInts)) {
                size_t p = skip_spaces(s3, e0);
                if (p > e0) {
                    std::string_view d;
                    size_t de = read_alpha_word(s3, p, d);
                    if (de != std::string_view::npos && is_nonzero_digit_word(d)) {
                        // Negative lookahead `(?!\s+point\b)`
                        bool followed_by_point = false;
                        size_t ap = skip_spaces(s3, de);
                        if (ap > de) {
                            std::string_view nw;
                            if (read_alpha_word(s3, ap, nw) != std::string_view::npos && iequals(nw, "point")) {
                                followed_by_point = true;
                            }
                        }
                        if (!followed_by_point) {
                            auto v = lookup_val_ci(d, kUnits);
                            s4.append(label);
                            s4.push_back(' ');
                            s4.append(std::to_string(*v));
                            i = de;
                            continue;
                        }
                    }
                }
            }
        }
        s4.push_back(s3[i++]);
    }
    return s4;
}

std::string replace_versions(const std::string& text) {
    // 1) _VERSION_DECIMAL_RE
    std::string s1;
    s1.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i) && to_lower_ascii(text[i]) == 'v' && at_word_end(text, i + 1)) {
            size_t p = skip_spaces(text, i + 1);
            if (p > i + 1) {
                auto num_ends = match_num_phrase_ends_desc(text, p);
                bool replaced = false;
                for (size_t ne : num_ends) {
                    size_t sp1 = skip_spaces(text, ne);
                    std::string_view pt_w;
                    size_t pt_end = (sp1 > ne) ? read_alpha_word(text, sp1, pt_w) : std::string_view::npos;
                    if (pt_end != std::string_view::npos && iequals(pt_w, "point")) {
                        size_t fp = skip_spaces(text, pt_end);
                        if (fp > pt_end) {
                            size_t fe = match_space_digit_words(text, fp);
                            if (fe == std::string_view::npos) {
                                fe = match_num_phrase(text, fp);
                                if (fe != std::string_view::npos) {
                                    // Optional trailing `(?:\s+digit)*`
                                    while (true) {
                                        size_t sp2 = skip_spaces(text, fe);
                                        if (sp2 == fe) break;
                                        std::string_view dw;
                                        size_t de = read_alpha_word(text, sp2, dw);
                                        if (de == std::string_view::npos || !is_digit_word(dw)) break;
                                        fe = de;
                                    }
                                }
                            }
                            if (fe != std::string_view::npos) {
                                auto dec = parse_decimal_phrase(
                                    std::string_view(text).substr(p, ne - p),
                                    std::string_view(text).substr(fp, fe - fp)
                                );
                                if (dec.has_value()) {
                                    s1.push_back('v');
                                    s1.append(*dec);
                                    i = fe;
                                    replaced = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (replaced) continue;
            }
        }
        s1.push_back(text[i++]);
    }

    // 2) _VERSION_INT_RE: `\b(v)\s+(one..ten)\b`
    std::string s2;
    s2.reserve(s1.size());
    for (size_t i = 0; i < s1.size();) {
        if (at_word_start(s1, i) && to_lower_ascii(s1[i]) == 'v' && at_word_end(s1, i + 1)) {
            size_t p = skip_spaces(s1, i + 1);
            if (p > i + 1) {
                std::string_view w;
                size_t we = read_alpha_word(s1, p, w);
                if (we != std::string_view::npos && (is_nonzero_digit_word(w) || iequals(w, "ten"))) {
                    if (auto v = parse_number_words(w)) {
                        s2.push_back('v');
                        s2.append(std::to_string(*v));
                        i = we;
                        continue;
                    }
                }
            }
        }
        s2.push_back(s1[i++]);
    }
    return s2;
}

std::string replace_percentages(const std::string& text) {
    // 1) _DECIMAL_PERCENT_RE
    std::string s1;
    s1.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i)) {
            auto num_ends = match_num_phrase_ends_desc(text, i);
            bool replaced = false;
            for (size_t ne : num_ends) {
                size_t sp1 = skip_spaces(text, ne);
                std::string_view pt_w;
                size_t pt_end = (sp1 > ne) ? read_alpha_word(text, sp1, pt_w) : std::string_view::npos;
                if (pt_end != std::string_view::npos && iequals(pt_w, "point")) {
                    size_t fp = skip_spaces(text, pt_end);
                    if (fp > pt_end) {
                        size_t fe = match_space_digit_words(text, fp);
                        if (fe == std::string_view::npos) fe = match_num_phrase(text, fp);
                        if (fe != std::string_view::npos) {
                            size_t sp2 = skip_spaces(text, fe);
                            std::string_view pct_w;
                            size_t pct_end = (sp2 > fe) ? read_alpha_word(text, sp2, pct_w) : std::string_view::npos;
                            if (pct_end != std::string_view::npos && iequals(pct_w, "percent")) {
                                auto dec = parse_decimal_phrase(
                                    std::string_view(text).substr(i, ne - i),
                                    std::string_view(text).substr(fp, fe - fp)
                                );
                                if (dec.has_value()) {
                                    s1.append(*dec);
                                    s1.push_back('%');
                                    i = pct_end;
                                    replaced = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (replaced) continue;
        }
        s1.push_back(text[i++]);
    }

    // 2) _INT_PERCENT_RE
    std::string s2;
    s2.reserve(s1.size());
    for (size_t i = 0; i < s1.size();) {
        if (at_word_start(s1, i)) {
            auto num_ends = match_num_phrase_ends_desc(s1, i);
            bool replaced = false;
            for (size_t ne : num_ends) {
                size_t sp = skip_spaces(s1, ne);
                std::string_view pct_w;
                size_t pct_end = (sp > ne) ? read_alpha_word(s1, sp, pct_w) : std::string_view::npos;
                if (pct_end != std::string_view::npos && iequals(pct_w, "percent")) {
                    if (auto val = parse_number_words(std::string_view(s1).substr(i, ne - i))) {
                        s2.append(std::to_string(*val));
                        s2.push_back('%');
                        i = pct_end;
                        replaced = true;
                        break;
                    }
                }
            }
            if (replaced) continue;
        }
        s2.push_back(s1[i++]);
    }
    return s2;
}

std::string replace_currency(const std::string& text) {
    // 1) _DOLLARS_CENTS_RE
    std::string s1;
    s1.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i)) {
            auto d_ends = match_num_phrase_ends_desc(text, i);
            bool replaced = false;
            for (size_t de : d_ends) {
                size_t sp1 = skip_spaces(text, de);
                std::string_view dw;
                size_t dw_end = (sp1 > de) ? read_alpha_word(text, sp1, dw) : std::string_view::npos;
                if (dw_end != std::string_view::npos && (iequals(dw, "dollar") || iequals(dw, "dollars"))) {
                    size_t p = skip_spaces(text, dw_end);
                    if (p > dw_end) {
                        std::string_view maybe_and;
                        size_t ae = read_alpha_word(text, p, maybe_and);
                        if (ae != std::string_view::npos && iequals(maybe_and, "and")) {
                            size_t p2 = skip_spaces(text, ae);
                            if (p2 > ae) p = p2;
                        }
                        auto c_ends = match_num_phrase_ends_desc(text, p);
                        for (size_t ce : c_ends) {
                            size_t sp2 = skip_spaces(text, ce);
                            std::string_view cw;
                            size_t cw_end = (sp2 > ce) ? read_alpha_word(text, sp2, cw) : std::string_view::npos;
                            if (cw_end != std::string_view::npos && (iequals(cw, "cent") || iequals(cw, "cents"))) {
                                auto d_val = parse_number_words(std::string_view(text).substr(i, de - i));
                                auto c_val = parse_number_words(std::string_view(text).substr(p, ce - p));
                                if (d_val.has_value() && c_val.has_value() && *c_val >= 0 && *c_val <= 99) {
                                    s1.append(format_currency_amount(*d_val, *c_val));
                                    i = cw_end;
                                    replaced = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (replaced) break;
            }
            if (replaced) continue;
        }
        s1.push_back(text[i++]);
    }

    // 2) _DECIMAL_SCALE_DOLLARS_RE
    std::string s2;
    s2.reserve(s1.size());
    for (size_t i = 0; i < s1.size();) {
        if (at_word_start(s1, i)) {
            auto num_ends = match_num_phrase_ends_desc(s1, i);
            bool replaced = false;
            for (size_t ne : num_ends) {
                size_t sp1 = skip_spaces(s1, ne);
                std::string_view pt_w;
                size_t pt_end = (sp1 > ne) ? read_alpha_word(s1, sp1, pt_w) : std::string_view::npos;
                if (pt_end != std::string_view::npos && iequals(pt_w, "point")) {
                    size_t fp = skip_spaces(s1, pt_end);
                    size_t fe = (fp > pt_end) ? match_space_digit_words(s1, fp) : std::string_view::npos;
                    if (fe != std::string_view::npos) {
                        size_t sp2 = skip_spaces(s1, fe);
                        std::string_view sc_w;
                        size_t sc_end = (sp2 > fe) ? read_alpha_word(s1, sp2, sc_w) : std::string_view::npos;
                        if (sc_end != std::string_view::npos &&
                            (iequals(sc_w, "thousand") || iequals(sc_w, "million") || iequals(sc_w, "billion"))) {
                            size_t sp3 = skip_spaces(s1, sc_end);
                            std::string_view dol_w;
                            size_t dol_end = (sp3 > sc_end) ? read_alpha_word(s1, sp3, dol_w) : std::string_view::npos;
                            if (dol_end != std::string_view::npos &&
                                (iequals(dol_w, "dollar") || iequals(dol_w, "dollars"))) {
                                auto dec = parse_decimal_phrase(
                                    std::string_view(s1).substr(i, ne - i),
                                    std::string_view(s1).substr(fp, fe - fp)
                                );
                                if (dec.has_value()) {
                                    s2.push_back('$');
                                    s2.append(*dec);
                                    s2.push_back(' ');
                                    s2.append(to_lower_str(sc_w));
                                    i = dol_end;
                                    replaced = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (replaced) continue;
        }
        s2.push_back(s1[i++]);
    }

    // 3) _DOLLARS_RE
    std::string s3;
    s3.reserve(s2.size());
    for (size_t i = 0; i < s2.size();) {
        if (at_word_start(s2, i)) {
            auto num_ends = match_num_phrase_ends_desc(s2, i);
            bool replaced = false;
            for (size_t ne : num_ends) {
                size_t sp = skip_spaces(s2, ne);
                std::string_view dw;
                size_t dw_end = (sp > ne) ? read_alpha_word(s2, sp, dw) : std::string_view::npos;
                if (dw_end != std::string_view::npos && (iequals(dw, "dollar") || iequals(dw, "dollars"))) {
                    if (auto d_val = parse_number_words(std::string_view(s2).substr(i, ne - i))) {
                        s3.append(format_currency_amount(*d_val));
                        i = dw_end;
                        replaced = true;
                        break;
                    }
                }
            }
            if (replaced) continue;
        }
        s3.push_back(s2[i++]);
    }
    return s3;
}

std::string replace_standalone_decimals(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i)) {
            auto num_ends = match_num_phrase_ends_desc(text, i);
            bool replaced = false;
            for (size_t ne : num_ends) {
                size_t sp = skip_spaces(text, ne);
                std::string_view pt_w;
                size_t pt_end = (sp > ne) ? read_alpha_word(text, sp, pt_w) : std::string_view::npos;
                if (pt_end != std::string_view::npos && iequals(pt_w, "point")) {
                    size_t fp = skip_spaces(text, pt_end);
                    size_t fe = (fp > pt_end) ? match_space_digit_words(text, fp) : std::string_view::npos;
                    if (fe != std::string_view::npos) {
                        auto dec = parse_decimal_phrase(
                            std::string_view(text).substr(i, ne - i),
                            std::string_view(text).substr(fp, fe - fp)
                        );
                        if (dec.has_value()) {
                            out.append(*dec);
                            i = fe;
                            replaced = true;
                            break;
                        }
                    }
                }
            }
            if (replaced) continue;
        }
        out.push_back(text[i++]);
    }
    return out;
}

std::optional<int> parse_minute_val(std::string_view raw) {
    auto toks = split_space_hyphen_lower(raw);
    if (toks.size() == 2 && toks[0] == "oh") {
        if (auto v = lookup_val_ci(toks[1], kUnits)) return static_cast<int>(*v);
        return std::nullopt;
    }
    if (auto v = parse_number_words(raw)) return static_cast<int>(*v);
    return std::nullopt;
}

std::string replace_times(const std::string& text) {
    // 1) _TIME_MIN_RE
    std::string s1;
    s1.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i)) {
            std::string_view hw;
            size_t he = read_alpha_word(text, i, hw);
            if (he != std::string_view::npos && is_hour_word(hw)) {
                size_t sp1 = skip_spaces(text, he);
                if (sp1 > he) {
                    size_t me = match_minute_word(text, sp1);
                    if (me != std::string_view::npos) {
                        size_t mp = skip_spaces(text, me);
                        size_t mer_end = 0;
                        std::string mer;
                        if (match_meridiem(text, mp, mer_end, mer)) {
                            auto hr = parse_number_words(hw);
                            auto mn = parse_minute_val(std::string_view(text).substr(sp1, me - sp1));
                            if (hr.has_value() && mn.has_value() &&
                                *hr >= 1 && *hr <= 12 && *mn >= 0 && *mn <= 59) {
                                char buf[32];
                                std::snprintf(buf, sizeof(buf), "%lld:%02d %s",
                                              static_cast<long long>(*hr), *mn, mer.c_str());
                                s1.append(buf);
                                i = mer_end;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        s1.push_back(text[i++]);
    }

    // 2) _TIME_HOUR_RE
    std::string s2;
    s2.reserve(s1.size());
    for (size_t i = 0; i < s1.size();) {
        if (at_word_start(s1, i)) {
            std::string_view hw;
            size_t he = read_alpha_word(s1, i, hw);
            if (he != std::string_view::npos && is_hour_word(hw)) {
                size_t sp = skip_spaces(s1, he);
                if (sp > he) {
                    size_t mer_end = 0;
                    std::string mer;
                    if (match_meridiem(s1, sp, mer_end, mer)) {
                        if (auto hr = parse_number_words(hw); hr.has_value() && *hr >= 1 && *hr <= 12) {
                            s2.append(std::to_string(*hr));
                            s2.push_back(' ');
                            s2.append(mer);
                            i = mer_end;
                            continue;
                        }
                    }
                }
            }
        }
        s2.push_back(s1[i++]);
    }

    // 3) _PREP_TIME_HM_RE
    std::string s3;
    s3.reserve(s2.size());
    for (size_t i = 0; i < s2.size();) {
        if (at_word_start(s2, i)) {
            std::string_view prep;
            size_t pe = read_alpha_word(s2, i, prep);
            if (pe != std::string_view::npos && in_list_ci(prep, kTimePreps)) {
                size_t sp1 = skip_spaces(s2, pe);
                std::string_view hw;
                size_t he = (sp1 > pe) ? read_alpha_word(s2, sp1, hw) : std::string_view::npos;
                if (he != std::string_view::npos && is_hour_word(hw)) {
                    size_t sp2 = skip_spaces(s2, he);
                    size_t me = (sp2 > he) ? match_minute_word(s2, sp2) : std::string_view::npos;
                    if (me != std::string_view::npos) {
                        std::string next_w = next_lower_alpha_word_after(s2, me);
                        if (!is_time_follow_blocked(next_w) && !starts_with_meridiem_after(s2, me)) {
                            auto hr = parse_number_words(hw);
                            auto mn = parse_minute_val(std::string_view(s2).substr(sp2, me - sp2));
                            if (hr.has_value() && mn.has_value() &&
                                *hr >= 1 && *hr <= 12 && *mn >= 0 && *mn <= 59) {
                                char buf[32];
                                std::snprintf(buf, sizeof(buf), " %lld:%02d",
                                              static_cast<long long>(*hr), *mn);
                                s3.append(prep);
                                s3.append(buf);
                                i = me;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        s3.push_back(s2[i++]);
    }

    // 4) _PREP_TIME_H_RE: `\b(at|around)\s+(one..twelve)(?=[.,?!]|$)`
    std::string s4;
    s4.reserve(s3.size());
    for (size_t i = 0; i < s3.size();) {
        if (at_word_start(s3, i)) {
            std::string_view prep;
            size_t pe = read_alpha_word(s3, i, prep);
            if (pe != std::string_view::npos && (iequals(prep, "at") || iequals(prep, "around"))) {
                size_t sp = skip_spaces(s3, pe);
                std::string_view hw;
                size_t he = (sp > pe) ? read_alpha_word(s3, sp, hw) : std::string_view::npos;
                if (he != std::string_view::npos && is_hour_word(hw)) {
                    bool ok_after = (he == s3.size()) ||
                                    s3[he] == '.' || s3[he] == ',' || s3[he] == '?' || s3[he] == '!';
                    if (ok_after) {
                        if (auto hr = parse_number_words(hw); hr.has_value() && *hr >= 1 && *hr <= 12) {
                            s4.append(prep);
                            s4.push_back(' ');
                            s4.append(std::to_string(*hr));
                            i = he;
                            continue;
                        }
                    }
                }
            }
        }
        s4.push_back(s3[i++]);
    }
    return s4;
}

std::string replace_street_addresses(const std::string& text) {
    auto read_cap_word = [&](size_t pos) -> size_t {
        if (pos >= text.size() || !is_ascii_upper(text[pos])) return std::string_view::npos;
        size_t e = pos + 1;
        while (e < text.size() && is_ascii_lower(text[e])) ++e;
        if (e == pos + 1 || (e < text.size() && is_word_char(text[e]))) return std::string_view::npos;
        return e;
    };

    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i)) {
            size_t num_end = match_digit_run_or_pair(text, i);
            if (num_end != std::string_view::npos) {
                size_t sp1 = skip_spaces(text, num_end);
                size_t w1_end = (sp1 > num_end) ? read_cap_word(sp1) : std::string_view::npos;
                if (w1_end != std::string_view::npos) {
                    size_t street_end = std::string_view::npos;
                    size_t sp2 = skip_spaces(text, w1_end);
                    if (sp2 > w1_end) {
                        // Try 2-word street name + suffix first
                        size_t w2_end = read_cap_word(sp2);
                        if (w2_end != std::string_view::npos) {
                            size_t sp3 = skip_spaces(text, w2_end);
                            std::string_view suf;
                            size_t suf_end = (sp3 > w2_end) ? read_alpha_word(text, sp3, suf) : std::string_view::npos;
                            if (suf_end != std::string_view::npos && in_list_cs(suf, kStreetSuffixes)) {
                                street_end = suf_end;
                            }
                        }
                        // Else 1-word street name + suffix
                        if (street_end == std::string_view::npos) {
                            std::string_view suf;
                            size_t suf_end = read_alpha_word(text, sp2, suf);
                            if (suf_end != std::string_view::npos && in_list_cs(suf, kStreetSuffixes)) {
                                street_end = suf_end;
                            }
                        }
                    }
                    if (street_end != std::string_view::npos) {
                        auto parsed = parse_digit_run_or_pair(std::string_view(text).substr(i, num_end - i));
                        if (parsed.has_value()) {
                            out.append(*parsed);
                            out.push_back(' ');
                            out.append(text, sp1, street_end - sp1);
                            i = street_end;
                            continue;
                        }
                    }
                }
            }
        }
        out.push_back(text[i++]);
    }
    return out;
}

std::string last_word_before(std::string_view s, size_t pos) {
    size_t p = pos;
    while (p > 0 && is_space(s[p - 1])) --p;
    size_t e = p;
    while (p > 0 && is_ascii_alpha(s[p - 1])) --p;
    if (p == e) return {};
    if (p > 0 && is_word_char(s[p - 1])) return {};
    return to_lower_str(s.substr(p, e - p));
}

std::string replace_digit_runs_and_codes(const std::string& text) {
    // 1) _DIGIT_RUN_3PLUS_RE
    std::string s1;
    s1.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i)) {
            std::string_view w0;
            size_t e0 = read_alpha_word(text, i, w0);
            if (e0 != std::string_view::npos && is_digit_word(w0)) {
                int cnt = 1;
                size_t cur = e0;
                while (cnt < 8) {
                    size_t sep = skip_space_or_hyphen(text, cur);
                    if (sep == cur) break;
                    std::string_view wn;
                    size_t en = read_alpha_word(text, sep, wn);
                    if (en == std::string_view::npos || !is_digit_word(wn)) break;
                    cur = en;
                    ++cnt;
                }
                if (cnt >= 3) {
                    std::string nw = next_lower_alpha_word_after(text, cur);
                    bool blocked = (nw == "hundred" || nw == "thousand" || nw == "million" ||
                                    nw == "billion" || nw == "percent" || nw == "dollars" || nw == "dollar");
                    if (!blocked) {
                        if (auto parsed = parse_digit_run_or_pair(std::string_view(text).substr(i, cur - i))) {
                            s1.append(*parsed);
                            i = cur;
                            continue;
                        }
                    }
                    // Copy raw matched span so inner sub-runs don't re-trigger
                    s1.append(text, i, cur - i);
                    i = cur;
                    continue;
                }
            }
        }
        s1.push_back(text[i++]);
    }

    // 2) _THREE_DIGIT_CODE_RE
    std::string s2;
    s2.reserve(s1.size());
    for (size_t i = 0; i < s1.size();) {
        if (at_word_start(s1, i)) {
            std::string_view w0;
            size_t e0 = read_alpha_word(s1, i, w0);
            if (e0 != std::string_view::npos && is_nonzero_digit_word(w0)) {
                size_t sp = skip_spaces(s1, e0);
                size_t e1 = (sp > e0) ? match_ten_to_99(s1, sp) : std::string_view::npos;
                if (e1 != std::string_view::npos) {
                    std::string prev_w = last_word_before(s1, i);
                    std::string next_w = next_lower_alpha_word_after(s1, e1);
                    bool blocked = in_list_ci(prev_w, kTimePreps) ||
                                   is_time_follow_blocked(next_w) ||
                                   starts_with_meridiem_after(s1, e1);
                    if (!blocked) {
                        if (auto parsed = parse_digit_run_or_pair(std::string_view(s1).substr(i, e1 - i))) {
                            s2.append(*parsed);
                            i = e1;
                            continue;
                        }
                    }
                }
            }
        }
        s2.push_back(s1[i++]);
    }
    return s2;
}

bool is_ordinal_unit_1_to_9(std::string_view w) noexcept {
    for (int k = 0; k < 9; ++k) {
        if (iequals(w, kOrdinalWords[k].word)) return true;
    }
    return false;
}

bool is_any_ordinal_word(std::string_view w) noexcept {
    for (const auto& e : kOrdinalWords) {
        if (iequals(w, e.word)) return true;
    }
    return false;
}

std::string replace_ordinals(const std::string& text) {
    // 1) _MONTH_ORDINAL_RE
    std::string s1;
    s1.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i)) {
            std::string_view month;
            size_t me = read_alpha_word(text, i, month);
            if (me != std::string_view::npos && in_list_ci(month, kMonths)) {
                size_t p = skip_spaces(text, me);
                if (p > me) {
                    std::string_view maybe_the;
                    size_t te = read_alpha_word(text, p, maybe_the);
                    if (te != std::string_view::npos && iequals(maybe_the, "the")) {
                        size_t p2 = skip_spaces(text, te);
                        if (p2 > te) p = p2;
                    }
                    std::string_view ow1;
                    size_t oe1 = read_alpha_word(text, p, ow1);
                    size_t ord_end = std::string_view::npos;
                    if (oe1 != std::string_view::npos) {
                        if (iequals(ow1, "twenty") || iequals(ow1, "thirty")) {
                            size_t sep = skip_space_or_hyphen(text, oe1);
                            std::string_view ow2;
                            size_t oe2 = (sep > oe1) ? read_alpha_word(text, sep, ow2) : std::string_view::npos;
                            if (oe2 != std::string_view::npos && is_ordinal_unit_1_to_9(ow2)) {
                                ord_end = oe2;
                            }
                        }
                        if (ord_end == std::string_view::npos && is_any_ordinal_word(ow1)) {
                            ord_end = oe1;
                        }
                    }
                    if (ord_end != std::string_view::npos) {
                        if (auto ord = parse_ordinal(std::string_view(text).substr(p, ord_end - p))) {
                            s1.append(month);
                            s1.push_back(' ');
                            s1.append(*ord);
                            i = ord_end;
                            continue;
                        }
                    }
                }
            }
        }
        s1.push_back(text[i++]);
    }

    // 2) _COMPOUND_ORDINAL_RE
    std::string s2;
    s2.reserve(s1.size());
    for (size_t i = 0; i < s1.size();) {
        if (at_word_start(s1, i)) {
            std::string_view tw;
            size_t te = read_alpha_word(s1, i, tw);
            if (te != std::string_view::npos && lookup_val_ci(tw, kTens).has_value()) {
                size_t sep = skip_space_or_hyphen(s1, te);
                std::string_view uw;
                size_t ue = (sep > te) ? read_alpha_word(s1, sep, uw) : std::string_view::npos;
                if (ue != std::string_view::npos && is_ordinal_unit_1_to_9(uw)) {
                    if (auto ord = parse_ordinal(std::string_view(s1).substr(i, ue - i))) {
                        s2.append(*ord);
                        i = ue;
                        continue;
                    }
                }
            }
        }
        s2.push_back(s1[i++]);
    }
    return s2;
}

bool match_after_or_to_1_to_10(std::string_view s, size_t pos) noexcept {
    size_t p = skip_spaces(s, pos);
    std::string_view w1;
    size_t e1 = read_alpha_word(s, p, w1);
    if (e1 == std::string_view::npos || (!iequals(w1, "or") && !iequals(w1, "to"))) return false;
    size_t p2 = skip_spaces(s, e1);
    if (p2 == e1) return false;
    std::string_view w2;
    size_t e2 = read_alpha_word(s, p2, w2);
    return e2 != std::string_view::npos && (is_nonzero_digit_word(w2) || iequals(w2, "ten"));
}

bool match_before_1_to_9_or_to(std::string_view s, size_t pos) noexcept {
    size_t end2 = pos;
    while (end2 > 0 && is_space(s[end2 - 1])) --end2;
    size_t st2 = end2;
    while (st2 > 0 && is_ascii_alpha(s[st2 - 1])) --st2;
    if (st2 == end2 || (st2 > 0 && is_word_char(s[st2 - 1]))) return false;
    std::string_view w2 = s.substr(st2, end2 - st2);
    if (!iequals(w2, "or") && !iequals(w2, "to")) return false;
    if (st2 == 0 || !is_space(s[st2 - 1])) return false;

    size_t end1 = st2;
    while (end1 > 0 && is_space(s[end1 - 1])) --end1;
    size_t st1 = end1;
    while (st1 > 0 && is_ascii_alpha(s[st1 - 1])) --st1;
    if (st1 == end1 || (st1 > 0 && is_word_char(s[st1 - 1]))) return false;
    std::string_view w1 = s.substr(st1, end1 - st1);
    return is_nonzero_digit_word(w1);
}

std::string replace_standalone_numbers(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        if (at_word_start(text, i)) {
            size_t end = match_num_phrase(text, i);
            if (end != std::string_view::npos) {
                std::string_view raw = std::string_view(text).substr(i, end - i);
                std::string lower = to_lower_str(raw);
                auto toks = split_space_hyphen_lower(lower);

                bool keep_raw = false;
                // Bare scale word or idiomatic "a hundred/thousand/million/billion"
                if (toks.size() == 1 && lookup_val_ci(toks[0], kScales).has_value()) {
                    keep_raw = true;
                } else if (toks.size() == 2 && toks[0] == "a" && lookup_val_ci(toks[1], kScales).has_value()) {
                    keep_raw = true;
                }

                // Protect idioms: "one or two", "two or three", "a hundred percent"
                if (!keep_raw && (match_after_or_to_1_to_10(text, end) || match_before_1_to_9_or_to(text, i))) {
                    keep_raw = true;
                }
                if (!keep_raw && (lower == "a hundred" || lower == "one hundred")) {
                    size_t ap = skip_spaces(text, end);
                    if (ap + 7 <= text.size() && iequals(std::string_view(text).substr(ap, 7), "percent")) {
                        keep_raw = true;
                    }
                }

                if (!keep_raw) {
                    auto val = parse_number_words(raw);
                    if (val.has_value()) {
                        if (*val >= 10) {
                            if (*val >= 1900 && *val <= 2099 && (toks.size() == 2 || toks.size() == 3)) {
                                out.append(std::to_string(*val));
                            } else {
                                out.append(format_int(*val));
                            }
                            i = end;
                            continue;
                        }
                        if (*val >= 2 && *val <= 9) {
                            std::string nw = next_lower_alpha_word_after(text, end);
                            if (in_list_ci(nw, kUnitNouns)) {
                                out.append(std::to_string(*val));
                                i = end;
                                continue;
                            }
                        }
                    }
                }

                out.append(raw);
                i = end;
                continue;
            }
        }
        out.push_back(text[i++]);
    }
    return out;
}

std::string replace_slash_paths(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    const size_t n = text.size();
    for (size_t i = 0; i < n;) {
        if (at_word_start(text, i) && is_ascii_alpha(text[i])) {
            size_t lhs_end = i + 1;
            while (lhs_end < n && (lhs_end - i) < 25 &&
                   (is_ascii_alnum(text[lhs_end]) || text[lhs_end] == '_' || text[lhs_end] == '-')) {
                ++lhs_end;
            }
            if ((lhs_end - i) >= 2) {
                size_t sp1 = skip_spaces(text, lhs_end);
                std::string_view sl;
                size_t sl_end = (sp1 > lhs_end) ? read_alpha_word(text, sp1, sl) : std::string_view::npos;
                if (sl_end != std::string_view::npos && iequals(sl, "slash")) {
                    size_t rhs_start = skip_spaces(text, sl_end);
                    if (rhs_start > sl_end && rhs_start < n) {
                        size_t rhs_end = rhs_start;
                        while (rhs_end < n && (rhs_end - rhs_start) < 24 &&
                               (is_ascii_alnum(text[rhs_end]) || text[rhs_end] == '_' || text[rhs_end] == '-')) {
                            ++rhs_end;
                        }
                        if ((rhs_end - rhs_start) >= 2 && at_word_end(text, rhs_end)) {
                            std::string_view lhs = std::string_view(text).substr(i, lhs_end - i);
                            std::string_view rhs = std::string_view(text).substr(rhs_start, rhs_end - rhs_start);
                            if (!in_list_ci(lhs, kSlashBlocklist) && !in_list_ci(rhs, kSlashBlocklist)) {
                                out.append(lhs);
                                out.push_back('/');
                                out.append(rhs);
                                i = rhs_end;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        out.push_back(text[i++]);
    }
    return out;
}

}  // namespace

/* ========================================================================== */
/* Public API                                                                 */
/* ========================================================================== */

std::optional<int64_t> parse_number_words(std::string_view phrase) {
    auto raw_tokens = split_space_hyphen_lower(phrase);
    std::vector<std::string> tokens;
    tokens.reserve(raw_tokens.size());
    for (auto& t : raw_tokens) {
        if (!t.empty() && t != "and") tokens.push_back(std::move(t));
    }
    if (tokens.empty()) return std::nullopt;

    if (tokens.size() == 2 && tokens[0] == "a") {
        if (tokens[1] == "hundred") return 100;
        if (tokens[1] == "thousand") return 1000;
        if (tokens[1] == "million") return 1000000;
        if (tokens[1] == "billion") return 1000000000;
    }
    if (tokens[0] == "a" && tokens.size() >= 2 && lookup_val_ci(tokens[1], kScales).has_value()) {
        tokens[0] = "one";
    }

    // Spoken year / pair pattern: "twenty twenty six" -> 2026, "nineteen ninety nine" -> 1999
    if ((tokens.size() == 2 || tokens.size() == 3) &&
        (tokens[0] == "nineteen" || tokens[0] == "twenty")) {
        auto hi = lookup_val_ci(tokens[0], kTeens);
        if (!hi.has_value()) hi = lookup_val_ci(tokens[0], kTens);
        if (hi.has_value()) {
            if (tokens.size() == 2) {
                if (auto t1 = lookup_val_ci(tokens[1], kTens)) return (*hi) * 100 + *t1;
                if (auto t1 = lookup_val_ci(tokens[1], kTeens)) return (*hi) * 100 + *t1;
            } else {
                if (tokens[1] == "oh") {
                    if (auto u2 = lookup_val_ci(tokens[2], kUnits)) return (*hi) * 100 + *u2;
                }
                if (auto t1 = lookup_val_ci(tokens[1], kTens)) {
                    if (auto u2 = lookup_val_ci(tokens[2], kUnits); u2.has_value() && tokens[2] != "oh") {
                        return (*hi) * 100 + *t1 + *u2;
                    }
                }
            }
        }
    }

    int64_t total = 0;
    int64_t current = 0;
    bool seen_any = false;
    for (const auto& tok : tokens) {
        if (tok == "oh") return std::nullopt;
        if (auto u = lookup_val_ci(tok, kUnits)) {
            if ((current % 10) != 0 && current < 100) return std::nullopt;
            current += *u;
            seen_any = true;
        } else if (auto tn = lookup_val_ci(tok, kTeens)) {
            if ((current % 100) != 0) return std::nullopt;
            current += *tn;
            seen_any = true;
        } else if (auto ts = lookup_val_ci(tok, kTens)) {
            if ((current % 100) != 0) return std::nullopt;
            current += *ts;
            seen_any = true;
        } else if (tok == "hundred") {
            if (current == 0) {
                current = 100;
            } else if (current < 100) {
                current *= 100;
            } else {
                return std::nullopt;
            }
            seen_any = true;
        } else if (auto sc = lookup_val_ci(tok, kScales)) {
            if (current == 0) current = 1;
            total += current * (*sc);
            current = 0;
            seen_any = true;
        } else {
            return std::nullopt;
        }
    }
    return seen_any ? std::optional<int64_t>(total + current) : std::nullopt;
}

std::string format_offline_itn(std::string_view text) {
    bool all_ws = true;
    for (char c : text) {
        if (!is_space(c)) {
            all_ws = false;
            break;
        }
    }
    if (all_ws) return std::string(text);

    std::string out(text);
    // 1. Emails, standalone domains/filenames, and titles
    out = replace_emails(out);
    out = replace_domains_and_files(out);
    out = replace_doctor_title(out);

    // 1b. Spoken phone numbers
    out = replace_phone_numbers(out);

    // 1c. Spoken #, invoice/ticket/order IDs, quarters, labeled small integers
    out = replace_identifiers(out);

    // 2. Version strings
    out = replace_versions(out);

    // 3. Percentages
    out = replace_percentages(out);

    // 4. Currency
    out = replace_currency(out);

    // 5. Standalone decimals
    out = replace_standalone_decimals(out);

    // 6. Times
    out = replace_times(out);

    // 6b. Street addresses & digit runs / 3-digit codes
    out = replace_street_addresses(out);
    out = replace_digit_runs_and_codes(out);

    // 7. Month + ordinal & compound ordinals
    out = replace_ordinals(out);

    // 8. Standalone numbers >= 10, years, and 2..9 before explicit units
    out = replace_standalone_numbers(out);

    // 9. Spoken slash paths
    out = replace_slash_paths(out);

    return out;
}

}  // namespace kirinki
