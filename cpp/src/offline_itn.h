/*
 * offline_itn.h — Deterministic English Offline Inverse Text Normalization (ITN v2)
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_OFFLINE_ITN_H
#define KIRINKI_OFFLINE_ITN_H

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace kirinki {

/**
 * Parse an English number word phrase into an integer, or `std::nullopt` if invalid/ambiguous.
 * Exact 1:1 port of `offline_itn.parse_number_words`.
 */
std::optional<int64_t> parse_number_words(std::string_view phrase);

/**
 * Apply deterministic English Inverse Text Normalization v2 (emails, domains/files,
 * titles, phone numbers, IDs/quarters, versions, percentages, currencies, decimals,
 * times, street addresses, digit runs/codes, month-ordinals, standalone numbers,
 * and slash paths).
 * Exact 1:1 port of `offline_itn.format_offline_itn`.
 */
std::string format_offline_itn(std::string_view text);

}  // namespace kirinki

#endif  // KIRINKI_OFFLINE_ITN_H
