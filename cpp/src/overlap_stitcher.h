/*
 * overlap_stitcher.h — Script-aware overlap stitching & built-in Core12 fallback LID
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_OVERLAP_STITCHER_H
#define KIRINKI_OVERLAP_STITCHER_H

#include <cstdint>
#include <string>
#include <string_view>

#include "kirinki.h"

namespace kirinki {

/**
 * 1:1 C++ port of `OverlapStitcher.swift` / `global_coreml.py` plus a zero-dependency
 * built-in `core12` Chunk-1 script/diacritic/trigram fallback language identifier
 * (used when `language == KIRINKI_LANG_AUTO` on multi-chunk audio and no host
 * `kirinki_lid_fn` callback is supplied).
 */
class OverlapStitcher {
public:
    static bool is_cjk_scalar(uint32_t cp) noexcept;

    static bool is_cjk_text(
        std::string_view text,
        kirinki_language_t language_hint = KIRINKI_LANG_AUTO
    ) noexcept;

    /** Character-level fuzzy overlap merge for CJK scripts (`zh`, `ja`). */
    static std::string merge_cjk(std::string_view accumulated, std::string_view next_text);

    /** Word-level anchor merge with Romance elision normalization (`d'`, `l'`, `qu'`). */
    static std::string merge_words(std::string_view accumulated, std::string_view next_text);

    /** Script-aware merge dispatching CJK vs. word-level stitching. */
    static std::string merge(
        std::string_view accumulated,
        std::string_view next_text,
        kirinki_language_t language_hint = KIRINKI_LANG_AUTO
    );

    /**
     * Built-in zero-dependency Core12 Chunk-1 fallback language identifier.
     * Detects `zh`, `ja`, `ko`, `ar`, `vi` via Unicode script/diacritic ranges and
     * distinguishes `en`, `es`, `fr`, `de`, `it`, `pt`, `pl` via diacritic cues,
     * function-word hits, and compact character trigram profiles.
     * Returns `KIRINKI_LANG_AUTO` when text is too short or ambiguous.
     */
    static kirinki_language_t detect_core12_language(std::string_view text) noexcept;
};

}  // namespace kirinki

#endif  // KIRINKI_OVERLAP_STITCHER_H
