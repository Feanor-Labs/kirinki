package ai.feanorlabs.kirinki

import java.util.Locale
import kotlin.math.abs

/**
 * Deterministic, general-purpose offline Inverse Text Normalization (ITN v2) for English ASR.
 *
 * 1:1 port of `public_repo/python/kirinki/itn.py` (`offline_itn.py`).
 * Converts spoken numbers, decimals, percentages, currency, times, month-ordinals, version strings,
 * phone numbers, street addresses, IDs/codes, slash paths, and unambiguous spoken emails/domains
 * into standard written form without an LLM or hardcoded dataset-specific phrases.
 */
object OfflineItnFormatter {
    private val UNITS: Map<String, Long> = mapOf(
        "zero" to 0L,
        "oh" to 0L,
        "one" to 1L,
        "two" to 2L,
        "three" to 3L,
        "four" to 4L,
        "five" to 5L,
        "six" to 6L,
        "seven" to 7L,
        "eight" to 8L,
        "nine" to 9L,
    )

    private val TEENS: Map<String, Long> = mapOf(
        "ten" to 10L,
        "eleven" to 11L,
        "twelve" to 12L,
        "thirteen" to 13L,
        "fourteen" to 14L,
        "fifteen" to 15L,
        "sixteen" to 16L,
        "seventeen" to 17L,
        "eighteen" to 18L,
        "nineteen" to 19L,
    )

    private val TENS: Map<String, Long> = mapOf(
        "twenty" to 20L,
        "thirty" to 30L,
        "forty" to 40L,
        "fifty" to 50L,
        "sixty" to 60L,
        "seventy" to 70L,
        "eighty" to 80L,
        "ninety" to 90L,
    )

    private val SCALES: Map<String, Long> = mapOf(
        "hundred" to 100L,
        "thousand" to 1_000L,
        "million" to 1_000_000L,
        "billion" to 1_000_000_000L,
    )

    private val ORDINAL_WORDS: Map<String, Pair<Int, String>> = mapOf(
        "first" to (1 to "1st"),
        "second" to (2 to "2nd"),
        "third" to (3 to "3rd"),
        "fourth" to (4 to "4th"),
        "fifth" to (5 to "5th"),
        "sixth" to (6 to "6th"),
        "seventh" to (7 to "7th"),
        "eighth" to (8 to "8th"),
        "ninth" to (9 to "9th"),
        "tenth" to (10 to "10th"),
        "eleventh" to (11 to "11th"),
        "twelfth" to (12 to "12th"),
        "thirteenth" to (13 to "13th"),
        "fourteenth" to (14 to "14th"),
        "fifteenth" to (15 to "15th"),
        "sixteenth" to (16 to "16th"),
        "seventeenth" to (17 to "17th"),
        "eighteenth" to (18 to "18th"),
        "nineteenth" to (19 to "19th"),
        "twentieth" to (20 to "20th"),
        "thirtieth" to (30 to "30th"),
    )

    private val MONTHS = listOf(
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    )

    private val UNIT_NOUNS: Set<String> = setOf(
        "seconds", "second", "minutes", "minute", "hours", "hour",
        "miles", "mile", "feet", "foot", "inches", "inch",
        "pounds", "grams", "kilograms", "meters", "kilometers",
        "gb", "mb", "kb", "tb", "ms", "hz", "khz", "px",
    )

    private val EMAIL_BLOCKLIST: Set<String> = setOf(
        "a", "an", "the", "is", "are", "was", "were", "be", "been",
        "to", "of", "in", "on", "for", "with", "by", "from", "or", "and",
        "but", "if", "it", "we", "he", "she", "they", "you", "i",
        "this", "that", "look", "looking", "meet", "meeting", "back",
        "live", "work", "working", "stay", "staying", "start", "starting",
        "end", "ending", "arrived", "arrive",
    )

    private val SLASH_BLOCKLIST: Set<String> = setOf(
        "and", "or", "yes", "no", "true", "false", "he", "she", "they", "him", "her", "his",
        "it", "a", "an", "the", "to", "in", "on", "at", "for", "with", "by", "of", "is", "are",
        "was", "were", "be", "if", "so", "not", "this", "that", "either", "neither", "both",
    )

    private val TIME_FOLLOW_BLOCKLIST: Set<String> = UNIT_NOUNS + setOf(
        "hundred", "thousand", "million", "billion", "percent", "dollars", "dollar",
        "cents", "cent", "days", "day", "weeks", "week", "months", "month", "years", "year",
        "requests", "commits", "people", "items", "times", "blocks", "floors", "rooms",
        "street", "st", "avenue", "ave", "road", "rd", "lane", "ln", "court", "ct",
        "drive", "dr", "boulevard", "blvd", "way", "place", "pl",
    )

    private val DIGIT_RUN_AFTER_BLOCKLIST: Set<String> = setOf(
        "hundred", "thousand", "million", "billion", "percent", "dollars", "dollar",
    )

    private const val DIGIT_WORD_PART = "(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
    private const val NONZERO_DIGIT_PART = "(?:one|two|three|four|five|six|seven|eight|nine)"
    private const val TEN_TO_99_PART =
        "(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|" +
            "(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)" +
            "(?:[\\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?)"
    private const val MINUTE_WORD_PART =
        "(?:oh\\s+(?:one|two|three|four|five|six|seven|eight|nine)|" +
            "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|" +
            "(?:twenty|thirty|forty|fifty)(?:[\\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?)"
    private const val HOUR_WORD_PART =
        "(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    private const val STREET_SUFFIX_PART =
        "(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Court|Ct|Drive|Dr|Boulevard|Blvd|Way|Place|Pl|Parkway|Pkwy|Circle|Cir|Trail|Trl)"

    private const val NUM_PHRASE_PATTERN =
        "(?:(?:a\\s+)?(?:hundred|thousand|million|billion)|" +
            "zero|one|two|three|four|five|six|seven|eight|nine|" +
            "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|" +
            "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)" +
            "(?:[\\s-]+(?:and[\\s-]+)?(?:" +
            "zero|one|two|three|four|five|six|seven|eight|nine|" +
            "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|" +
            "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|" +
            "hundred|thousand|million|billion))*"

    private const val DIGIT_RUN_OR_PAIR_PART =
        "(?:$DIGIT_WORD_PART(?:[\\s,-]+$DIGIT_WORD_PART){2,7}|" +
            "$TEN_TO_99_PART[\\s-]+(?:oh\\s+$NONZERO_DIGIT_PART|$TEN_TO_99_PART)|" +
            "$NONZERO_DIGIT_PART[\\s-]+(?:oh\\s+$NONZERO_DIGIT_PART|$TEN_TO_99_PART))"

    private val SPACE_HYPHEN_RE = Regex("[\\s-]+")
    private val SPACE_COMMA_HYPHEN_RE = Regex("[\\s,-]+")
    private val LEADING_WORD_RE = Regex("^([a-z]+)\\b")
    private val MERIDIEM_START_RE = Regex("^a\\.?m\\.?\\b|^p\\.?m\\.?\\b")
    private val TIME_PREP_END_RE = Regex("\\b(?:at|around|by|until|till|before|after)$")
    private val BARE_A_SCALE_RE = Regex("a\\s+(?:hundred|thousand|million|billion)")
    private val OR_TO_AFTER_RE = Regex("^(?:or|to)\\s+(?:one|two|three|four|five|six|seven|eight|nine|ten)\\b")
    private val OR_TO_BEFORE_RE = Regex("\\b(?:one|two|three|four|five|six|seven|eight|nine)\\s+(?:or|to)$")

    private val EMAIL_RE = Regex(
        "\\b([A-Za-z][A-Za-z0-9._-]{1,30})\\s+at\\s+([A-Za-z][A-Za-z0-9-]{1,30})\\s+dot\\s+" +
            "(com|org|net|io|ai|dev|app|edu|gov|co)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val DOMAIN_OR_FILE_RE = Regex(
        "(?<!@)\\b([A-Za-z][A-Za-z0-9_-]{1,30})(?:\\s+dot\\s+([A-Za-z][A-Za-z0-9_-]{1,30}))?\\s+dot\\s+" +
            "(com|org|net|io|ai|co|dev|app|edu|gov|ts|tsx|js|jsx|py|swift|rs|go|json|yaml|yml|toml|md|sql|sh|html|css)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val SLASH_PATH_RE = Regex(
        "\\b([A-Za-z][A-Za-z0-9_-]{1,24})\\s+slash\\s+(\\d{2,4}|[A-Za-z0-9_-]{2,24})\\b",
        RegexOption.IGNORE_CASE,
    )

    private val DOCTOR_TITLE_RE = Regex("\\bDoctor\\s+([A-Z][A-Za-z'-]{1,30})\\b")

    private val PHONE_10_CAPTURE_RE = Regex(
        "\\b" + List(10) { "($DIGIT_WORD_PART)" }.joinToString("(?:[\\s,-]+)") + "\\b",
        RegexOption.IGNORE_CASE,
    )

    private val PHONE_7_CTX_RE = Regex(
        "\\b(number(?:\\s+is)?|phone(?:\\s+is)?|fax(?:\\s+is)?|call|text|dial)\\s+" +
            List(7) { "($DIGIT_WORD_PART)" }.joinToString("(?:[\\s,-]+)") + "\\b",
        RegexOption.IGNORE_CASE,
    )

    private val HASH_ID_RE = Regex(
        "\\b(?:hash|pound)\\s+($DIGIT_RUN_OR_PAIR_PART|$NUM_PHRASE_PATTERN)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val LABELED_ID_RE = Regex(
        "\\b(invoice|order|ticket|issue|case|confirmation|ext|extension|pin|port|code)\\s+" +
            "(?:(number|hash|pound)\\s+)?($DIGIT_RUN_OR_PAIR_PART)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val QUARTER_RE = Regex("\\b(Q)\\s+(one|two|three|four)\\b")

    private val LABELED_SMALL_INT_RE = Regex(
        "\\b(version|build|terminal|gate|tier|phase|step|part|chapter|room|floor)\\s+" +
            "(one|two|three|four|five|six|seven|eight|nine)(?!\\s+point\\b)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val STREET_ADDR_RE = Regex(
        "\\b($DIGIT_RUN_OR_PAIR_PART)\\s+([A-Z][a-z]+(?:\\s+[A-Z][a-z]+)?\\s+$STREET_SUFFIX_PART)\\b",
    )

    private val PREP_TIME_HM_RE = Regex(
        "\\b(at|around|by|until|till|before|after)\\s+($HOUR_WORD_PART)\\s+($MINUTE_WORD_PART)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val PREP_TIME_H_RE = Regex(
        "\\b(at|around)\\s+($HOUR_WORD_PART)(?=[.,?!]|$)",
        RegexOption.IGNORE_CASE,
    )

    private val DIGIT_RUN_3PLUS_RE = Regex(
        "\\b($DIGIT_WORD_PART(?:[\\s-]+$DIGIT_WORD_PART){2,7})\\b",
        RegexOption.IGNORE_CASE,
    )

    private val THREE_DIGIT_CODE_RE = Regex(
        "\\b($NONZERO_DIGIT_PART)\\s+($TEN_TO_99_PART)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val VERSION_DECIMAL_RE = Regex(
        "\\b(v)\\s+($NUM_PHRASE_PATTERN)\\s+point\\s+" +
            "((?:zero|oh|one|two|three|four|five|six|seven|eight|nine|$NUM_PHRASE_PATTERN)" +
            "(?:\\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))*)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val VERSION_INT_RE = Regex(
        "\\b(v)\\s+(one|two|three|four|five|six|seven|eight|nine|ten)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val DECIMAL_PERCENT_RE = Regex(
        "\\b($NUM_PHRASE_PATTERN)\\s+point\\s+" +
            "((?:zero|oh|one|two|three|four|five|six|seven|eight|nine)" +
            "(?:\\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))*|$NUM_PHRASE_PATTERN)\\s+percent\\b",
        RegexOption.IGNORE_CASE,
    )

    private val INT_PERCENT_RE = Regex(
        "\\b($NUM_PHRASE_PATTERN)\\s+percent\\b",
        RegexOption.IGNORE_CASE,
    )

    private val DOLLARS_CENTS_RE = Regex(
        "\\b($NUM_PHRASE_PATTERN)\\s+dollars?(?:\\s+and)?\\s+($NUM_PHRASE_PATTERN)\\s+cents?\\b",
        RegexOption.IGNORE_CASE,
    )

    private val DECIMAL_SCALE_DOLLARS_RE = Regex(
        "\\b($NUM_PHRASE_PATTERN)\\s+point\\s+" +
            "((?:zero|oh|one|two|three|four|five|six|seven|eight|nine)+" +
            "(?:\\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))*)\\s+" +
            "(thousand|million|billion)\\s+dollars?\\b",
        RegexOption.IGNORE_CASE,
    )

    private val DOLLARS_RE = Regex(
        "\\b($NUM_PHRASE_PATTERN)\\s+dollars?\\b",
        RegexOption.IGNORE_CASE,
    )

    private val DECIMAL_RE = Regex(
        "\\b($NUM_PHRASE_PATTERN)\\s+point\\s+" +
            "((?:zero|oh|one|two|three|four|five|six|seven|eight|nine)" +
            "(?:\\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))*)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val TIME_MIN_RE = Regex(
        "\\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\\s+" +
            "(oh\\s+(?:one|two|three|four|five|six|seven|eight|nine)|" +
            "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|" +
            "(?:twenty|thirty|forty|fifty)(?:[\\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?)\\s*" +
            "(a\\.?m\\.?|p\\.?m\\.?)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val TIME_HOUR_RE = Regex(
        "\\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\\s+(a\\.?m\\.?|p\\.?m\\.?)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val MONTH_ORDINAL_RE = Regex(
        "\\b(" + MONTHS.joinToString("|") + ")\\s+(?:the\\s+)?" +
            "((?:twenty|thirty)[\\s-]+(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)|" +
            ORDINAL_WORDS.keys.joinToString("|") + ")\\b",
        RegexOption.IGNORE_CASE,
    )

    private val COMPOUND_ORDINAL_RE = Regex(
        "\\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\\s-]+" +
            "(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val STANDALONE_NUM_RE = Regex(
        "\\b($NUM_PHRASE_PATTERN)\\b",
        RegexOption.IGNORE_CASE,
    )

    private fun ordinalSuffix(n: Int): String {
        if (n % 100 in 11..13) return "${n}th"
        val suf = when (n % 10) {
            1 -> "st"
            2 -> "nd"
            3 -> "rd"
            else -> "th"
        }
        return "$n$suf"
    }

    /**
     * Parses an English number phrase into a [Long], or returns `null` if ambiguous/invalid.
     */
    @JvmStatic
    fun parseNumberWords(phrase: String): Long? {
        val tokens = SPACE_HYPHEN_RE
            .split(phrase.trim().lowercase(Locale.ROOT))
            .filter { it.isNotEmpty() && it != "and" }
            .toMutableList()
        if (tokens.isEmpty()) return null
        if (tokens == listOf("a", "hundred")) return 100L
        if (tokens == listOf("a", "thousand")) return 1_000L
        if (tokens == listOf("a", "million")) return 1_000_000L
        if (tokens == listOf("a", "billion")) return 1_000_000_000L
        if (tokens[0] == "a" && tokens.size >= 2 && tokens[1] in SCALES) {
            tokens[0] = "one"
        }

        // Spoken year / pair pattern: "twenty twenty six" (2026), "nineteen ninety nine" (1999)
        if (tokens.size in 2..3 && (tokens[0] == "nineteen" || tokens[0] == "twenty")) {
            val hi = TEENS[tokens[0]] ?: TENS[tokens[0]]
            if (hi != null) {
                if (tokens.size == 2 && tokens[1] in TENS) {
                    return hi * 100L + TENS.getValue(tokens[1])
                }
                if (tokens.size == 2 && tokens[1] in TEENS) {
                    return hi * 100L + TEENS.getValue(tokens[1])
                }
                if (tokens.size == 3 && tokens[1] == "oh" && tokens[2] in UNITS) {
                    return hi * 100L + UNITS.getValue(tokens[2])
                }
                if (tokens.size == 3 && tokens[1] in TENS && tokens[2] in UNITS && tokens[2] != "oh") {
                    return hi * 100L + TENS.getValue(tokens[1]) + UNITS.getValue(tokens[2])
                }
            }
        }

        var total = 0L
        var current = 0L
        var seenAny = false
        for (tok in tokens) {
            if (tok == "oh") return null
            when {
                tok in UNITS -> {
                    if (current % 10L != 0L && current < 100L) return null
                    current += UNITS.getValue(tok)
                    seenAny = true
                }
                tok in TEENS -> {
                    if (current % 100L != 0L) return null
                    current += TEENS.getValue(tok)
                    seenAny = true
                }
                tok in TENS -> {
                    if (current % 100L != 0L) return null
                    current += TENS.getValue(tok)
                    seenAny = true
                }
                tok == "hundred" -> {
                    current = when {
                        current == 0L -> 100L
                        current < 100L -> current * 100L
                        else -> return null
                    }
                    seenAny = true
                }
                tok == "thousand" || tok == "million" || tok == "billion" -> {
                    val scale = SCALES.getValue(tok)
                    if (current == 0L) current = 1L
                    total += current * scale
                    current = 0L
                    seenAny = true
                }
                else -> return null
            }
        }
        return if (seenAny) total + current else null
    }

    private fun parseDecimalPhrase(intPart: String, fracPart: String): String? {
        val intVal = parseNumberWords(intPart) ?: return null
        val fracTokens = SPACE_HYPHEN_RE
            .split(fracPart.trim().lowercase(Locale.ROOT))
            .filter { it.isNotEmpty() }
        if (fracTokens.isEmpty()) return null
        if (fracTokens.all { it in UNITS }) {
            val digits = fracTokens.joinToString("") { UNITS.getValue(it).toString() }
            return "$intVal.$digits"
        }
        val fracVal = parseNumberWords(fracPart)
        if (fracVal != null && fracVal in 0L..999L) {
            return "$intVal.$fracVal"
        }
        return null
    }

    private fun formatInt(n: Long): String {
        return if (abs(n) >= 10_000L) {
            String.format(Locale.US, "%,d", n)
        } else {
            n.toString()
        }
    }

    private fun formatCurrencyAmount(n: Long, cents: Long? = null): String {
        if (cents != null) {
            return if (n >= 10_000L) {
                String.format(Locale.US, "$%,d.%02d", n, cents)
            } else {
                String.format(Locale.US, "$%d.%02d", n, cents)
            }
        }
        if (n >= 1_000_000_000L && n % 1_000_000_000L == 0L) {
            return "$${n / 1_000_000_000L} billion"
        }
        if (n >= 1_000_000L && n % 1_000_000L == 0L) {
            return "$${n / 1_000_000L} million"
        }
        return if (n >= 1_000L) {
            String.format(Locale.US, "$%,d", n)
        } else {
            "$$n"
        }
    }

    private fun parseOrdinal(text: String): String? {
        val clean = SPACE_HYPHEN_RE.replace(text.trim().lowercase(Locale.ROOT), " ")
        ORDINAL_WORDS[clean]?.let { return it.second }
        val parts = clean.split(' ')
        if (parts.size == 2 && parts[0] in TENS && parts[1] in ORDINAL_WORDS) {
            val n = TENS.getValue(parts[0]).toInt() + ORDINAL_WORDS.getValue(parts[1]).first
            return ordinalSuffix(n)
        }
        return null
    }

    private fun parseDigitRunOrPair(phrase: String): String? {
        val tokens = SPACE_COMMA_HYPHEN_RE
            .split(phrase.trim().lowercase(Locale.ROOT))
            .filter { it.isNotEmpty() }
        if (tokens.isEmpty()) return null
        if (tokens.size >= 3 && tokens.all { it in UNITS }) {
            return tokens.joinToString("") { UNITS.getValue(it).toString() }
        }

        fun parse10To99(toks: List<String>): Long? {
            if (toks.size == 1 && toks[0] in TEENS) return TEENS.getValue(toks[0])
            if (toks.size == 1 && toks[0] in TENS) return TENS.getValue(toks[0])
            if (toks.size == 2 && toks[0] in TENS && toks[1] in UNITS && toks[1] != "oh") {
                return TENS.getValue(toks[0]) + UNITS.getValue(toks[1])
            }
            return null
        }

        fun parseSecondPair(toks: List<String>): String? {
            if (toks.size == 2 && toks[0] == "oh" && toks[1] in UNITS && toks[1] != "oh") {
                return "0${UNITS.getValue(toks[1])}"
            }
            val value = parse10To99(toks)
            if (value != null) {
                return String.format(Locale.US, "%02d", value)
            }
            return null
        }

        // 3-digit: [1..9] + second_pair
        if (tokens[0] in UNITS && tokens[0] != "oh") {
            val sec = parseSecondPair(tokens.subList(1, tokens.size))
            if (sec != null) return "${UNITS.getValue(tokens[0])}$sec"
        }

        // 4-digit: first_pair(10..99) + second_pair(01..99)
        for (splitI in 1..2) {
            if (splitI < tokens.size) {
                val first = parse10To99(tokens.subList(0, splitI))
                val sec = parseSecondPair(tokens.subList(splitI, tokens.size))
                if (first != null && sec != null) return "$first$sec"
            }
        }

        val value = parseNumberWords(phrase)
        return value?.toString()
    }

    private fun replaceEmails(text: String): String {
        return EMAIL_RE.replace(text) { m ->
            val user = m.groupValues[1]
            val domain = m.groupValues[2]
            val tld = m.groupValues[3]
            if (user.lowercase(Locale.ROOT) in EMAIL_BLOCKLIST || domain.lowercase(Locale.ROOT) in EMAIL_BLOCKLIST) {
                m.value
            } else {
                "${user.lowercase(Locale.ROOT)}@${domain.lowercase(Locale.ROOT)}.${tld.lowercase(Locale.ROOT)}"
            }
        }
    }

    private fun replaceDomainsAndFiles(text: String): String {
        return DOMAIN_OR_FILE_RE.replace(text) { m ->
            val p1 = m.groupValues[1]
            val p2 = m.groups[2]?.value
            val ext = m.groupValues[3]
            if (p1.lowercase(Locale.ROOT) in EMAIL_BLOCKLIST) {
                m.value
            } else if (p2 != null && p2.lowercase(Locale.ROOT) in EMAIL_BLOCKLIST) {
                m.value
            } else {
                val parts = buildList {
                    add(p1.lowercase(Locale.ROOT))
                    if (p2 != null) add(p2.lowercase(Locale.ROOT))
                    add(ext.lowercase(Locale.ROOT))
                }
                parts.joinToString(".")
            }
        }
    }

    private fun replaceSlashPaths(text: String): String {
        return SLASH_PATH_RE.replace(text) { m ->
            val lhs = m.groupValues[1]
            val rhs = m.groupValues[2]
            if (lhs.lowercase(Locale.ROOT) in SLASH_BLOCKLIST || rhs.lowercase(Locale.ROOT) in SLASH_BLOCKLIST) {
                m.value
            } else {
                "$lhs/$rhs"
            }
        }
    }

    private fun replacePhoneNumbers(text: String): String {
        var out = PHONE_10_CAPTURE_RE.replace(text) { m ->
            val digits = buildString(10) {
                for (i in 1..10) {
                    append(UNITS.getValue(m.groupValues[i].lowercase(Locale.ROOT)))
                }
            }
            "(${digits.substring(0, 3)}) ${digits.substring(3, 6)}-${digits.substring(6)}"
        }
        out = PHONE_7_CTX_RE.replace(out) { m ->
            val prefix = m.groupValues[1]
            val digits = buildString(7) {
                for (i in 2..8) {
                    append(UNITS.getValue(m.groupValues[i].lowercase(Locale.ROOT)))
                }
            }
            "$prefix ${digits.substring(0, 3)}-${digits.substring(3)}"
        }
        return out
    }

    private fun replaceIdentifiers(text: String): String {
        var out = HASH_ID_RE.replace(text) { m ->
            val parsed = parseDigitRunOrPair(m.groupValues[1])
            if (parsed != null) "#$parsed" else m.value
        }
        out = LABELED_ID_RE.replace(out) { m ->
            val label = m.groupValues[1]
            val sepKw = m.groups[2]?.value
            val numRaw = m.groupValues[3]
            val parsed = parseDigitRunOrPair(numRaw)
            if (parsed == null) {
                m.value
            } else if (sepKw != null && (sepKw.equals("hash", ignoreCase = true) || sepKw.equals("pound", ignoreCase = true))) {
                "$label #$parsed"
            } else {
                "$label $parsed"
            }
        }
        out = QUARTER_RE.replace(out) { m ->
            "${m.groupValues[1]}${UNITS.getValue(m.groupValues[2].lowercase(Locale.ROOT))}"
        }
        out = LABELED_SMALL_INT_RE.replace(out) { m ->
            "${m.groupValues[1]} ${UNITS.getValue(m.groupValues[2].lowercase(Locale.ROOT))}"
        }
        return out
    }

    private fun replaceStreetAddresses(text: String): String {
        return STREET_ADDR_RE.replace(text) { m ->
            val parsed = parseDigitRunOrPair(m.groupValues[1])
            if (parsed == null) m.value else "$parsed ${m.groupValues[2]}"
        }
    }

    private fun replaceDigitRunsAndCodes(text: String): String {
        var out = DIGIT_RUN_3PLUS_RE.replace(text) { m ->
            val end = m.range.last + 1
            val after = text.substring(end).trimStart().lowercase(Locale.ROOT)
            val nextW = LEADING_WORD_RE.find(after)?.groupValues?.get(1)
            if (nextW != null && nextW in DIGIT_RUN_AFTER_BLOCKLIST) {
                m.value
            } else {
                parseDigitRunOrPair(m.groupValues[1]) ?: m.value
            }
        }
        val snapshot = out
        out = THREE_DIGIT_CODE_RE.replace(snapshot) { m ->
            val start = m.range.first
            val end = m.range.last + 1
            val before = snapshot.substring(0, start).trimEnd().lowercase(Locale.ROOT)
            val after = snapshot.substring(end).trimStart().lowercase(Locale.ROOT)
            if (TIME_PREP_END_RE.containsMatchIn(before)) {
                m.value
            } else {
                val nextW = LEADING_WORD_RE.find(after)?.groupValues?.get(1)
                if ((nextW != null && nextW in TIME_FOLLOW_BLOCKLIST) || MERIDIEM_START_RE.containsMatchIn(after)) {
                    m.value
                } else {
                    parseDigitRunOrPair(m.value) ?: m.value
                }
            }
        }
        return out
    }

    private fun replaceTimes(text: String): String {
        var out = TIME_MIN_RE.replace(text) { m ->
            val hr = parseNumberWords(m.groupValues[1])
            val minRaw = m.groupValues[2].trim().lowercase(Locale.ROOT)
            val mins = if (minRaw.startsWith("oh ")) {
                UNITS[minRaw.split(Regex("\\s+"))[1]]
            } else {
                parseNumberWords(minRaw)
            }
            if (hr == null || mins == null || hr !in 1L..12L || mins !in 0L..59L) {
                m.value
            } else {
                val meridiem = m.groupValues[3].replace(".", "").uppercase(Locale.ROOT)
                String.format(Locale.US, "%d:%02d %s", hr, mins, meridiem)
            }
        }
        out = TIME_HOUR_RE.replace(out) { m ->
            val hr = parseNumberWords(m.groupValues[1])
            if (hr == null || hr !in 1L..12L) {
                m.value
            } else {
                val meridiem = m.groupValues[2].replace(".", "").uppercase(Locale.ROOT)
                "$hr $meridiem"
            }
        }
        val snapHm = out
        out = PREP_TIME_HM_RE.replace(snapHm) { m ->
            val end = m.range.last + 1
            val after = snapHm.substring(end).trimStart().lowercase(Locale.ROOT)
            val nextW = LEADING_WORD_RE.find(after)?.groupValues?.get(1)
            if ((nextW != null && nextW in TIME_FOLLOW_BLOCKLIST) || MERIDIEM_START_RE.containsMatchIn(after)) {
                m.value
            } else {
                val hr = parseNumberWords(m.groupValues[2])
                val minRaw = m.groupValues[3].trim().lowercase(Locale.ROOT)
                val mins = if (minRaw.startsWith("oh ")) {
                    UNITS[minRaw.split(Regex("\\s+"))[1]]
                } else {
                    parseNumberWords(minRaw)
                }
                if (hr == null || mins == null || hr !in 1L..12L || mins !in 0L..59L) {
                    m.value
                } else {
                    String.format(Locale.US, "%s %d:%02d", m.groupValues[1], hr, mins)
                }
            }
        }
        out = PREP_TIME_H_RE.replace(out) { m ->
            val hr = parseNumberWords(m.groupValues[2])
            if (hr == null || hr !in 1L..12L) m.value else "${m.groupValues[1]} $hr"
        }
        return out
    }

    private fun replaceStandaloneNumbers(text: String): String {
        return STANDALONE_NUM_RE.replace(text) { m ->
            val raw = m.groupValues[1]
            val lower = raw.trim().lowercase(Locale.ROOT)
            val start = m.range.first
            val end = m.range.last + 1
            val before = text.substring(0, start).trimEnd().lowercase(Locale.ROOT)
            val after = text.substring(end).trimStart().lowercase(Locale.ROOT)

            if (lower in SCALES || BARE_A_SCALE_RE.matches(lower)) {
                return@replace raw
            }
            if (OR_TO_AFTER_RE.containsMatchIn(after)) return@replace raw
            if (OR_TO_BEFORE_RE.containsMatchIn(before)) return@replace raw
            if ((lower == "a hundred" || lower == "one hundred") && after.startsWith("percent")) {
                return@replace raw
            }

            val value = parseNumberWords(raw) ?: return@replace raw
            if (value >= 10L) {
                val tokCount = SPACE_HYPHEN_RE.split(lower).count { it.isNotEmpty() }
                if (value in 1900L..2099L && tokCount in 2..3) {
                    return@replace value.toString()
                }
                return@replace formatInt(value)
            }
            if (value in 2L..9L) {
                val nextW = LEADING_WORD_RE.find(after)?.groupValues?.get(1)
                if (nextW != null && nextW in UNIT_NOUNS) {
                    return@replace value.toString()
                }
            }
            raw
        }
    }

    /**
     * Applies conservative, deterministic English ITN v2 rules to an ASR transcript.
     */
    @JvmStatic
    fun format(text: String): String {
        if (text.isBlank()) return text

        var out = text

        // 1. Emails, standalone domains/filenames, and titles
        out = replaceEmails(out)
        out = replaceDomainsAndFiles(out)
        out = DOCTOR_TITLE_RE.replace(out) { m -> "Dr. ${m.groupValues[1]}" }

        // 1b. Spoken phone numbers (before general digit/number parsing)
        out = replacePhoneNumbers(out)

        // 1c. Spoken #, invoice/ticket/order IDs, quarters, and labeled small integers
        out = replaceIdentifiers(out)

        // 2. Version strings (v4.2, v3)
        out = VERSION_DECIMAL_RE.replace(out) { m ->
            val dec = parseDecimalPhrase(m.groupValues[2], m.groupValues[3])
            if (dec != null) "v$dec" else m.value
        }
        out = VERSION_INT_RE.replace(out) { m ->
            val v = parseNumberWords(m.groupValues[2])
            if (v != null) "v$v" else m.value
        }

        // 3. Percentages (decimal first, then integer)
        out = DECIMAL_PERCENT_RE.replace(out) { m ->
            val dec = parseDecimalPhrase(m.groupValues[1], m.groupValues[2])
            if (dec != null) "$dec%" else m.value
        }
        out = INT_PERCENT_RE.replace(out) { m ->
            val v = parseNumberWords(m.groupValues[1])
            if (v != null) "$v%" else m.value
        }

        // 4. Currency ($4.99, $2.5 million, $25,000)
        out = DOLLARS_CENTS_RE.replace(out) { m ->
            val d = parseNumberWords(m.groupValues[1])
            val c = parseNumberWords(m.groupValues[2])
            if (d == null || c == null || c !in 0L..99L) m.value else formatCurrencyAmount(d, c)
        }
        out = DECIMAL_SCALE_DOLLARS_RE.replace(out) { m ->
            val dec = parseDecimalPhrase(m.groupValues[1], m.groupValues[2])
            if (dec == null) m.value else "$$dec ${m.groupValues[3].lowercase(Locale.ROOT)}"
        }
        out = DOLLARS_RE.replace(out) { m ->
            val d = parseNumberWords(m.groupValues[1])
            if (d == null) m.value else formatCurrencyAmount(d)
        }

        // 5. Standalone decimals ("two point four" -> "2.4")
        out = DECIMAL_RE.replace(out) { m ->
            parseDecimalPhrase(m.groupValues[1], m.groupValues[2]) ?: m.value
        }

        // 6. Times ("seven fifteen pm" -> "7:15 PM", "at three fifteen" -> "at 3:15", "around six." -> "around 6.")
        out = replaceTimes(out)

        // 6b. Street addresses & spoken digit runs / 3-digit codes
        out = replaceStreetAddresses(out)
        out = replaceDigitRunsAndCodes(out)

        // 7. Month + ordinal ("November twenty second" -> "November 22nd") & compound ordinals
        out = MONTH_ORDINAL_RE.replace(out) { m ->
            val ordStr = parseOrdinal(m.groupValues[2])
            if (ordStr != null) "${m.groupValues[1]} $ordStr" else m.value
        }
        out = COMPOUND_ORDINAL_RE.replace(out) { m ->
            parseOrdinal(m.value) ?: m.value
        }

        // 8. Standalone numbers >= 10, years, and 2..9 before explicit units
        out = replaceStandaloneNumbers(out)

        // 9. Spoken slash paths ("budget slash 2026" -> "budget/2026")
        out = replaceSlashPaths(out)

        return out
    }
}
