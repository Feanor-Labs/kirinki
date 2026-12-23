#!/usr/bin/env python3
"""Deterministic, general-purpose offline Inverse Text Normalization (ITN) for English ASR.

Converts spoken numbers, decimals, percentages, currency, times, month-ordinals, version strings,
and unambiguous spoken emails/domains into standard written form without an LLM or hardcoded
dataset-specific phrases.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

_UNITS = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}

_TEENS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

_ORDINAL_WORDS = {
    "first": (1, "1st"),
    "second": (2, "2nd"),
    "third": (3, "3rd"),
    "fourth": (4, "4th"),
    "fifth": (5, "5th"),
    "sixth": (6, "6th"),
    "seventh": (7, "7th"),
    "eighth": (8, "8th"),
    "ninth": (9, "9th"),
    "tenth": (10, "10th"),
    "eleventh": (11, "11th"),
    "twelfth": (12, "12th"),
    "thirteenth": (13, "13th"),
    "fourteenth": (14, "14th"),
    "fifteenth": (15, "15th"),
    "sixteenth": (16, "16th"),
    "seventeenth": (17, "17th"),
    "eighteenth": (18, "18th"),
    "nineteenth": (19, "19th"),
    "twentieth": (20, "20th"),
    "thirtieth": (30, "30th"),
}

_MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

_UNIT_NOUNS = frozenset(
    {
        "seconds",
        "second",
        "minutes",
        "minute",
        "hours",
        "hour",
        "miles",
        "mile",
        "feet",
        "foot",
        "inches",
        "inch",
        "pounds",
        "grams",
        "kilograms",
        "meters",
        "kilometers",
        "gb",
        "mb",
        "kb",
        "tb",
        "ms",
        "hz",
        "khz",
        "px",
    }
)

_EMAIL_BLOCKLIST = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "by",
        "from",
        "or",
        "and",
        "but",
        "if",
        "it",
        "we",
        "he",
        "she",
        "they",
        "you",
        "i",
        "this",
        "that",
        "look",
        "looking",
        "meet",
        "meeting",
        "back",
        "live",
        "work",
        "working",
        "stay",
        "staying",
        "start",
        "starting",
        "end",
        "ending",
        "arrived",
        "arrive",
    }
)

_NUM_WORD_SET = set(_UNITS) | set(_TEENS) | set(_TENS) | set(_SCALES)
_SINGLE_DIGIT_WORDS = {k: v for k, v in _UNITS.items()}
_DIGIT_WORD_RE_PART = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
_NONZERO_DIGIT_RE_PART = r"(?:one|two|three|four|five|six|seven|eight|nine)"
_TEN_TO_99_RE_PART = (
    r"(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?)"
)
_MINUTE_WORD_RE_PART = (
    r"(?:oh\s+(?:one|two|three|four|five|six|seven|eight|nine)|"
    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"(?:twenty|thirty|forty|fifty)(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?)"
)
_HOUR_WORD_RE_PART = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_STREET_SUFFIX_RE_PART = (
    r"(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Court|Ct|Drive|Dr|Boulevard|Blvd|Way|Place|Pl|Parkway|Pkwy|Circle|Cir|Trail|Trl)"
)
_SLASH_BLOCKLIST = frozenset(
    {
        "and", "or", "yes", "no", "true", "false", "he", "she", "they", "him", "her", "his",
        "it", "a", "an", "the", "to", "in", "on", "at", "for", "with", "by", "of", "is", "are",
        "was", "were", "be", "if", "so", "not", "this", "that", "either", "neither", "both",
    }
)
_TIME_FOLLOW_BLOCKLIST = frozenset(
    set(_UNIT_NOUNS)
    | {
        "hundred", "thousand", "million", "billion", "percent", "dollars", "dollar",
        "cents", "cent", "days", "day", "weeks", "week", "months", "month", "years", "year",
        "requests", "commits", "people", "items", "times", "blocks", "floors", "rooms",
        "street", "st", "avenue", "ave", "road", "rd", "lane", "ln", "court", "ct",
        "drive", "dr", "boulevard", "blvd", "way", "place", "pl",
    }
)

_NUM_PHRASE_PATTERN = (
    r"(?:(?:a\s+)?(?:hundred|thousand|million|billion)|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|"
    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:[\s-]+(?:and[\s-]+)?(?:"
    r"zero|one|two|three|four|five|six|seven|eight|nine|"
    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million|billion))*"
)


def _ordinal_suffix(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def parse_number_words(phrase: str) -> Optional[int]:
    """Parse an English number phrase into an integer, or return None if ambiguous/invalid."""
    tokens = [t for t in re.split(r"[\s-]+", phrase.strip().lower()) if t and t != "and"]
    if not tokens:
        return None
    if tokens == ["a", "hundred"]:
        return 100
    if tokens == ["a", "thousand"]:
        return 1_000
    if tokens == ["a", "million"]:
        return 1_000_000
    if tokens == ["a", "billion"]:
        return 1_000_000_000
    if tokens[0] == "a" and len(tokens) >= 2 and tokens[1] in _SCALES:
        tokens[0] = "one"

    # Spoken year / pair pattern: "twenty twenty six" (2026), "nineteen ninety nine" (1999)
    if len(tokens) in (2, 3) and tokens[0] in ("nineteen", "twenty"):
        hi = _TEENS.get(tokens[0], _TENS.get(tokens[0]))
        if hi is not None:
            if len(tokens) == 2 and tokens[1] in _TENS:
                return hi * 100 + _TENS[tokens[1]]
            if len(tokens) == 2 and tokens[1] in _TEENS:
                return hi * 100 + _TEENS[tokens[1]]
            if len(tokens) == 3 and tokens[1] == "oh" and tokens[2] in _UNITS:
                return hi * 100 + _UNITS[tokens[2]]
            if len(tokens) == 3 and tokens[1] in _TENS and tokens[2] in _UNITS and tokens[2] != "oh":
                return hi * 100 + _TENS[tokens[1]] + _UNITS[tokens[2]]

    total = 0
    current = 0
    seen_any = False
    for tok in tokens:
        if tok == "oh":
            return None
        if tok in _UNITS:
            if current % 10 != 0 and current < 100:
                return None
            current += _UNITS[tok]
            seen_any = True
        elif tok in _TEENS:
            if current % 100 != 0:
                return None
            current += _TEENS[tok]
            seen_any = True
        elif tok in _TENS:
            if current % 100 != 0:
                return None
            current += _TENS[tok]
            seen_any = True
        elif tok == "hundred":
            if current == 0:
                current = 100
            elif current < 100:
                current *= 100
            else:
                return None
            seen_any = True
        elif tok in ("thousand", "million", "billion"):
            scale = _SCALES[tok]
            if current == 0:
                current = 1
            total += current * scale
            current = 0
            seen_any = True
        else:
            return None
    return (total + current) if seen_any else None


def _parse_decimal_phrase(int_part: str, frac_part: str) -> Optional[str]:
    int_val = parse_number_words(int_part)
    if int_val is None:
        return None
    frac_tokens = [t for t in re.split(r"[\s-]+", frac_part.strip().lower()) if t]
    if not frac_tokens:
        return None
    if all(t in _SINGLE_DIGIT_WORDS for t in frac_tokens):
        digits = "".join(str(_SINGLE_DIGIT_WORDS[t]) for t in frac_tokens)
        return f"{int_val}.{digits}"
    frac_val = parse_number_words(frac_part)
    if frac_val is not None and 0 <= frac_val < 1000:
        return f"{int_val}.{frac_val}"
    return None


def _format_int(n: int) -> str:
    if abs(n) >= 10_000:
        return f"{n:,}"
    return str(n)


def _format_currency_amount(n: int, cents: Optional[int] = None) -> str:
    if cents is not None:
        return f"${n:,}.{cents:02d}" if n >= 10_000 else f"${n}.{cents:02d}"
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"${n // 1_000_000} million"
    if n >= 1_000_000_000 and n % 1_000_000_000 == 0:
        return f"${n // 1_000_000_000} billion"
    return f"${n:,}" if n >= 1_000 else f"${n}"


_EMAIL_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9._-]{1,30})\s+at\s+([A-Za-z][A-Za-z0-9-]{1,30})\s+dot\s+(com|org|net|io|ai|dev|app|edu|gov|co)\b",
    re.IGNORECASE,
)

_DOMAIN_OR_FILE_RE = re.compile(
    r"(?<!@)\b([A-Za-z][A-Za-z0-9_-]{1,30})(?:\s+dot\s+([A-Za-z][A-Za-z0-9_-]{1,30}))?\s+dot\s+"
    r"(com|org|net|io|ai|co|dev|app|edu|gov|ts|tsx|js|jsx|py|swift|rs|go|json|yaml|yml|toml|md|sql|sh|html|css)\b",
    re.IGNORECASE,
)

_SLASH_PATH_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_-]{1,24})\s+slash\s+(\d{2,4}|[A-Za-z0-9_-]{2,24})\b",
    re.IGNORECASE,
)

_DOCTOR_TITLE_RE = re.compile(r"\bDoctor\s+([A-Z][A-Za-z'-]{1,30})\b")

_PHONE_10_RE = re.compile(
    rf"\b({_DIGIT_WORD_RE_PART})(?:[\s,-]+({_DIGIT_WORD_RE_PART})){{9}}\b",
    re.IGNORECASE,
)
_PHONE_10_CAPTURE_RE = re.compile(
    r"\b"
    + r"(?:[\s,-]+)".join([f"({_DIGIT_WORD_RE_PART})"] * 10)
    + r"\b",
    re.IGNORECASE,
)
_PHONE_7_CTX_RE = re.compile(
    r"\b(number(?:\s+is)?|phone(?:\s+is)?|fax(?:\s+is)?|call|text|dial)\s+"
    + r"(?:[\s,-]+)".join([f"({_DIGIT_WORD_RE_PART})"] * 7)
    + r"\b",
    re.IGNORECASE,
)

_DIGIT_RUN_OR_PAIR_RE_PART = (
    rf"(?:{_DIGIT_WORD_RE_PART}(?:[\s,-]+{_DIGIT_WORD_RE_PART}){{2,7}}|"
    rf"{_TEN_TO_99_RE_PART}[\s-]+(?:oh\s+{_NONZERO_DIGIT_RE_PART}|{_TEN_TO_99_RE_PART})|"
    rf"{_NONZERO_DIGIT_RE_PART}[\s-]+(?:oh\s+{_NONZERO_DIGIT_RE_PART}|{_TEN_TO_99_RE_PART}))"
)

_HASH_ID_RE = re.compile(
    rf"\b(?:hash|pound)\s+({_DIGIT_RUN_OR_PAIR_RE_PART}|{_NUM_PHRASE_PATTERN})\b",
    re.IGNORECASE,
)

_LABELED_ID_RE = re.compile(
    rf"\b(invoice|order|ticket|issue|case|confirmation|ext|extension|pin|port|code)\s+"
    rf"(?:(number|hash|pound)\s+)?({_DIGIT_RUN_OR_PAIR_RE_PART})\b",
    re.IGNORECASE,
)

_QUARTER_RE = re.compile(r"\b(Q)\s+(one|two|three|four)\b")

_LABELED_SMALL_INT_RE = re.compile(
    r"\b(version|build|terminal|gate|tier|phase|step|part|chapter|room|floor)\s+"
    r"(one|two|three|four|five|six|seven|eight|nine)(?!\s+point\b)\b",
    re.IGNORECASE,
)

_STREET_ADDR_RE = re.compile(
    rf"\b({_DIGIT_RUN_OR_PAIR_RE_PART})\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+{_STREET_SUFFIX_RE_PART})\b"
)

_PREP_TIME_HM_RE = re.compile(
    rf"\b(at|around|by|until|till|before|after)\s+({_HOUR_WORD_RE_PART})\s+({_MINUTE_WORD_RE_PART})\b",
    re.IGNORECASE,
)

_PREP_TIME_H_RE = re.compile(
    rf"\b(at|around)\s+({_HOUR_WORD_RE_PART})(?=[.,?!]|$)",
    re.IGNORECASE,
)

_DIGIT_RUN_3PLUS_RE = re.compile(
    rf"\b({_DIGIT_WORD_RE_PART}(?:[\s-]+{_DIGIT_WORD_RE_PART}){{2,7}})\b",
    re.IGNORECASE,
)

_THREE_DIGIT_CODE_RE = re.compile(
    rf"\b({_NONZERO_DIGIT_RE_PART})\s+({_TEN_TO_99_RE_PART})\b",
    re.IGNORECASE,
)

_VERSION_DECIMAL_RE = re.compile(
    rf"\b(v)\s+({_NUM_PHRASE_PATTERN})\s+point\s+((?:zero|oh|one|two|three|four|five|six|seven|eight|nine|{_NUM_PHRASE_PATTERN})(?:\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))*)\b",
    re.IGNORECASE,
)

_VERSION_INT_RE = re.compile(
    r"\b(v)\s+(one|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.IGNORECASE,
)

_DECIMAL_PERCENT_RE = re.compile(
    rf"\b({_NUM_PHRASE_PATTERN})\s+point\s+((?:zero|oh|one|two|three|four|five|six|seven|eight|nine)(?:\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))*|{_NUM_PHRASE_PATTERN})\s+percent\b",
    re.IGNORECASE,
)

_INT_PERCENT_RE = re.compile(
    rf"\b({_NUM_PHRASE_PATTERN})\s+percent\b",
    re.IGNORECASE,
)

_DOLLARS_CENTS_RE = re.compile(
    rf"\b({_NUM_PHRASE_PATTERN})\s+dollars?(?:\s+and)?\s+({_NUM_PHRASE_PATTERN})\s+cents?\b",
    re.IGNORECASE,
)

_DECIMAL_SCALE_DOLLARS_RE = re.compile(
    rf"\b({_NUM_PHRASE_PATTERN})\s+point\s+((?:zero|oh|one|two|three|four|five|six|seven|eight|nine)+(?:\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))*)\s+(thousand|million|billion)\s+dollars?\b",
    re.IGNORECASE,
)

_DOLLARS_RE = re.compile(
    rf"\b({_NUM_PHRASE_PATTERN})\s+dollars?\b",
    re.IGNORECASE,
)

_DECIMAL_RE = re.compile(
    rf"\b({_NUM_PHRASE_PATTERN})\s+point\s+((?:zero|oh|one|two|three|four|five|six|seven|eight|nine)(?:\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine))*)\b",
    re.IGNORECASE,
)

_TIME_MIN_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"(oh\s+(?:one|two|three|four|five|six|seven|eight|nine)|"
    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"(?:twenty|thirty|forty|fifty)(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?)\s*"
    r"(a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)

_TIME_HOUR_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)

_MONTH_ORDINAL_RE = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(?:the\s+)?((?:twenty|thirty)[\s-]+(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)|"
    + "|".join(_ORDINAL_WORDS.keys())
    + r")\b",
    re.IGNORECASE,
)

_COMPOUND_ORDINAL_RE = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\s-]+(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\b",
    re.IGNORECASE,
)

_STANDALONE_NUM_RE = re.compile(
    rf"\b({_NUM_PHRASE_PATTERN})\b",
    re.IGNORECASE,
)


def _parse_ordinal(text: str) -> Optional[str]:
    clean = re.sub(r"[\s-]+", " ", text.strip().lower())
    if clean in _ORDINAL_WORDS:
        return _ORDINAL_WORDS[clean][1]
    parts = clean.split()
    if len(parts) == 2 and parts[0] in _TENS and parts[1] in _ORDINAL_WORDS:
        n = _TENS[parts[0]] + _ORDINAL_WORDS[parts[1]][0]
        return _ordinal_suffix(n)
    return None


def _parse_digit_run_or_pair(phrase: str) -> Optional[str]:
    """Parse spoken digit runs ('four eight one nine' -> '4819') or 3/4-digit pairs ('twelve forty' -> '1240')."""
    tokens = [t for t in re.split(r"[\s,-]+", phrase.strip().lower()) if t]
    if not tokens:
        return None
    if len(tokens) >= 3 and all(t in _SINGLE_DIGIT_WORDS for t in tokens):
        return "".join(str(_SINGLE_DIGIT_WORDS[t]) for t in tokens)

    # Split into two halves for 2-pair ("twelve forty" -> 1240, "forty four twenty" -> 4420) or 3-digit ("two fourteen" -> 214)
    def _parse_10_99(toks: List[str]) -> Optional[int]:
        if len(toks) == 1 and toks[0] in _TEENS:
            return _TEENS[toks[0]]
        if len(toks) == 1 and toks[0] in _TENS:
            return _TENS[toks[0]]
        if len(toks) == 2 and toks[0] in _TENS and toks[1] in _UNITS and toks[1] != "oh":
            return _TENS[toks[0]] + _UNITS[toks[1]]
        return None

    def _parse_second_pair(toks: List[str]) -> Optional[str]:
        if len(toks) == 2 and toks[0] == "oh" and toks[1] in _UNITS and toks[1] != "oh":
            return f"0{_UNITS[toks[1]]}"
        val = _parse_10_99(toks)
        if val is not None:
            return f"{val:02d}"
        return None

    # 3-digit: [1..9] + second_pair
    if tokens[0] in _UNITS and tokens[0] != "oh":
        sec = _parse_second_pair(tokens[1:])
        if sec is not None:
            return f"{_UNITS[tokens[0]]}{sec}"

    # 4-digit: first_pair(10..99) + second_pair(01..99)
    for split_i in (1, 2):
        if split_i < len(tokens):
            first = _parse_10_99(tokens[:split_i])
            sec = _parse_second_pair(tokens[split_i:])
            if first is not None and sec is not None:
                return f"{first}{sec}"

    val = parse_number_words(phrase)
    if val is not None:
        return str(val)
    return None


def _replace_emails(text: str) -> str:
    def _sub(m: re.Match[str]) -> str:
        user, domain, tld = m.group(1), m.group(2), m.group(3)
        if user.lower() in _EMAIL_BLOCKLIST or domain.lower() in _EMAIL_BLOCKLIST:
            return m.group(0)
        return f"{user.lower()}@{domain.lower()}.{tld.lower()}"

    return _EMAIL_RE.sub(_sub, text)


def _replace_domains_and_files(text: str) -> str:
    def _sub(m: re.Match[str]) -> str:
        p1, p2, ext = m.group(1), m.group(2), m.group(3)
        if p1.lower() in _EMAIL_BLOCKLIST:
            return m.group(0)
        if p2 is not None and p2.lower() in _EMAIL_BLOCKLIST:
            return m.group(0)
        parts = [p1.lower()] + ([p2.lower()] if p2 else []) + [ext.lower()]
        return ".".join(parts)

    return _DOMAIN_OR_FILE_RE.sub(_sub, text)


def _replace_slash_paths(text: str) -> str:
    def _sub(m: re.Match[str]) -> str:
        lhs, rhs = m.group(1), m.group(2)
        if lhs.lower() in _SLASH_BLOCKLIST or rhs.lower() in _SLASH_BLOCKLIST:
            return m.group(0)
        return f"{lhs}/{rhs}"

    return _SLASH_PATH_RE.sub(_sub, text)


def _replace_phone_numbers(text: str) -> str:
    def _sub10(m: re.Match[str]) -> str:
        digits = "".join(str(_SINGLE_DIGIT_WORDS[m.group(i).lower()]) for i in range(1, 11))
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"

    def _sub7(m: re.Match[str]) -> str:
        prefix = m.group(1)
        digits = "".join(str(_SINGLE_DIGIT_WORDS[m.group(i).lower()]) for i in range(2, 9))
        return f"{prefix} {digits[:3]}-{digits[3:]}"

    text = _PHONE_10_CAPTURE_RE.sub(_sub10, text)
    text = _PHONE_7_CTX_RE.sub(_sub7, text)
    return text


def _replace_identifiers(text: str) -> str:
    def _sub_hash(m: re.Match[str]) -> str:
        parsed = _parse_digit_run_or_pair(m.group(1))
        return f"#{parsed}" if parsed is not None else m.group(0)

    def _sub_labeled(m: re.Match[str]) -> str:
        label, sep_kw, num_raw = m.group(1), m.group(2), m.group(3)
        parsed = _parse_digit_run_or_pair(num_raw)
        if parsed is None:
            return m.group(0)
        if sep_kw and sep_kw.lower() in ("hash", "pound"):
            return f"{label} #{parsed}"
        return f"{label} {parsed}"

    text = _HASH_ID_RE.sub(_sub_hash, text)
    text = _LABELED_ID_RE.sub(_sub_labeled, text)
    text = _QUARTER_RE.sub(lambda m: f"{m.group(1)}{_UNITS[m.group(2).lower()]}", text)
    text = _LABELED_SMALL_INT_RE.sub(
        lambda m: f"{m.group(1)} {_UNITS[m.group(2).lower()]}",
        text,
    )
    return text


def _replace_street_addresses(text: str) -> str:
    def _sub(m: re.Match[str]) -> str:
        parsed = _parse_digit_run_or_pair(m.group(1))
        if parsed is None:
            return m.group(0)
        return f"{parsed} {m.group(2)}"

    return _STREET_ADDR_RE.sub(_sub, text)


def _replace_digit_runs_and_codes(text: str) -> str:
    def _sub_run(m: re.Match[str]) -> str:
        start, end = m.span()
        after = text[end:].lstrip().lower()
        next_w = re.match(r"^([a-z]+)\b", after)
        if next_w and next_w.group(1) in ("hundred", "thousand", "million", "billion", "percent", "dollars", "dollar"):
            return m.group(0)
        parsed = _parse_digit_run_or_pair(m.group(1))
        return parsed if parsed is not None else m.group(0)

    def _sub_code3(m: re.Match[str]) -> str:
        start, end = m.span()
        before = text[:start].rstrip().lower()
        after = text[end:].lstrip().lower()
        if re.search(r"\b(?:at|around|by|until|till|before|after)$", before):
            return m.group(0)
        next_w = re.match(r"^([a-z]+)\b", after)
        if next_w and next_w.group(1) in _TIME_FOLLOW_BLOCKLIST:
            return m.group(0)
        if re.match(r"^a\.?m\.?\b|^p\.?m\.?\b", after):
            return m.group(0)
        parsed = _parse_digit_run_or_pair(m.group(0))
        return parsed if parsed is not None else m.group(0)

    text = _DIGIT_RUN_3PLUS_RE.sub(_sub_run, text)
    text = _THREE_DIGIT_CODE_RE.sub(_sub_code3, text)
    return text


def _replace_times(text: str) -> str:
    def _sub_hm(m: re.Match[str]) -> str:
        hr = parse_number_words(m.group(1))
        min_raw = m.group(2).strip().lower()
        if min_raw.startswith("oh "):
            mins = _UNITS.get(min_raw.split()[1])
        else:
            mins = parse_number_words(min_raw)
        if hr is None or mins is None or not (1 <= hr <= 12) or not (0 <= mins <= 59):
            return m.group(0)
        meridiem = m.group(3).replace(".", "").upper()
        return f"{hr}:{mins:02d} {meridiem}"

    def _sub_h(m: re.Match[str]) -> str:
        hr = parse_number_words(m.group(1))
        if hr is None or not (1 <= hr <= 12):
            return m.group(0)
        meridiem = m.group(2).replace(".", "").upper()
        return f"{hr} {meridiem}"

    def _sub_prep_hm(m: re.Match[str]) -> str:
        start, end = m.span()
        after = text[end:].lstrip().lower()
        next_w = re.match(r"^([a-z]+)\b", after)
        if next_w and next_w.group(1) in _TIME_FOLLOW_BLOCKLIST:
            return m.group(0)
        if re.match(r"^a\.?m\.?\b|^p\.?m\.?\b", after):
            return m.group(0)
        hr = parse_number_words(m.group(2))
        min_raw = m.group(3).strip().lower()
        if min_raw.startswith("oh "):
            mins = _UNITS.get(min_raw.split()[1])
        else:
            mins = parse_number_words(min_raw)
        if hr is None or mins is None or not (1 <= hr <= 12) or not (0 <= mins <= 59):
            return m.group(0)
        return f"{m.group(1)} {hr}:{mins:02d}"

    def _sub_prep_h(m: re.Match[str]) -> str:
        hr = parse_number_words(m.group(2))
        if hr is None or not (1 <= hr <= 12):
            return m.group(0)
        return f"{m.group(1)} {hr}"

    text = _TIME_MIN_RE.sub(_sub_hm, text)
    text = _TIME_HOUR_RE.sub(_sub_h, text)
    text = _PREP_TIME_HM_RE.sub(_sub_prep_hm, text)
    text = _PREP_TIME_H_RE.sub(_sub_prep_h, text)
    return text


def _replace_standalone_numbers(text: str) -> str:
    def _sub(m: re.Match[str]) -> str:
        raw = m.group(1)
        lower = raw.strip().lower()
        start, end = m.span()
        before = text[:start].rstrip().lower()
        after = text[end:].lstrip().lower()

        # Never convert a bare scale word or idiomatic "a million" / "a thousand" / "a hundred" on its own.
        if lower in _SCALES or re.fullmatch(r"a\s+(?:hundred|thousand|million|billion)", lower):
            return raw

        # Protect common non-numeric idioms ("one or two", "two or three", "a hundred percent")
        if re.match(r"^(?:or|to)\s+(?:one|two|three|four|five|six|seven|eight|nine|ten)\b", after):
            return raw
        if re.search(r"\b(?:one|two|three|four|five|six|seven|eight|nine)\s+(?:or|to)$", before):
            return raw
        if lower in ("a hundred", "one hundred") and after.startswith("percent"):
            return raw

        val = parse_number_words(raw)
        if val is None:
            return raw

        # Always convert >= 10 (including years like 2026 and compounds like 25, 312, 12,000)
        if val >= 10:
            if 1900 <= val <= 2099 and len(re.split(r"[\s-]+", lower)) in (2, 3):
                return str(val)
            return _format_int(val)

        # Convert 2..9 only before explicit measurement/time units
        if 2 <= val <= 9:
            next_word_match = re.match(r"^([a-z]+)\b", after)
            if next_word_match and next_word_match.group(1) in _UNIT_NOUNS:
                return str(val)

        return raw

    return _STANDALONE_NUM_RE.sub(_sub, text)


def format_offline_itn(text: str) -> str:
    """Apply conservative, deterministic English ITN rules to a raw ASR transcript."""
    if not text or not text.strip():
        return text

    out = text

    # 1. Emails, standalone domains/filenames, and titles
    out = _replace_emails(out)
    out = _replace_domains_and_files(out)
    out = _DOCTOR_TITLE_RE.sub(r"Dr. \1", out)

    # 1b. Spoken phone numbers (before general digit/number parsing)
    out = _replace_phone_numbers(out)

    # 1c. Spoken #, invoice/ticket/order IDs, quarters, and labeled small integers
    out = _replace_identifiers(out)

    # 2. Version strings (v4.2, v3)
    def _ver_dec(m: re.Match[str]) -> str:
        dec = _parse_decimal_phrase(m.group(2), m.group(3))
        return f"v{dec}" if dec is not None else m.group(0)

    out = _VERSION_DECIMAL_RE.sub(_ver_dec, out)
    out = _VERSION_INT_RE.sub(
        lambda m: f"v{parse_number_words(m.group(2))}" if parse_number_words(m.group(2)) is not None else m.group(0),
        out,
    )

    # 3. Percentages (decimal first, then integer)
    def _dec_pct(m: re.Match[str]) -> str:
        dec = _parse_decimal_phrase(m.group(1), m.group(2))
        return f"{dec}%" if dec is not None else m.group(0)

    out = _DECIMAL_PERCENT_RE.sub(_dec_pct, out)
    out = _INT_PERCENT_RE.sub(
        lambda m: f"{parse_number_words(m.group(1))}%" if parse_number_words(m.group(1)) is not None else m.group(0),
        out,
    )

    # 4. Currency ($4.99, $2.5 million, $25,000)
    def _dol_cents(m: re.Match[str]) -> str:
        d = parse_number_words(m.group(1))
        c = parse_number_words(m.group(2))
        if d is None or c is None or not (0 <= c <= 99):
            return m.group(0)
        return _format_currency_amount(d, c)

    def _dec_scale_dol(m: re.Match[str]) -> str:
        dec = _parse_decimal_phrase(m.group(1), m.group(2))
        if dec is None:
            return m.group(0)
        return f"${dec} {m.group(3).lower()}"

    def _dol(m: re.Match[str]) -> str:
        d = parse_number_words(m.group(1))
        if d is None:
            return m.group(0)
        return _format_currency_amount(d)

    out = _DOLLARS_CENTS_RE.sub(_dol_cents, out)
    out = _DECIMAL_SCALE_DOLLARS_RE.sub(_dec_scale_dol, out)
    out = _DOLLARS_RE.sub(_dol, out)

    # 5. Standalone decimals ("two point four" -> "2.4")
    def _dec(m: re.Match[str]) -> str:
        dec = _parse_decimal_phrase(m.group(1), m.group(2))
        return dec if dec is not None else m.group(0)

    out = _DECIMAL_RE.sub(_dec, out)

    # 6. Times ("seven fifteen pm" -> "7:15 PM", "at three fifteen" -> "at 3:15", "around six." -> "around 6.")
    out = _replace_times(out)

    # 6b. Street addresses & spoken digit runs / 3-digit codes ("twelve forty Birchwood Lane" -> "1240 Birchwood Lane")
    out = _replace_street_addresses(out)
    out = _replace_digit_runs_and_codes(out)

    # 7. Month + ordinal ("November twenty second" -> "November 22nd") & compound ordinals
    def _month_ord(m: re.Match[str]) -> str:
        ord_str = _parse_ordinal(m.group(2))
        return f"{m.group(1)} {ord_str}" if ord_str else m.group(0)

    out = _MONTH_ORDINAL_RE.sub(_month_ord, out)
    out = _COMPOUND_ORDINAL_RE.sub(
        lambda m: _parse_ordinal(m.group(0)) or m.group(0),
        out,
    )

    # 8. Standalone numbers >= 10, years, and 2..9 before explicit units
    out = _replace_standalone_numbers(out)

    # 9. Spoken slash paths ("budget slash 2026" -> "budget/2026")
    out = _replace_slash_paths(out)

    return out
