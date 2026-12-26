package ai.feanorlabs.kirinki

import java.text.Normalizer
import java.util.Locale

/**
 * Pluggable language identifier used by [KirinkiGlobalTranscriber] to lock the session language
 * after Chunk 1 on utterances longer than 5 seconds in `KEYBOARD_RESIDENT_5S` mode (Android
 * replacement for Apple's `NLLanguageRecognizer`).
 */
fun interface KirinkiLanguageIdentifier {
    /**
     * Identifies the [Core12Language] of [text], or returns `null` if undetermined.
     */
    fun identify(text: String): Core12Language?
}

/**
 * Adapter that converts any external BCP-47 language tagger (such as Google ML Kit's
 * `com.google.mlkit:language-id`) into a [KirinkiLanguageIdentifier] without pulling
 * Google Play Services into the core AAR.
 *
 * Example ML Kit integration:
 * ```kotlin
 * val mlKitClient = LanguageIdentification.getClient(
 *     LanguageIdentificationOptions.Builder().setConfidenceThreshold(0.35f).build()
 * )
 * val mlKitIdentifier = Bcp47LanguageIdentifier { text ->
 *     Tasks.await(mlKitClient.identifyLanguage(text))
 * }
 * ```
 */
class Bcp47LanguageIdentifier(
    private val tagProvider: (String) -> String?,
) : KirinkiLanguageIdentifier {
    override fun identify(text: String): Core12Language? {
        val trimmed = text.trim()
        if (trimmed.length < 2) return null
        val tag = tagProvider(trimmed) ?: return null
        return Core12Language.fromCode(tag)
    }
}

/**
 * Built-in zero-dependency language identifier covering all 12 Kirinki-Global (`core12`) languages:
 * `en, es, fr, de, it, pt, pl, zh, ja, ko, ar, vi`.
 *
 * Two-stage design:
 * 1. Deterministic Unicode script/diacritic detection for `ar`, `ko`, `ja`, `zh`, and `vi`.
 * 2. Compact IDF-weighted diacritic, contraction/elision, function-word, and character n-gram
 *    classifier for the 7 European Latin-script languages (`en`, `es`, `fr`, `de`, `it`, `pt`, `pl`).
 */
class Core12LanguageIdentifier : KirinkiLanguageIdentifier {

    override fun identify(text: String): Core12Language? {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return null

        val nfc = Normalizer.normalize(trimmed, Normalizer.Form.NFC)

        var totalLetters = 0
        var nonSpaceChars = 0
        var arabicCount = 0
        var hangulCount = 0
        var kanaCount = 0
        var hanCount = 0
        var vietExclusiveCount = 0
        var latinCount = 0

        var i = 0
        while (i < nfc.length) {
            val cp = nfc.codePointAt(i)
            i += Character.charCount(cp)
            if (!Character.isWhitespace(cp)) nonSpaceChars += 1
            if (!Character.isLetter(cp)) continue
            totalLetters += 1
            when {
                isArabicCodePoint(cp) -> arabicCount += 1
                isHangulCodePoint(cp) -> hangulCount += 1
                isKanaCodePoint(cp) -> kanaCount += 1
                isHanCodePoint(cp) -> hanCount += 1
                isVietnameseExclusiveCodePoint(cp) -> {
                    vietExclusiveCount += 1
                    latinCount += 1
                }
                isLatinLetter(cp) -> latinCount += 1
            }
        }

        if (totalLetters < 2) return null

        // Stage 1: Non-Latin scripts & Vietnamese unique diacritics
        if (arabicCount * 4 >= totalLetters) return Core12Language.AR
        if (hangulCount * 5 >= totalLetters) return Core12Language.KO
        if ((kanaCount + hanCount) * 4 >= totalLetters) {
            return if (kanaCount >= 1) Core12Language.JA else Core12Language.ZH
        }
        if (vietExclusiveCount >= 1 && (vietExclusiveCount >= 2 || vietExclusiveCount * 20 >= totalLetters)) {
            return Core12Language.VI
        }

        // Stage 2: 7-way European Latin-script classification (+ unaccented Vietnamese fallback)
        if (nonSpaceChars < 4 || latinCount < 3) return null
        return classifyLatin(nfc)
    }

    private fun classifyLatin(nfc: String): Core12Language? {
        val scores = DoubleArray(LATIN_LANGS.size)
        val lower = nfc.lowercase(Locale.ROOT)

        // 2a. Diagnostic diacritics and punctuation
        for (ch in lower) {
            CHAR_WEIGHTS[ch]?.let { pairs ->
                for ((langIdx, weight) in pairs) {
                    scores[langIdx] += weight
                }
            }
        }

        // 2b. Contractions and Romance elisions on raw apostrophe-bearing tokens
        val rawTokens = RAW_TOKEN_RE.findAll(lower).map { it.value }.toList()
        for (tok in rawTokens) {
            val normTok = tok.replace('\u2019', '\'')
            CONTRACTION_WEIGHTS[normTok]?.let { (langIdx, weight) ->
                scores[langIdx] += weight
            }
            if (normTok.length >= 3 && normTok.contains('\'')) {
                val prefix = normTok.substringBefore('\'') + "'"
                ELISION_PREFIX_WEIGHTS[prefix]?.let { pairs ->
                    for ((langIdx, weight) in pairs) {
                        scores[langIdx] += weight
                    }
                }
            }
        }

        // 2c. High-frequency function words (IDF-weighted across the 7 Latin languages + unaccented vi)
        val words = WORD_RE.findAll(lower).map { it.value }.toList()
        for (word in words) {
            WORD_WEIGHTS[word]?.let { pairs ->
                for ((langIdx, weight) in pairs) {
                    scores[langIdx] += weight
                }
            }
        }

        // 2d. Character 2/3/4-gram profile on space-padded words
        val padded = buildString(lower.length + 16) {
            append('_')
            for (word in words) {
                append(word)
                append('_')
            }
        }
        if (padded.length >= 3) {
            for (idx in 0..(padded.length - 2)) {
                val g2 = padded.substring(idx, idx + 2)
                NGRAM_WEIGHTS[g2]?.let { pairs ->
                    for ((langIdx, weight) in pairs) {
                        scores[langIdx] += weight
                    }
                }
            }
            for (idx in 0..(padded.length - 3)) {
                val g3 = padded.substring(idx, idx + 3)
                NGRAM_WEIGHTS[g3]?.let { pairs ->
                    for ((langIdx, weight) in pairs) {
                        scores[langIdx] += weight
                    }
                }
            }
        }
        if (padded.length >= 4) {
            for (idx in 0..(padded.length - 4)) {
                val g4 = padded.substring(idx, idx + 4)
                NGRAM_WEIGHTS[g4]?.let { pairs ->
                    for ((langIdx, weight) in pairs) {
                        scores[langIdx] += weight
                    }
                }
            }
        }

        var bestIdx = -1
        var bestScore = 0.0
        for (idx in scores.indices) {
            if (scores[idx] > bestScore) {
                bestScore = scores[idx]
                bestIdx = idx
            }
        }
        if (bestIdx < 0 || bestScore < 1.5) return null
        return LATIN_LANGS[bestIdx]
    }

    companion object {
        private const val IDX_EN = 0
        private const val IDX_ES = 1
        private const val IDX_FR = 2
        private const val IDX_DE = 3
        private const val IDX_IT = 4
        private const val IDX_PT = 5
        private const val IDX_PL = 6
        private const val IDX_VI = 7

        private val LATIN_LANGS = arrayOf(
            Core12Language.EN,
            Core12Language.ES,
            Core12Language.FR,
            Core12Language.DE,
            Core12Language.IT,
            Core12Language.PT,
            Core12Language.PL,
            Core12Language.VI,
        )

        private val RAW_TOKEN_RE = Regex("[\\p{L}'\\u2019]+")
        private val WORD_RE = Regex("\\p{L}+")

        private fun isArabicCodePoint(cp: Int): Boolean {
            return cp in 0x0600..0x06FF ||
                cp in 0x0750..0x077F ||
                cp in 0x08A0..0x08FF ||
                cp in 0xFB50..0xFDFF ||
                cp in 0xFE70..0xFEFF
        }

        private fun isHangulCodePoint(cp: Int): Boolean {
            return cp in 0xAC00..0xD7AF ||
                cp in 0x1100..0x11FF ||
                cp in 0x3130..0x318F
        }

        private fun isKanaCodePoint(cp: Int): Boolean {
            return cp in 0x3040..0x309F ||
                cp in 0x30A0..0x30FF ||
                cp in 0x31F0..0x31FF ||
                cp in 0xFF66..0xFF9F
        }

        private fun isHanCodePoint(cp: Int): Boolean {
            return cp in 0x4E00..0x9FFF ||
                cp in 0x3400..0x4DBF ||
                cp in 0xF900..0xFAFF
        }

        private fun isVietnameseExclusiveCodePoint(cp: Int): Boolean {
            return cp == 0x0110 || cp == 0x0111 || // Đ đ
                cp == 0x0102 || cp == 0x0103 || // Ă ă
                cp == 0x01A0 || cp == 0x01A1 || // Ơ ơ
                cp == 0x01AF || cp == 0x01B0 || // Ư ư
                cp in 0x1EA0..0x1EF9 || // Vietnamese Latin Extended Additional precomposed tone vowels
                cp == 0x0128 || cp == 0x0129 || // Ĩ ĩ
                cp == 0x0168 || cp == 0x0169 // Ũ ũ
        }

        private fun isLatinLetter(cp: Int): Boolean {
            return cp in 0x0041..0x005A ||
                cp in 0x0061..0x007A ||
                cp in 0x00C0..0x024F ||
                cp in 0x1E00..0x1EFF
        }

        private val CHAR_WEIGHTS: Map<Char, List<Pair<Int, Double>>> = mapOf(
            // Polish unique / strongly diagnostic
            'ł' to listOf(IDX_PL to 10.0),
            'ą' to listOf(IDX_PL to 8.0),
            'ę' to listOf(IDX_PL to 8.0),
            'ć' to listOf(IDX_PL to 8.0),
            'ń' to listOf(IDX_PL to 8.0),
            'ś' to listOf(IDX_PL to 8.0),
            'ź' to listOf(IDX_PL to 8.0),
            'ż' to listOf(IDX_PL to 8.0),
            // German unique / strongly diagnostic
            'ß' to listOf(IDX_DE to 11.0),
            'ä' to listOf(IDX_DE to 5.0),
            'ö' to listOf(IDX_DE to 5.0),
            'ü' to listOf(IDX_DE to 4.5, IDX_ES to 0.5),
            // Spanish unique
            'ñ' to listOf(IDX_ES to 10.0),
            '¿' to listOf(IDX_ES to 10.0),
            '¡' to listOf(IDX_ES to 10.0),
            // Portuguese unique
            'ã' to listOf(IDX_PT to 10.0),
            'õ' to listOf(IDX_PT to 10.0),
            // French unique / strongly diagnostic
            'œ' to listOf(IDX_FR to 9.0),
            '«' to listOf(IDX_FR to 4.0),
            '»' to listOf(IDX_FR to 4.0),
            'î' to listOf(IDX_FR to 4.0),
            'ï' to listOf(IDX_FR to 3.5),
            'û' to listOf(IDX_FR to 4.0),
            'ë' to listOf(IDX_FR to 3.0),
            // Shared Romance / Polish diacritics
            'ç' to listOf(IDX_FR to 3.0, IDX_PT to 3.5),
            'ê' to listOf(IDX_FR to 2.5, IDX_PT to 2.5),
            'â' to listOf(IDX_FR to 2.5, IDX_PT to 2.0),
            'ô' to listOf(IDX_FR to 2.5, IDX_PT to 2.0),
            'è' to listOf(IDX_FR to 2.2, IDX_IT to 2.8),
            'à' to listOf(IDX_FR to 2.0, IDX_IT to 2.4, IDX_PT to 1.8),
            'ù' to listOf(IDX_FR to 2.2, IDX_IT to 2.6),
            'ì' to listOf(IDX_IT to 4.5),
            'ò' to listOf(IDX_IT to 4.5),
            'é' to listOf(IDX_FR to 1.6, IDX_ES to 1.2, IDX_PT to 1.2, IDX_IT to 1.0),
            'á' to listOf(IDX_ES to 1.6, IDX_PT to 1.6),
            'í' to listOf(IDX_ES to 1.6, IDX_PT to 1.6),
            'ó' to listOf(IDX_ES to 1.3, IDX_PT to 1.3, IDX_PL to 1.5),
            'ú' to listOf(IDX_ES to 1.6, IDX_PT to 1.6),
        )

        private val CONTRACTION_WEIGHTS: Map<String, Pair<Int, Double>> = mapOf(
            // English contractions
            "don't" to (IDX_EN to 6.0),
            "doesn't" to (IDX_EN to 6.0),
            "didn't" to (IDX_EN to 6.0),
            "won't" to (IDX_EN to 6.0),
            "can't" to (IDX_EN to 6.0),
            "couldn't" to (IDX_EN to 6.0),
            "wouldn't" to (IDX_EN to 6.0),
            "shouldn't" to (IDX_EN to 6.0),
            "isn't" to (IDX_EN to 6.0),
            "aren't" to (IDX_EN to 6.0),
            "wasn't" to (IDX_EN to 6.0),
            "weren't" to (IDX_EN to 6.0),
            "haven't" to (IDX_EN to 6.0),
            "hasn't" to (IDX_EN to 6.0),
            "i'm" to (IDX_EN to 6.0),
            "i've" to (IDX_EN to 6.0),
            "i'll" to (IDX_EN to 6.0),
            "i'd" to (IDX_EN to 5.0),
            "you're" to (IDX_EN to 6.0),
            "we're" to (IDX_EN to 6.0),
            "they're" to (IDX_EN to 6.0),
            "it's" to (IDX_EN to 6.0),
            "that's" to (IDX_EN to 6.0),
            "there's" to (IDX_EN to 6.0),
            "let's" to (IDX_EN to 6.0),
            // French contractions
            "c'est" to (IDX_FR to 7.0),
            "n'est" to (IDX_FR to 7.0),
            "j'ai" to (IDX_FR to 7.0),
            "s'il" to (IDX_FR to 6.0),
            "qu'il" to (IDX_FR to 6.0),
            "qu'elle" to (IDX_FR to 6.0),
            "qu'on" to (IDX_FR to 6.0),
            "aujourd'hui" to (IDX_FR to 7.0),
            "d'accord" to (IDX_FR to 6.0),
            // Italian contractions
            "c'è" to (IDX_IT to 7.0),
            "dov'è" to (IDX_IT to 7.0),
            "com'è" to (IDX_IT to 7.0),
            "anch'io" to (IDX_IT to 7.0),
            "po'" to (IDX_IT to 5.0),
        )

        private val ELISION_PREFIX_WEIGHTS: Map<String, List<Pair<Int, Double>>> = mapOf(
            "qu'" to listOf(IDX_FR to 5.0),
            "j'" to listOf(IDX_FR to 5.0),
            "c'" to listOf(IDX_FR to 2.5, IDX_IT to 2.5),
            "n'" to listOf(IDX_FR to 4.0),
            "l'" to listOf(IDX_FR to 2.0, IDX_IT to 2.0),
            "d'" to listOf(IDX_FR to 2.0, IDX_IT to 2.0),
            "s'" to listOf(IDX_FR to 2.5, IDX_IT to 1.5),
            "un'" to listOf(IDX_IT to 5.0),
            "dell'" to listOf(IDX_IT to 6.0),
            "all'" to listOf(IDX_IT to 5.5),
            "nell'" to listOf(IDX_IT to 6.0),
            "sull'" to listOf(IDX_IT to 6.0),
            "dall'" to listOf(IDX_IT to 6.0),
        )

        private val RAW_FUNCTION_WORDS: Map<Int, List<String>> = mapOf(
            IDX_EN to listOf(
                "the", "and", "that", "have", "for", "not", "with", "you", "this", "but",
                "his", "from", "they", "say", "her", "she", "will", "would", "there", "their",
                "what", "about", "which", "when", "make", "can", "like", "time", "just", "know",
                "take", "into", "your", "some", "could", "them", "other", "than", "then", "now",
                "only", "come", "its", "over", "think", "also", "back", "after", "use", "two",
                "how", "our", "work", "first", "well", "way", "even", "new", "want", "because",
                "any", "these", "give", "day", "most", "should", "need", "please", "thank",
                "thanks", "hello", "are", "was", "were", "been", "has", "had", "does", "did",
                "meeting", "today", "tomorrow", "minutes",
            ),
            IDX_ES to listOf(
                "que", "los", "las", "del", "por", "para", "con", "una", "como", "pero",
                "más", "mas", "este", "esta", "estos", "estas", "todo", "todos", "toda",
                "también", "muy", "sin", "sobre", "entre", "cuando", "donde", "desde", "hasta",
                "porque", "hola", "gracias", "buenos", "buenas", "días", "mañana", "hoy",
                "ahora", "aquí", "entonces", "siempre", "nunca", "puede", "puedo", "tengo",
                "tiene", "estoy", "está", "están", "son", "hay", "hacer", "tiempo", "año",
                "años", "uno", "dos", "tres", "algo", "nada", "quién", "quien", "qué",
                "nosotros", "ellos", "ellas", "usted", "ustedes", "eso", "esto", "bien",
                "antes", "después", "durante", "hacia", "según", "necesito", "vamos",
            ),
            IDX_FR to listOf(
                "les", "des", "une", "dans", "pour", "pas", "que", "qui", "sur", "avec",
                "est", "sont", "nous", "vous", "mais", "tout", "tous", "elle", "elles", "ils",
                "plus", "très", "bien", "aussi", "comme", "être", "avoir", "faire", "fait",
                "peut", "peux", "veux", "dois", "suis", "sommes", "êtes", "avait", "était",
                "bonjour", "merci", "demain", "maintenant", "toujours", "jamais", "encore",
                "alors", "donc", "depuis", "avant", "après", "entre", "sans", "sous", "chez",
                "notre", "votre", "leur", "leurs", "cette", "ces", "celui", "celle", "ceux",
                "où", "quand", "comment", "pourquoi", "parce", "beaucoup", "peu", "ici",
                "deux", "trois", "quatre", "cinq", "réunion", "rapport",
            ),
            IDX_DE to listOf(
                "der", "die", "das", "und", "den", "dem", "des", "ein", "eine", "einen",
                "einem", "einer", "nicht", "ist", "sind", "war", "waren", "wird", "werden",
                "mit", "auf", "für", "von", "aus", "bei", "nach", "vor", "über", "unter",
                "durch", "gegen", "ohne", "ich", "wir", "sie", "ihr", "uns", "euch", "mein",
                "dein", "sein", "auch", "aber", "oder", "wenn", "weil", "dass", "noch",
                "schon", "sehr", "mehr", "immer", "wieder", "heute", "morgen", "gestern",
                "jetzt", "hier", "dort", "hallo", "danke", "bitte", "haben", "habe", "hat",
                "kann", "können", "muss", "müssen", "soll", "wollen", "dieser", "diese",
                "dieses", "alle", "alles", "zwei", "drei", "vier", "fünf", "uhr",
            ),
            IDX_IT to listOf(
                "che", "non", "per", "con", "una", "sono", "della", "delle", "dello", "degli",
                "dei", "nel", "nella", "nelle", "nello", "negli", "sul", "sulla", "dal", "dalla",
                "alla", "alle", "allo", "agli", "anche", "come", "tutto", "tutti", "tutta",
                "tutte", "questo", "questa", "questi", "queste", "quello", "quella", "molto",
                "più", "meno", "bene", "male", "ciao", "grazie", "prego", "buongiorno",
                "oggi", "domani", "ieri", "adesso", "ora", "sempre", "mai", "ancora", "dopo",
                "prima", "senza", "verso", "tra", "fra", "perché", "quando", "dove", "chi",
                "cosa", "essere", "avere", "fare", "fatto", "può", "posso", "voglio", "devo",
                "dobbiamo", "abbiamo", "siamo", "stato", "stata", "due", "tre", "quattro",
            ),
            IDX_PT to listOf(
                "que", "não", "nao", "para", "com", "uma", "por", "mais", "como", "mas",
                "foi", "são", "sao", "está", "estao", "estão", "você", "voce", "vocês",
                "também", "tambem", "isso", "isto", "esse", "essa", "este", "esta", "muito",
                "muita", "muitos", "tudo", "todos", "todas", "pode", "posso", "quero", "tenho",
                "tem", "temos", "fazer", "feito", "aqui", "agora", "hoje", "amanhã", "ontem",
                "sempre", "nunca", "ainda", "depois", "antes", "entre", "sobre", "sem", "até",
                "ate", "pelo", "pela", "pelos", "pelas", "dos", "das", "nos", "nas", "num",
                "numa", "olá", "ola", "obrigado", "obrigada", "bom", "boa", "dia", "tarde",
                "noite", "precisamos", "vamos", "porque", "quando", "onde", "quem", "qual",
                "dois", "duas", "três", "quatro", "cinco",
            ),
            IDX_PL to listOf(
                "nie", "się", "sie", "jest", "że", "ze", "jak", "tak", "ale", "czy",
                "dla", "bez", "pod", "nad", "przed", "przez", "przy", "oraz", "albo", "więc",
                "wiec", "już", "juz", "jeszcze", "tylko", "bardzo", "może", "moze", "można",
                "trzeba", "musimy", "mamy", "mam", "być", "byc", "był", "była", "było",
                "będzie", "bedzie", "są", "sa", "ten", "tej", "tego", "tym", "tych", "tam",
                "tutaj", "teraz", "dzisiaj", "dziś", "jutro", "wczoraj", "zawsze", "nigdy",
                "kiedy", "gdzie", "dlaczego", "ponieważ", "cześć", "dzień", "dobry",
                "dziękuję", "proszę", "który", "która", "które", "wszystko", "wszyscy",
                "jeden", "dwa", "trzy", "cztery", "pięć", "spotkanie", "raport",
            ),
            IDX_VI to listOf(
                "khong", "cua", "cho", "nhung", "nhu", "nay", "nguoi", "duoc", "trong",
                "mot", "nhieu", "chung", "toi", "ban", "anh", "chi", "cam", "xin", "chao",
                "hom", "ngay", "gio", "phut", "lam", "viec", "can", "phai", "biet", "thay",
            ),
        )

        private val RAW_NGRAMS: Map<Int, List<String>> = mapOf(
            IDX_EN to listOf(
                "_th", "the", "he_", "ing", "ng_", "tion", "and_", "_wh", "wh", "ight",
                "ould", "ough", "ght_", "sh", "_sh", "ck_", "ly_", "ed_", "er_", "you",
                "hat_", "ith_", "ver_", "all_", "for_", "ear", "eet", "ook", "ow_", "ay_",
            ),
            IDX_ES to listOf(
                "ción", "cion", "dad_", "ien", "ue_", "os_", "as_", "ado_", "ida_", "nte_",
                "aba_", "ía_", "ll", "rr", "qu", "gu", "ñ", "est", "par", "por_", "los_",
                "las_", "del_", "una_", "mos_", "ndo_", "ble_", "ero_", "era_", "mient",
            ),
            IDX_FR to listOf(
                "eau", "eaux", "aux_", "eux_", "oux_", "our_", "oir_", "ion_", "ment",
                "ent_", "ais_", "ait_", "aient", "ons_", "ez_", "les_", "des_", "une_",
                "dan", "pou", "que_", "qui_", "est_", "che", "cha", "cho", "hui", "ous_",
                "tre_", "eur_", "ique", "tion",
            ),
            IDX_DE to listOf(
                "sch", "ich", "ch_", "cht", "ung", "ung_", "ein", "und_", "der_", "die_",
                "das_", "den_", "dem_", "eit_", "keit", "heit", "lich", "isch", "tz",
                "ck", "pf", "sp", "st_", "gen_", "ten_", "ren_", "nen_", "ben_", "ver",
                "auf_", "aus_", "mit_", "für_", "über", "zwei",
            ),
            IDX_IT to listOf(
                "gli", "gn", "chi", "che_", "zz", "zione", "zio", "tt", "ll", "ss", "pp",
                "cc", "gg", "bb", "dd", "ff", "mm", "nn", "rr", "ell", "all", "oll",
                "ato_", "ata_", "ati_", "ate_", "ito_", "uto_", "amo_", "iamo", "ono_",
                "anno", "ment", "ente", "per_", "con_", "del", "nel",
            ),
            IDX_PT to listOf(
                "ção", "ções", "cao", "nh", "lh", "ões", "ães", "ão_", "ao_", "em_",
                "um_", "uma_", "os_", "as_", "dos_", "das_", "nos_", "nas_", "que_",
                "para", "com_", "por_", "nte_", "ndo_", "ado_", "ada_", "ido_", "ida_",
                "mos_", "ram_", "ria_", "vel_", "ment", "dade", "inho", "inha",
            ),
            IDX_PL to listOf(
                "cz", "sz", "rz", "dz", "dź", "dż", "ch", "ść", "szcz", "prz", "trz",
                "krz", "brz", "grz", "wrz", "nie_", "się_", "jest", "ego_", "emu_",
                "ych_", "ymi_", "ów_", "ow_", "ać_", "ac_", "ić_", "ic_", "yć_", "yc_",
                "ek_", "ka_", "ki_", "ko_", "ku_", "ny_", "na_", "ne_", "no_", "ść_",
                "ość", "osc", "anie", "enie", "owie", "tw", "zw", "sw",
            ),
            IDX_VI to listOf(
                "ng_", "nh_", "ch_", "ph_", "th_", "tr_", "kh_", "gh_", "gi_", "qu_",
                "ngu", "nhu", "kho", "tru", "chu", "phu", "tho", "ngh", "ong_", "anh_",
                "inh_", "ung_", "ang_", "eng_", "iet", "uoc", "uoi", "uon",
            ),
        )

        private val WORD_WEIGHTS: Map<String, List<Pair<Int, Double>>> = buildIdfMap(RAW_FUNCTION_WORDS, baseWeight = 4.8)
        private val NGRAM_WEIGHTS: Map<String, List<Pair<Int, Double>>> = buildIdfMap(RAW_NGRAMS, baseWeight = 1.4)

        private fun buildIdfMap(
            source: Map<Int, List<String>>,
            baseWeight: Double,
        ): Map<String, List<Pair<Int, Double>>> {
            val postings = HashMap<String, MutableList<Int>>()
            for ((langIdx, items) in source) {
                for (item in items) {
                    val list = postings.getOrPut(item) { ArrayList(2) }
                    if (langIdx !in list) list.add(langIdx)
                }
            }
            val result = HashMap<String, List<Pair<Int, Double>>>(postings.size)
            for ((key, langs) in postings) {
                val w = baseWeight / langs.size.toDouble()
                result[key] = langs.map { it to w }
            }
            return result
        }
    }
}
