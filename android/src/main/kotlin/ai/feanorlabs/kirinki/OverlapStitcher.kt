package ai.feanorlabs.kirinki

import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Script-aware overlap stitcher and audio chunker for long-form chunked transcription
 * (`5 s` keyboard / `15 s` main app).
 *
 * 1:1 port of `public_repo/Sources/Kirinki/OverlapStitcher.swift` and `global_coreml.py`.
 * Uses character-level fuzzy overlap matching for CJK scripts (`zh`, `ja`) and word-level
 * anchor matching with Romance elision normalization (`d'`, `l'`, `qu'`) for alphabetic scripts.
 */
object OverlapStitcher {
    val CJK_LANGUAGES: Set<String> = setOf("zh", "ja")

    private val WHITESPACE_RE = Regex("\\s+")

    @JvmStatic
    fun isCjkCodePoint(cp: Int): Boolean {
        return cp in 0x4E00..0x9FFF ||
            cp in 0x3400..0x4DBF ||
            cp in 0x3040..0x30FF ||
            cp in 0xF900..0xFAFF
    }

    internal fun isUnicodePunctuation(cp: Int): Boolean {
        return when (Character.getType(cp)) {
            Character.CONNECTOR_PUNCTUATION.toInt(),
            Character.DASH_PUNCTUATION.toInt(),
            Character.START_PUNCTUATION.toInt(),
            Character.END_PUNCTUATION.toInt(),
            Character.INITIAL_QUOTE_PUNCTUATION.toInt(),
            Character.FINAL_QUOTE_PUNCTUATION.toInt(),
            Character.OTHER_PUNCTUATION.toInt(),
            -> true
            else -> false
        }
    }

    internal fun isUnicodeSymbol(cp: Int): Boolean {
        return when (Character.getType(cp)) {
            Character.MATH_SYMBOL.toInt(),
            Character.CURRENCY_SYMBOL.toInt(),
            Character.MODIFIER_SYMBOL.toInt(),
            Character.OTHER_SYMBOL.toInt(),
            -> true
            else -> false
        }
    }

    @JvmStatic
    @JvmOverloads
    fun isCjkText(text: String, languageHint: String? = null): Boolean {
        if (languageHint != null && languageHint.lowercase(Locale.ROOT) in CJK_LANGUAGES) {
            return true
        }
        var total = 0
        var cjk = 0
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            i += Character.charCount(cp)
            if (Character.isWhitespace(cp) || isUnicodePunctuation(cp)) continue
            total += 1
            if (isCjkCodePoint(cp)) cjk += 1
        }
        return total > 0 && (cjk * 4 >= total)
    }

    internal fun normWord(word: String): String {
        val lower = word.lowercase(Locale.ROOT)
        val cps = toCodePoints(lower)
        var start = 0
        var end = cps.size
        while (start < end && (isUnicodePunctuation(cps[start]) || isUnicodeSymbol(cps[start]))) {
            start += 1
        }
        while (end > start && (isUnicodePunctuation(cps[end - 1]) || isUnicodeSymbol(cps[end - 1]))) {
            end -= 1
        }
        var t = if (start == 0 && end == cps.size) lower else String(cps, start, end - start)
        val apoIdx = t.indexOfFirst { it == '\'' || it == '\u2019' }
        if (apoIdx in 1..2 && apoIdx + 1 < t.length) {
            t = t.substring(apoIdx + 1)
        }
        return t
    }

    private fun isCjkNormIgnore(cp: Int): Boolean {
        return Character.isWhitespace(cp) || isUnicodePunctuation(cp) || isUnicodeSymbol(cp)
    }

    private fun toCodePoints(s: String): IntArray {
        val count = s.codePointCount(0, s.length)
        val out = IntArray(count)
        var offset = 0
        for (idx in 0 until count) {
            val cp = s.codePointAt(offset)
            out[idx] = cp
            offset += Character.charCount(cp)
        }
        return out
    }

    private data class NormChar(val cp: Int, val origIdx: Int)

    @JvmStatic
    fun mergeCjk(accumulated: String, next: String): String {
        val a = accumulated.trim()
        val b = next.trim()
        if (a.isEmpty()) return b
        if (b.isEmpty()) return a

        val aCps = toCodePoints(a)
        val bCps = toCodePoints(b)
        val aNorm = ArrayList<NormChar>(aCps.size)
        for (i in aCps.indices) {
            val cp = aCps[i]
            if (!isCjkNormIgnore(cp)) {
                aNorm.add(NormChar(Character.toLowerCase(cp), i))
            }
        }
        val bNorm = ArrayList<NormChar>(bCps.size)
        for (i in bCps.indices) {
            val cp = bCps[i]
            if (!isCjkNormIgnore(cp)) {
                bNorm.add(NormChar(Character.toLowerCase(cp), i))
            }
        }

        val na = aNorm.size
        val nb = bNorm.size
        if (na == 0) return b
        if (nb == 0) return a

        var bestScore = -1
        var bestTDrop = 0
        var bestHDrop = 0
        var bestK = 0

        val maxTDrop = min(3, na)
        val maxHDrop = min(3, nb)
        for (tDrop in 0..maxTDrop) {
            val aAvail = na - tDrop
            if (aAvail < 2) continue
            for (hDrop in 0..maxHDrop) {
                val bAvail = nb - hDrop
                if (bAvail < 2) continue
                val maxK = min(20, min(aAvail, bAvail))
                for (k in maxK downTo 2) {
                    var mismatches = 0
                    val maxAllowed = if (k >= 6) 1 else 0
                    for (j in 0 until k) {
                        if (aNorm[aAvail - k + j].cp != bNorm[hDrop + j].cp) {
                            mismatches += 1
                            if (mismatches > maxAllowed) break
                        }
                    }
                    if (mismatches <= maxAllowed) {
                        if (k == 2 && (tDrop + hDrop) > 2) continue
                        val score = k * 10 - (tDrop + hDrop) * 2 - mismatches * 6
                        if (score > bestScore) {
                            bestScore = score
                            bestTDrop = tDrop
                            bestHDrop = hDrop
                            bestK = k
                        }
                        break
                    }
                }
            }
        }

        if (bestScore > 0 && bestK >= 2) {
            val aEndOrig = aNorm[na - bestTDrop - 1].origIdx
            val prefix = String(aCps, 0, aEndOrig + 1)
            val bNextNormIdx = bestHDrop + bestK
            if (bNextNormIdx >= nb) return prefix
            val bStartOrig = bNorm[bNextNormIdx].origIdx
            val suffix = String(bCps, bStartOrig, bCps.size - bStartOrig)
            return prefix + suffix
        }
        return a + b
    }

    @JvmStatic
    fun mergeWords(accumulated: String, next: String): String {
        val a = accumulated.trim()
        val b = next.trim()
        if (a.isEmpty()) return b
        if (b.isEmpty()) return a

        val aWords = WHITESPACE_RE.split(a).filter { it.isNotEmpty() }
        val bWords = WHITESPACE_RE.split(b).filter { it.isNotEmpty() }
        val aNorm = aWords.map(::normWord)
        val bNorm = bWords.map(::normWord)
        val na = aWords.size
        val nb = bWords.size

        var bestScore = -1
        var bestTDrop = 0
        var bestHDrop = 0
        var bestK = 0

        val maxTDrop = min(2, na)
        val maxHDrop = min(2, nb)
        for (tDrop in 0..maxTDrop) {
            val aAvail = na - tDrop
            if (aAvail < 1) continue
            for (hDrop in 0..maxHDrop) {
                val bAvail = nb - hDrop
                if (bAvail < 1) continue
                val maxK = min(12, min(aAvail, bAvail))
                for (k in maxK downTo 1) {
                    if (k == 1) {
                        if (tDrop != 0 || hDrop != 0) continue
                        if (aNorm[aAvail - 1].length < 3) continue
                    }
                    var matched = true
                    for (j in 0 until k) {
                        val aw = aNorm[aAvail - k + j]
                        if (aw.isEmpty() || aw != bNorm[hDrop + j]) {
                            matched = false
                            break
                        }
                    }
                    if (matched) {
                        val score = k * 10 - (tDrop + hDrop) * 2
                        if (score > bestScore) {
                            bestScore = score
                            bestTDrop = tDrop
                            bestHDrop = hDrop
                            bestK = k
                        }
                        break
                    }
                }
            }
        }

        if (bestScore > 0 && bestK >= 1) {
            val left = aWords.subList(0, na - bestTDrop)
            val rightStart = bestHDrop + bestK
            val right = if (rightStart < nb) bWords.subList(rightStart, nb) else emptyList()
            return buildList(left.size + right.size) {
                addAll(left)
                addAll(right)
            }.joinToString(" ")
        }
        return "$a $b"
    }

    @JvmStatic
    @JvmOverloads
    fun merge(accumulated: String, next: String, languageHint: String? = null): String {
        return if (isCjkText(accumulated + next, languageHint)) {
            mergeCjk(accumulated, next)
        } else {
            mergeWords(accumulated, next)
        }
    }

    /**
     * Slices 16 kHz mono PCM samples into overlapping windows matching Swift & Python SDKs.
     */
    @JvmStatic
    @JvmOverloads
    fun sliceChunks(
        samples: FloatArray,
        windowSeconds: Double,
        overlapSeconds: Double,
        sampleRate: Int = 16_000,
    ): List<FloatArray> {
        val winN = (windowSeconds * sampleRate).roundToInt()
        val strideN = max(1, ((windowSeconds - overlapSeconds) * sampleRate).roundToInt())
        if (samples.size <= winN) return listOf(samples)
        val out = ArrayList<FloatArray>()
        var start = 0
        val minTail = (0.35 * sampleRate).toInt()
        while (start < samples.size) {
            val end = min(samples.size, start + winN)
            out.add(samples.copyOfRange(start, end))
            if (end >= samples.size) break
            start += strideN
            if (samples.size - start < minTail) break
        }
        return out
    }
}
