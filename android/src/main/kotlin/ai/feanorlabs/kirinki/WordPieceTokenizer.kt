package ai.feanorlabs.kirinki

import java.io.File
import java.text.Normalizer
import java.util.Locale
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Result of encoding words into fixed-length WordPiece tensors for Kirinki-Edit-14M.
 */
data class EncodedWordPiece(
    val inputIds: IntArray,
    val attentionMask: IntArray,
    val wordFirstPos: IntArray,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is EncodedWordPiece) return false
        return inputIds.contentEquals(other.inputIds) &&
            attentionMask.contentEquals(other.attentionMask) &&
            wordFirstPos.contentEquals(other.wordFirstPos)
    }

    override fun hashCode(): Int {
        var r = inputIds.contentHashCode()
        r = 31 * r + attentionMask.contentHashCode()
        r = 31 * r + wordFirstPos.contentHashCode()
        return r
    }
}

/**
 * Minimal uncased BERT / ELECTRA WordPiece tokenizer matching `ElectraTokenizerFast`,
 * `KirinkiEditTagger.swift`, and `public_repo/python/kirinki/edit_14m.py`.
 */
class WordPieceTokenizer(
    private val vocab: Map<String, Int>,
) {
    constructor(vocabFile: File) : this(loadVocabFile(vocabFile))

    private fun tokenizeSubtoken(token: String): List<Int> {
        if (token.isEmpty()) return emptyList()
        if (token.length > 100) return listOf(UNK_ID)
        val out = ArrayList<Int>(4)
        var start = 0
        val n = token.length
        while (start < n) {
            var end = n
            var matched: Int? = null
            while (start < end) {
                val sub = token.substring(start, end)
                val cand = if (start > 0) "##$sub" else sub
                val id = vocab[cand]
                if (id != null) {
                    matched = id
                    break
                }
                end -= 1
            }
            if (matched == null) return listOf(UNK_ID)
            out.add(matched)
            start = end
        }
        return out
    }

    fun encodeWords(words: List<String>, seqLen: Int = DEFAULT_SEQ_LEN): EncodedWordPiece {
        val maxSubwords = max(0, seqLen - 2)
        val subwords = ArrayList<Int>(min(words.size * 2, maxSubwords))
        val wordFirstPos = IntArray(words.size) { -1 }
        var stop = false

        for (wid in words.indices) {
            for (basic in basicTokenize(words[wid])) {
                for (pid in tokenizeSubtoken(basic)) {
                    if (subwords.size >= maxSubwords) {
                        stop = true
                        break
                    }
                    val pos = 1 + subwords.size
                    if (wordFirstPos[wid] == -1) {
                        wordFirstPos[wid] = pos
                    }
                    subwords.add(pid)
                }
                if (stop) break
            }
            if (stop) break
        }

        val inputIds = IntArray(seqLen) { PAD_ID }
        val attnMask = IntArray(seqLen)
        inputIds[0] = CLS_ID
        attnMask[0] = 1
        for (i in subwords.indices) {
            inputIds[i + 1] = subwords[i]
            attnMask[i + 1] = 1
        }
        val sepPos = 1 + subwords.size
        if (sepPos < seqLen) {
            inputIds[sepPos] = SEP_ID
            attnMask[sepPos] = 1
        }
        return EncodedWordPiece(inputIds, attnMask, wordFirstPos)
    }

    companion object {
        const val PAD_ID: Int = 0
        const val UNK_ID: Int = 100
        const val CLS_ID: Int = 101
        const val SEP_ID: Int = 102
        const val DEFAULT_SEQ_LEN: Int = 192

        private fun loadVocabFile(file: File): Map<String, Int> {
            val map = HashMap<String, Int>(32768)
            var idx = 0
            file.useLines(Charsets.UTF_8) { lines ->
                for (line in lines) {
                    val clean = line.trimEnd('\r', '\n')
                    if (clean.isNotEmpty()) {
                        map[clean] = idx
                    }
                    idx += 1
                }
            }
            return map
        }

        private fun isBertPunct(cp: Int): Boolean {
            if (cp in 33..47 || cp in 58..64 || cp in 91..96 || cp in 123..126) {
                return true
            }
            return OverlapStitcher.isUnicodePunctuation(cp)
        }

        @JvmStatic
        fun basicTokenize(word: String): List<String> {
            val decomposed = Normalizer.normalize(word.lowercase(Locale.ROOT), Normalizer.Form.NFD)
            val tokens = ArrayList<String>(4)
            val buf = StringBuilder()
            var i = 0
            while (i < decomposed.length) {
                val cp = decomposed.codePointAt(i)
                i += Character.charCount(cp)
                val cat = Character.getType(cp)
                if (cat == Character.NON_SPACING_MARK.toInt()) continue
                val isControl = cat == Character.CONTROL.toInt() ||
                    cat == Character.FORMAT.toInt() ||
                    cat == Character.SURROGATE.toInt() ||
                    cat == Character.PRIVATE_USE.toInt() ||
                    cat == Character.UNASSIGNED.toInt()
                if (cp == 0 || cp == 0xFFFD || isControl || Character.isWhitespace(cp)) {
                    if (buf.isNotEmpty()) {
                        tokens.add(buf.toString())
                        buf.setLength(0)
                    }
                    continue
                }
                if (isBertPunct(cp)) {
                    if (buf.isNotEmpty()) {
                        tokens.add(buf.toString())
                        buf.setLength(0)
                    }
                    tokens.add(String(Character.toChars(cp)))
                } else {
                    buf.appendCodePoint(cp)
                }
            }
            if (buf.isNotEmpty()) {
                tokens.add(buf.toString())
            }
            return tokens
        }
    }
}

/**
 * Decoded 16-class edit action for a single stage-1 ASR word.
 */
data class EditLabel(
    val caseMode: String,
    val punctMode: String,
)

/**
 * Pure-Kotlin 16-class word-edit label decoding, application, repair-preserving chunking,
 * retention guard, and thresholded softmax selection for Kirinki-Edit-14M.
 *
 * 1:1 parity with `KirinkiEditTagger.swift` and `public_repo/python/kirinki/edit_14m.py`.
 */
object KirinkiEditLogic {
    const val LABEL_DELETE: Int = 0
    const val LABEL_KEEP_IDENTITY: Int = 1
    const val NUM_LABELS: Int = 16
    const val DEFAULT_DELETE_THRESHOLD: Float = 0.65f

    private val CASE_MODES = arrayOf("as_is", "cap", "lower")
    private val PUNCT_MODES = arrayOf("orig", "", ",", ".", "?")

    private val REPAIR_START_RE = Regex(
        "^(?:sorry|actually|wait|no|i\\s+mean|well|make\\s+that|scratch\\s+that|never\\s+mind|rather|oops)\\b",
        RegexOption.IGNORE_CASE,
    )

    @JvmStatic
    fun decodeLabel(label: Int): EditLabel {
        if (label <= LABEL_DELETE || label >= NUM_LABELS) {
            return EditLabel("delete", "")
        }
        val idx = label - 1
        return EditLabel(CASE_MODES[idx / 5], PUNCT_MODES[idx % 5])
    }

    @JvmStatic
    fun applyLabels(words: List<String>, labels: IntArray): String {
        val n = min(words.size, labels.size)
        val out = ArrayList<String>(n)
        for (i in 0 until n) {
            val word = words[i]
            val (caseMode, punctMode) = decodeLabel(labels[i])
            if (caseMode == "delete") continue
            val last = word.lastOrNull()
            val core: String
            val origPunct: String
            if (last != null && (last == ',' || last == '.' || last == '?' || last == '!')) {
                core = word.substring(0, word.length - 1)
                origPunct = last.toString()
            } else {
                core = word
                origPunct = ""
            }
            if (core.isEmpty()) continue
            val newCore = when (caseMode) {
                "cap" -> core.substring(0, 1).uppercase(Locale.ROOT) + core.substring(1)
                "lower" -> {
                    val isUpperAcronym = core.length >= 2 && core == core.uppercase(Locale.ROOT) &&
                        core.any { it.isLetter() }
                    if (core == "I" || core.startsWith("I'") || isUpperAcronym) {
                        core
                    } else {
                        core.substring(0, 1).lowercase(Locale.ROOT) + core.substring(1)
                    }
                }
                else -> core
            }
            val newPunct = if (punctMode == "orig") origPunct else punctMode
            out.add(newCore + newPunct)
        }
        return out.joinToString(" ")
    }

    /**
     * Splits long word sequences into `<= maxChunkWords` chunks while keeping self-correction
     * sentences (`"Sorry, ..."`, `"Actually, ..."`, `"Wait, ..."`) attached to the preceding
     * sentence whenever within `maxChunkWords + 25` words.
     */
    @JvmStatic
    @JvmOverloads
    fun chunkWords(words: List<String>, maxChunkWords: Int = 110): List<List<String>> {
        if (words.size <= maxChunkWords) return listOf(words.toList())
        val sentences = ArrayList<MutableList<String>>()
        var cur = ArrayList<String>()
        for (w in words) {
            cur.add(w)
            val last = w.lastOrNull()
            if (last != null && (last == '.' || last == '?' || last == '!')) {
                sentences.add(cur)
                cur = ArrayList()
            }
        }
        if (cur.isNotEmpty()) sentences.add(cur)

        val merged = ArrayList<MutableList<String>>()
        for (s in sentences) {
            val head = s.take(2).joinToString(" ").trimEnd(',', '.', '?', '!')
            if (merged.isNotEmpty() &&
                REPAIR_START_RE.containsMatchIn(head) &&
                merged.last().size + s.size <= maxChunkWords + 25
            ) {
                merged.last().addAll(s)
            } else {
                merged.add(s.toMutableList())
            }
        }

        val chunks = ArrayList<MutableList<String>>()
        var buf = ArrayList<String>()
        for (s in merged) {
            if (buf.isNotEmpty() && buf.size + s.size > maxChunkWords) {
                chunks.add(buf)
                buf = ArrayList(s)
            } else {
                buf.addAll(s)
            }
        }
        if (buf.isNotEmpty()) chunks.add(buf)

        val finalChunks = ArrayList<List<String>>()
        for (ch in chunks) {
            if (ch.size <= maxChunkWords + 25) {
                finalChunks.add(ch)
            } else {
                var i = 0
                while (i < ch.size) {
                    finalChunks.add(ch.subList(i, min(i + maxChunkWords, ch.size)).toList())
                    i += maxChunkWords
                }
            }
        }
        return finalChunks
    }

    /**
     * Retention guard: rejects over-aggressive cleanup that deletes more than `1 - minRetainedShare`
     * of alphanumeric characters on utterances with >= 60 alphanumeric characters.
     */
    @JvmStatic
    @JvmOverloads
    fun acceptsCleanup(cleaned: String, raw: String, minRetainedShare: Double = 0.50): Boolean {
        val rawCount = countAlnum(raw)
        if (rawCount < 60) return true
        val cleanCount = countAlnum(cleaned)
        return cleanCount.toDouble() >= rawCount.toDouble() * minRetainedShare
    }

    private fun countAlnum(s: String): Int {
        var count = 0
        var i = 0
        while (i < s.length) {
            val cp = s.codePointAt(i)
            i += Character.charCount(cp)
            if (Character.isLetterOrDigit(cp)) count += 1
        }
        return count
    }

    /**
     * Converts flat `[seqLen * NUM_LABELS]` logits into per-word edit labels with
     * `deleteThreshold` gating (matching Swift and Python float64 softmax logic).
     */
    @JvmStatic
    @JvmOverloads
    fun selectLabelsFromLogits(
        logits: FloatArray,
        wordFirstPos: IntArray,
        seqLen: Int,
        deleteThreshold: Double = DEFAULT_DELETE_THRESHOLD.toDouble(),
    ): IntArray {
        val preds = IntArray(wordFirstPos.size)
        val probs = DoubleArray(NUM_LABELS)
        for (w in wordFirstPos.indices) {
            val pos = wordFirstPos[w]
            if (pos < 0 || pos >= seqLen) {
                preds[w] = LABEL_KEEP_IDENTITY
                continue
            }
            val base = pos * NUM_LABELS
            var maxVal = Double.NEGATIVE_INFINITY
            for (c in 0 until NUM_LABELS) {
                val v = logits[base + c].toDouble()
                probs[c] = v
                if (v > maxVal) maxVal = v
            }
            var sumExp = 0.0
            for (c in 0 until NUM_LABELS) {
                val e = exp(probs[c] - maxVal)
                probs[c] = e
                sumExp += e
            }
            var bestIdx = 0
            var bestProb = -1.0
            for (c in 0 until NUM_LABELS) {
                val p = probs[c] / sumExp
                if (p > bestProb) {
                    bestProb = p
                    bestIdx = c
                }
            }
            if (bestIdx == LABEL_DELETE && (probs[0] / sumExp) < deleteThreshold) {
                var keepBest = 1
                var keepProb = -1.0
                for (c in 1 until NUM_LABELS) {
                    val p = probs[c] / sumExp
                    if (p > keepProb) {
                        keepProb = p
                        keepBest = c
                    }
                }
                bestIdx = keepBest
            }
            preds[w] = bestIdx
        }
        return preds
    }
}
