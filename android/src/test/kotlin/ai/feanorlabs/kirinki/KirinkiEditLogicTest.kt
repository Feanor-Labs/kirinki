package ai.feanorlabs.kirinki

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class KirinkiEditLogicTest {

    @Test
    fun testWordPieceEncodeWordsParity() {
        val tok = WordPieceTokenizer(
            mapOf(
                "um" to 10,
                "," to 11,
                "meet" to 12,
                "play" to 13,
                "##ing" to 14,
                "cafe" to 15,
            ),
        )
        val encoded = tok.encodeWords(listOf("Um,", "playing"), seqLen = 8)
        assertArrayEquals(
            intArrayOf(WordPieceTokenizer.CLS_ID, 10, 11, 13, 14, WordPieceTokenizer.SEP_ID, 0, 0),
            encoded.inputIds,
        )
        assertArrayEquals(intArrayOf(1, 1, 1, 1, 1, 1, 0, 0), encoded.attentionMask)
        assertArrayEquals(intArrayOf(1, 3), encoded.wordFirstPos)

        // NFD accent stripping: "Café" -> "cafe"
        val accentEncoded = tok.encodeWords(listOf("Café"), seqLen = 6)
        assertEquals(15, accentEncoded.inputIds[1])
        assertEquals(1, accentEncoded.wordFirstPos[0])
    }

    @Test
    fun testWordPieceTruncationAndUnk() {
        val tok = WordPieceTokenizer(mapOf("hi" to 5))
        val encoded = tok.encodeWords(listOf("hi", "unknownword", "hi"), seqLen = 4)
        // maxSubwords = 2 -> only "hi" (5) and "unknownword" ([UNK]=100) fit; 3rd word gets -1
        assertArrayEquals(
            intArrayOf(WordPieceTokenizer.CLS_ID, 5, WordPieceTokenizer.UNK_ID, WordPieceTokenizer.SEP_ID),
            encoded.inputIds,
        )
        assertArrayEquals(intArrayOf(1, 2, -1), encoded.wordFirstPos)
    }

    @Test
    fun testDecodeAndApplyLabelsParity() {
        assertEquals(EditLabel("delete", ""), KirinkiEditLogic.decodeLabel(KirinkiEditLogic.LABEL_DELETE))
        assertEquals(EditLabel("as_is", "orig"), KirinkiEditLogic.decodeLabel(KirinkiEditLogic.LABEL_KEEP_IDENTITY))
        assertEquals(EditLabel("cap", "orig"), KirinkiEditLogic.decodeLabel(6))
        assertEquals(EditLabel("lower", "orig"), KirinkiEditLogic.decodeLabel(11))
        assertEquals(EditLabel("delete", ""), KirinkiEditLogic.decodeLabel(99))

        // Matches Swift KirinkiTests + Python test_edit_14m
        assertEquals(
            "Meet us now.",
            KirinkiEditLogic.applyLabels(listOf("Um,", "meet", "us", "now"), intArrayOf(0, 6, 1, 4)),
        )
        // "lower" preserves "I", "I'm", and all-caps acronyms like "API"
        assertEquals(
            "Meet API I I'm here.",
            KirinkiEditLogic.applyLabels(
                listOf("Um,", "meet", "API", "I", "I'm", "Here"),
                intArrayOf(0, 6, 11, 11, 11, 14),
            ),
        )
    }

    @Test
    fun testRetentionGuardAndRepairChunking() {
        val longRaw = "This is a sufficiently long dictation utterance with more than sixty alphanumeric characters total."
        assertTrue(KirinkiEditLogic.acceptsCleanup(longRaw, longRaw))
        assertFalse(KirinkiEditLogic.acceptsCleanup("Short.", longRaw))
        // Short utterance (<60 alnum) is always accepted
        assertTrue(KirinkiEditLogic.acceptsCleanup("Yes.", "Um, uh, yes."))

        val filler = "This is a clean background sentence with eight words. ".repeat(14).trim()
        val text = "$filler The rate cutoff is january twenty third. Sorry, january twenty ninth. $filler"
        val chunks = KirinkiEditLogic.chunkWords(text.split(Regex("\\s+")), maxChunkWords = 110)
        assertTrue("Expected at least 2 chunks, got ${chunks.size}", chunks.size >= 2)
        assertTrue(
            "Repair sentence must stay attached to preceding sentence",
            chunks.any { it.joinToString(" ").contains("twenty third. Sorry, january twenty ninth.") },
        )
    }

    @Test
    fun testSelectLabelsWithDeleteThresholdGating() {
        val seqLen = 4
        val logits = FloatArray(seqLen * KirinkiEditLogic.NUM_LABELS) { -10.0f }

        // Position 1: DELETE prob ~ 0.55 (< 0.65 threshold), class 6 (cap, orig) prob ~ 0.45 -> must fallback to 6
        logits[1 * 16 + 0] = 0.2f
        logits[1 * 16 + 6] = 0.0f

        // Position 2: DELETE prob ~ 0.90 (>= 0.65 threshold) -> stays DELETE (0)
        logits[2 * 16 + 0] = 2.2f
        logits[2 * 16 + 1] = 0.0f

        val preds = KirinkiEditLogic.selectLabelsFromLogits(
            logits = logits,
            wordFirstPos = intArrayOf(1, 2, -1),
            seqLen = seqLen,
            deleteThreshold = 0.65,
        )
        assertArrayEquals(intArrayOf(6, 0, KirinkiEditLogic.LABEL_KEEP_IDENTITY), preds)
    }
}
