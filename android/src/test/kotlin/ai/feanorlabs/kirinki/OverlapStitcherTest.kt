package ai.feanorlabs.kirinki

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OverlapStitcherTest {

    @Test
    fun testLatinRomanceAndCjkParityWithSwiftAndPython() {
        assertEquals(
            "The meeting starts at ten thirty in conference room B",
            OverlapStitcher.merge(
                accumulated = "The meeting starts at ten thirty",
                next = "ten thirty in conference room B",
            ),
        )
        assertEquals(
            "L'université d'Uppsala a publié un rapport",
            OverlapStitcher.merge(
                accumulated = "L'université d'Uppsala",
                next = "Uppsala a publié un rapport",
                languageHint = "fr",
            ),
        )
        assertEquals(
            "今天天气非常好我们去公园散步吧",
            OverlapStitcher.merge(
                accumulated = "今天天气非常好我们去公园",
                next = "常好我们去公园散步吧",
                languageHint = "zh",
            ),
        )
    }

    @Test
    fun testWordOverlapEdgeCases() {
        // Tail-drop + multi-word anchor
        assertEquals(
            "We need to deploy the release candidate today",
            OverlapStitcher.mergeWords(
                "We need to deploy the release cut",
                "the release candidate today",
            ),
        )
        // Single-word match requires length >= 3 and 0 drops
        assertEquals(
            "Check the calendar tomorrow",
            OverlapStitcher.mergeWords("Check the calendar", "calendar tomorrow"),
        )
        assertEquals(
            "Go to to bed",
            OverlapStitcher.mergeWords("Go to", "to bed"),
        )
        // Punctuation and case ignored in anchor matching
        assertEquals(
            "Hello, world. welcome back!",
            OverlapStitcher.mergeWords("Hello, world.", "world welcome back!"),
        )
        // Empty sides
        assertEquals("only next", OverlapStitcher.merge("", "only next"))
        assertEquals("only acc", OverlapStitcher.merge("only acc", ""))
    }

    @Test
    fun testCjkFuzzyMismatchAndJapanese() {
        // 6+ char overlap tolerates 1 character mismatch
        assertEquals(
            "今日は天気がとても良いので公園を散歩しましょう",
            OverlapStitcher.merge(
                accumulated = "今日は天気がとても良いので公園",
                next = "気がとても善いので公園を散歩しましょう",
                languageHint = "ja",
            ),
        )
        assertTrue(OverlapStitcher.isCjkText("今日は晴れです"))
        assertTrue(OverlapStitcher.isCjkText("Hello", languageHint = "zh"))
        assertFalse(OverlapStitcher.isCjkText("Hello world"))
    }

    @Test
    fun testSliceChunksParity() {
        // 10 s audio @ 16 kHz with 5 s window and 1 s overlap (4 s stride) -> 3 chunks
        val chunks10s = OverlapStitcher.sliceChunks(
            samples = FloatArray(16_000 * 10),
            windowSeconds = 5.0,
            overlapSeconds = 1.0,
        )
        assertEquals(3, chunks10s.size)
        assertEquals(80_000, chunks10s[0].size)
        assertEquals(80_000, chunks10s[1].size)
        assertEquals(32_000, chunks10s[2].size)

        // Short audio <= window -> single chunk without copy overhead
        val shortSamples = FloatArray(16_000 * 3)
        val chunksShort = OverlapStitcher.sliceChunks(shortSamples, windowSeconds = 5.0, overlapSeconds = 1.0)
        assertEquals(1, chunksShort.size)
        assertEquals(48_000, chunksShort[0].size)

        // Tail shorter than 0.35 s is dropped
        val tinyTail = FloatArray(16_000 * 5 + 1_600) // 5.1 s: chunk 0 covers [0..5s], next start=4s -> remaining 1.1s >= 0.35s
        val chunks51 = OverlapStitcher.sliceChunks(tinyTail, windowSeconds = 5.0, overlapSeconds = 1.0)
        assertEquals(2, chunks51.size)
    }
}
