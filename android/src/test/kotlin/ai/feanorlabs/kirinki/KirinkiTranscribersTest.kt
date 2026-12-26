package ai.feanorlabs.kirinki

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class KirinkiTranscribersTest {

    private class FakeBackend : KirinkiNativeBackend {
        val destroyedHandles = ArrayList<Long>()
        val chunkLanguagesSeen = ArrayList<String?>()
        var chunkIndex = 0
        var chunkTexts = listOf<String>()
        var lastEditThreshold: Float = -1f

        override fun version(): String = "1.0.0-test"
        override fun isaInfo(): String = "arm64-neon-fp16"
        override fun isaDetails(): KirinkiIsaInfo = KirinkiIsaInfo(3, 3, 3, 8, 4, "arm64-neon-fp16")

        override fun globalOpenPath(path: String, config: KirinkiRuntimeConfig): Long = 101L
        override fun globalOpenFd(fd: Int, offset: Long, length: Long, config: KirinkiRuntimeConfig): Long = 102L

        override fun globalTranscribeFloat(
            handle: Long,
            samples: FloatArray,
            languageCode: String?,
            modeWireValue: String,
            languageIdentifier: KirinkiLanguageIdentifier?,
            returnTokenIds: Boolean,
        ): NativeTranscriptionResult {
            return NativeTranscriptionResult(
                text = "Shipping v four point two today.",
                rawText = "Shipping v four point two today.",
                language = languageCode ?: "en",
                mode = modeWireValue,
                audioDurationSeconds = samples.size / 16_000.0,
                totalLatencyMs = 25.0,
                numChunks = 1,
            )
        }

        override fun globalTranscribePcm16(
            handle: Long,
            pcm16: ShortArray,
            languageCode: String?,
            modeWireValue: String,
            languageIdentifier: KirinkiLanguageIdentifier?,
            returnTokenIds: Boolean,
        ): NativeTranscriptionResult = globalTranscribeFloat(
            handle,
            KirinkiAudio.pcm16ToFloat(pcm16),
            languageCode,
            modeWireValue,
            languageIdentifier,
            returnTokenIds,
        )

        override fun globalTranscribeChunkFloat(
            handle: Long,
            samples: FloatArray,
            languageCode: String?,
            modeWireValue: String,
            force5sWindow: Boolean,
            returnTokenIds: Boolean,
        ): NativeTranscriptionResult {
            chunkLanguagesSeen.add(languageCode)
            val txt = chunkTexts.getOrElse(chunkIndex++) { "" }
            return NativeTranscriptionResult(
                text = txt,
                rawText = txt,
                language = languageCode ?: "auto",
                mode = modeWireValue,
                audioDurationSeconds = samples.size / 16_000.0,
                totalLatencyMs = 10.0,
                numChunks = 1,
                melMs = 1.0,
                encoderMs = 5.0,
                decoderMs = 4.0,
                tokenIds = intArrayOf(10, 20),
            )
        }

        override fun globalMemoryStats(handle: Long): KirinkiMemoryStats =
            KirinkiMemoryStats(135_000_000L, 15_500_000L, 18_000_000L)

        override fun globalDestroy(handle: Long) {
            destroyedHandles.add(handle)
        }

        override fun en110mOpenPath(path: String, config: KirinkiRuntimeConfig): Long = 201L
        override fun en110mOpenFd(fd: Int, offset: Long, length: Long, config: KirinkiRuntimeConfig): Long = 202L

        override fun en110mTranscribeFloat(
            handle: Long,
            samples: FloatArray,
            modeWireValue: String,
            applyItn: Boolean,
            deleteThreshold: Float,
            returnTokenIds: Boolean,
        ): NativeTranscriptionResult {
            lastEditThreshold = deleteThreshold
            val raw = "Um, meet me at seven fifteen pm."
            val cleaned = if (modeWireValue == "clean") "Meet me at seven fifteen pm." else raw
            val finalText = if (applyItn) OfflineItnFormatter.format(cleaned) else cleaned
            return NativeTranscriptionResult(
                text = finalText,
                rawText = raw,
                language = "en",
                mode = modeWireValue,
                audioDurationSeconds = samples.size / 16_000.0,
                totalLatencyMs = 12.0,
                numChunks = 1,
            )
        }

        override fun en110mTranscribePcm16(
            handle: Long,
            pcm16: ShortArray,
            modeWireValue: String,
            applyItn: Boolean,
            deleteThreshold: Float,
            returnTokenIds: Boolean,
        ): NativeTranscriptionResult = en110mTranscribeFloat(
            handle,
            KirinkiAudio.pcm16ToFloat(pcm16),
            modeWireValue,
            applyItn,
            deleteThreshold,
            returnTokenIds,
        )

        override fun en110mMemoryStats(handle: Long): KirinkiMemoryStats =
            KirinkiMemoryStats(74_000_000L, 8_000_000L, 9_500_000L)

        override fun en110mDestroy(handle: Long) {
            destroyedHandles.add(handle)
        }

        override fun editOpenPath(path: String, config: KirinkiRuntimeConfig): Long = 301L
        override fun editOpenFd(fd: Int, offset: Long, length: Long, config: KirinkiRuntimeConfig): Long = 302L

        override fun editRun(
            handle: Long,
            text: String,
            deleteThreshold: Float,
            applyItn: Boolean,
        ): NativeEditResult {
            lastEditThreshold = deleteThreshold
            val cleaned = text.replace(Regex("^Um,\\s*", RegexOption.IGNORE_CASE), "")
                .replaceFirstChar { it.uppercaseChar() }
            val out = if (applyItn) OfflineItnFormatter.format(cleaned) else cleaned
            return NativeEditResult(out, editMs = 1.1, itnMs = 0.05, numChunks = 1, guardReverted = false)
        }

        override fun editMemoryStats(handle: Long): KirinkiMemoryStats =
            KirinkiMemoryStats(6_900_000L, 512_000L, 640_000L)

        override fun editDestroy(handle: Long) {
            destroyedHandles.add(handle)
        }
    }

    @Test
    fun testGlobalPromptIdsEncoderFramesAndRepeatLoop() {
        assertArrayEquals(
            intArrayOf(13764, 7, 4, 5, 222, 21),
            KirinkiGlobalTranscriber.makePromptIds(null, TranscriptMode.CLEAN),
        )
        assertArrayEquals(
            intArrayOf(13764, 7, 4, 5, 221, 62),
            KirinkiGlobalTranscriber.makePromptIds(Core12Language.EN, TranscriptMode.VERBATIM),
        )
        assertEquals(63, KirinkiGlobalTranscriber.encoderFrames(501))
        assertEquals(188, KirinkiGlobalTranscriber.encoderFrames(1501))
        assertFalse(KirinkiGlobalTranscriber.detectRepeatLoop(intArrayOf(1, 2, 3, 4, 5, 6)))
        val looping = IntArray(20) { i -> 42 + (i % 4) }
        assertTrue(KirinkiGlobalTranscriber.detectRepeatLoop(looping))
    }

    @Test
    fun testGlobalKeyboard5sChunk1LanguageLockAndStitching() {
        val backend = FakeBackend().apply {
            chunkTexts = listOf(
                "Bonjour, nous devons préparer le rapport de l'université d'Uppsala",
                "Uppsala a publié un rapport cette semaine.",
            )
        }
        val transcriber = KirinkiGlobalTranscriber(
            handle = 101L,
            config = KirinkiRuntimeConfig.keyboardResident5s(),
            languageIdentifier = Core12LanguageIdentifier(),
            backend = backend,
        )

        // 8 s audio in 5 s keyboard profile -> 2 chunks; Chunk 1 auto-detects FR and locks Chunk 2 to "fr"
        val res = transcriber.transcribeChunked(FloatArray(16_000 * 8), language = null, mode = TranscriptMode.CLEAN)
        assertEquals(2, res.numChunks)
        assertEquals("fr", res.language)
        assertEquals(listOf(null, "fr"), backend.chunkLanguagesSeen)
        assertEquals(
            "Bonjour, nous devons préparer le rapport de l'université d'Uppsala a publié un rapport cette semaine.",
            res.text,
        )
        assertEquals(15_500_000L, transcriber.memoryStats().dirtyBytes)

        // Close is idempotent; subsequent calls fail fast
        transcriber.close()
        transcriber.close()
        assertEquals(listOf(101L), backend.destroyedHandles)
        assertTrue(transcriber.isClosed)
        try {
            transcriber.transcribe(FloatArray(1600))
            fail("Expected closed transcriber to throw IllegalStateException")
        } catch (_: IllegalStateException) {
            // expected
        }
    }

    @Test
    fun testGlobalOptionalItnAndEmptyAudio() {
        val backend = FakeBackend()
        val transcriber = KirinkiGlobalTranscriber(
            handle = 101L,
            config = KirinkiRuntimeConfig.mainApp(),
            languageIdentifier = Core12LanguageIdentifier(),
            backend = backend,
        )
        val empty = transcriber.transcribe(FloatArray(0))
        assertEquals("", empty.text)
        assertEquals(0, empty.numChunks)

        val withItn = transcriber.transcribe(ShortArray(16_000), language = Core12Language.EN, applyItn = true)
        assertEquals("Shipping v4.2 today.", withItn.text)
        assertTrue(withItn.rtfx > 0.0)
        transcriber.close()
    }

    @Test
    fun test110MAndEditTaggerFlow() {
        val backend = FakeBackend()
        val asr = Kirinki110MTranscriber(201L, KirinkiRuntimeConfig.mainApp(), backend)
        val res = asr.transcribe(ShortArray(16_000 * 2), mode = TranscriptMode.CLEAN, applyItn = true, deleteThreshold = 0.7f)
        assertEquals("Meet me at 7:15 PM.", res.text)
        assertEquals("Um, meet me at seven fifteen pm.", res.rawText)
        assertEquals("Um, meet me at 7:15 PM.", res.rawItnText)
        assertEquals(0.7f, backend.lastEditThreshold, 1e-6f)
        assertEquals("en", res.language)
        asr.close()
        assertEquals(listOf(201L), backend.destroyedHandles)

        val tagger = KirinkiEditTagger(301L, KirinkiRuntimeConfig.mainApp(), backend)
        assertEquals("Meet me at 7:15 PM.", tagger.edit("Um, meet me at seven fifteen pm.", applyItn = true))
        assertEquals("hello", tagger.edit("hello", applyItn = false))
        tagger.close()
        assertEquals(listOf(201L, 301L), backend.destroyedHandles)
    }
}
