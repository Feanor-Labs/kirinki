package ai.feanorlabs.kirinki

import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.round

/**
 * Native Android ARM64/NEON transcriber for **Kirinki-Global**
 * (12 languages + `<|verbatim|>` / `<|clean|>` disfluency control).
 *
 * Mirrors Swift's `KirinkiGlobalTranscriber` 1:1.
 * Maps `kirinki-global-v1.kbin` read-only via `MAP_SHARED` `mmap` (built-in tied
 * `embed`/`lm_head` offset aliasing, zero install-time rebuild, zero dirty weight bytes).
 *
 * In [DeploymentProfile.KEYBOARD_RESIDENT_5S] mode, utterances longer than `5 s` are
 * segmented with `4 s` stride (`1 s` overlap), Chunk-1 language locking via
 * [languageIdentifier] (defaulting to the zero-dependency [Core12LanguageIdentifier]),
 * and script-aware boundary stitching via [OverlapStitcher].
 */
class KirinkiGlobalTranscriber internal constructor(
    handle: Long,
    val config: KirinkiRuntimeConfig,
    val languageIdentifier: KirinkiLanguageIdentifier,
    private val backend: KirinkiNativeBackend,
) : Closeable {

    private val handleRef = AtomicLong(handle)
    private val inferenceLock = Any()

    val profile: DeploymentProfile
        get() = config.profile

    val isClosed: Boolean
        get() = handleRef.get() == 0L

    /**
     * Loads Kirinki-Global from a `.kbin` file (or directory containing `kirinki-global-v1.kbin`).
     */
    @JvmOverloads
    constructor(
        modelPath: File,
        config: KirinkiRuntimeConfig = KirinkiRuntimeConfig.mainApp(),
        languageIdentifier: KirinkiLanguageIdentifier = Core12LanguageIdentifier(),
    ) : this(
        handle = KirinkiNativeBridge.globalOpenPath(resolveKbinPath(modelPath), config),
        config = config,
        languageIdentifier = languageIdentifier,
        backend = KirinkiNativeBridge,
    )

    /**
     * Loads Kirinki-Global directly from an open POSIX file descriptor (e.g. Android `AssetFileDescriptor`).
     */
    @JvmOverloads
    constructor(
        fd: Int,
        offset: Long,
        length: Long,
        config: KirinkiRuntimeConfig = KirinkiRuntimeConfig.mainApp(),
        languageIdentifier: KirinkiLanguageIdentifier = Core12LanguageIdentifier(),
    ) : this(
        handle = KirinkiNativeBridge.globalOpenFd(fd, offset, length, config),
        config = config,
        languageIdentifier = languageIdentifier,
        backend = KirinkiNativeBridge,
    )

    private fun requireHandle(): Long {
        val h = handleRef.get()
        check(h != 0L) { "KirinkiGlobalTranscriber has already been closed" }
        return h
    }

    /**
     * Transcribes 16 kHz mono Float32 PCM samples in `[-1.0, 1.0]`.
     */
    @JvmOverloads
    fun transcribe(
        samples: FloatArray,
        language: Core12Language? = null,
        mode: TranscriptMode = TranscriptMode.CLEAN,
        applyItn: Boolean = false,
        returnTokenIds: Boolean = false,
    ): KirinkiTranscription {
        val nativeRes = synchronized(inferenceLock) {
            val handle = requireHandle()
            if (samples.isEmpty()) {
                return KirinkiTranscription(
                    text = "",
                    rawText = "",
                    language = language?.code ?: "auto",
                    mode = mode.wireValue,
                    audioDurationSeconds = 0.0,
                    totalLatencyMs = 0.0,
                    numChunks = 0,
                )
            }
            backend.globalTranscribeFloat(
                handle = handle,
                samples = samples,
                languageCode = language?.code,
                modeWireValue = mode.wireValue,
                languageIdentifier = languageIdentifier,
                returnTokenIds = returnTokenIds,
            )
        }
        return finalizeResult(nativeRes, applyItn)
    }

    /**
     * Transcribes 16 kHz mono 16-bit signed linear PCM samples directly from Android `AudioRecord`
     * (`ENCODING_PCM_16BIT`) with zero intermediate `FloatArray` heap allocation.
     */
    @JvmOverloads
    fun transcribe(
        pcm16: ShortArray,
        language: Core12Language? = null,
        mode: TranscriptMode = TranscriptMode.CLEAN,
        applyItn: Boolean = false,
        returnTokenIds: Boolean = false,
    ): KirinkiTranscription {
        val nativeRes = synchronized(inferenceLock) {
            val handle = requireHandle()
            if (pcm16.isEmpty()) {
                return KirinkiTranscription(
                    text = "",
                    rawText = "",
                    language = language?.code ?: "auto",
                    mode = mode.wireValue,
                    audioDurationSeconds = 0.0,
                    totalLatencyMs = 0.0,
                    numChunks = 0,
                )
            }
            backend.globalTranscribePcm16(
                handle = handle,
                pcm16 = pcm16,
                languageCode = language?.code,
                modeWireValue = mode.wireValue,
                languageIdentifier = languageIdentifier,
                returnTokenIds = returnTokenIds,
            )
        }
        return finalizeResult(nativeRes, applyItn)
    }

    /**
     * Transcribes a 16 kHz, 16-bit mono PCM WAV file.
     */
    @JvmOverloads
    fun transcribe(
        wavFile: File,
        language: Core12Language? = null,
        mode: TranscriptMode = TranscriptMode.CLEAN,
        applyItn: Boolean = false,
        returnTokenIds: Boolean = false,
    ): KirinkiTranscription {
        val samples = KirinkiAudio.loadWavPcm16Mono16k(wavFile)
        return transcribe(
            samples = samples,
            language = language,
            mode = mode,
            applyItn = applyItn,
            returnTokenIds = returnTokenIds,
        )
    }

    /**
     * Explicit Kotlin-driven chunked transcription using [OverlapStitcher] and [languageIdentifier].
     *
     * Useful for custom streaming or verifying chunk-1 LID locking and overlap stitching parity
     * against the native pipeline.
     */
    @JvmOverloads
    fun transcribeChunked(
        samples: FloatArray,
        language: Core12Language? = null,
        mode: TranscriptMode = TranscriptMode.CLEAN,
        applyItn: Boolean = false,
        returnTokenIds: Boolean = false,
    ): KirinkiTranscription = synchronized(inferenceLock) {
        val handle = requireHandle()
        val durSec = samples.size.toDouble() / KirinkiAudio.SAMPLE_RATE.toDouble()
        if (samples.isEmpty()) {
            return@synchronized KirinkiTranscription(
                text = "",
                rawText = "",
                language = language?.code ?: "auto",
                mode = mode.wireValue,
                audioDurationSeconds = 0.0,
                totalLatencyMs = 0.0,
                numChunks = 0,
            )
        }

        val isKeyboard = (config.profile == DeploymentProfile.KEYBOARD_RESIDENT_5S)
        val chunks = OverlapStitcher.sliceChunks(
            samples = samples,
            windowSeconds = config.profile.windowSeconds,
            overlapSeconds = config.profile.overlapSeconds,
        )

        val t0Ns = System.nanoTime()
        var acc = ""
        var lockedLang = language
        var melMs = 0.0
        var encMs = 0.0
        var decMs = 0.0
        val allTokens = ArrayList<Int>()

        for (idx in chunks.indices) {
            val chunkRes = backend.globalTranscribeChunkFloat(
                handle = handle,
                samples = chunks[idx],
                languageCode = lockedLang?.code,
                modeWireValue = mode.wireValue,
                force5sWindow = isKeyboard,
                returnTokenIds = returnTokenIds,
            )
            melMs += chunkRes.melMs
            encMs += chunkRes.encoderMs
            decMs += chunkRes.decoderMs
            for (tid in chunkRes.tokenIds) allTokens.add(tid)

            if (idx == 0 && lockedLang == null && chunks.size > 1) {
                lockedLang = languageIdentifier.identify(chunkRes.text)
            }
            acc = OverlapStitcher.merge(acc, chunkRes.text, languageHint = lockedLang?.code)
        }

        val elapsedMs = round(((System.nanoTime() - t0Ns) / 1_000_000.0) * 100.0) / 100.0
        var finalText = acc
        var itnMs = 0.0
        if (applyItn && acc.isNotEmpty() && (lockedLang == null || lockedLang == Core12Language.EN)) {
            val tItn = System.nanoTime()
            finalText = OfflineItnFormatter.format(acc)
            itnMs = (System.nanoTime() - tItn) / 1_000_000.0
        }

        KirinkiTranscription(
            text = finalText,
            rawText = acc,
            language = lockedLang?.code ?: "auto",
            mode = mode.wireValue,
            audioDurationSeconds = durSec,
            totalLatencyMs = elapsedMs,
            numChunks = chunks.size,
            rawItnText = finalText,
            tokenIds = allTokens.toIntArray(),
            timings = KirinkiStageTimings(
                melMs = melMs,
                encoderMs = encMs,
                decoderMs = decMs,
                itnMs = itnMs,
            ),
        )
    }

    /**
     * Returns live mapped-weight vs. dirty-scratchpad memory statistics from `libkirinki.so`.
     */
    fun memoryStats(): KirinkiMemoryStats = synchronized(inferenceLock) {
        backend.globalMemoryStats(requireHandle())
    }

    override fun close() {
        synchronized(inferenceLock) {
            val h = handleRef.getAndSet(0L)
            if (h != 0L) {
                backend.globalDestroy(h)
            }
        }
    }

    private fun finalizeResult(
        nativeRes: NativeTranscriptionResult,
        applyItn: Boolean,
    ): KirinkiTranscription {
        val base = nativeRes.toTranscription()
        if (!applyItn || base.text.isEmpty()) return base
        val resolvedLang = Core12Language.fromCode(base.language)
        if (resolvedLang != null && resolvedLang != Core12Language.EN) return base

        val tItn = System.nanoTime()
        val formatted = OfflineItnFormatter.format(base.text)
        val itnMs = (System.nanoTime() - tItn) / 1_000_000.0
        return base.copy(
            text = formatted,
            rawItnText = formatted,
            totalLatencyMs = base.totalLatencyMs + itnMs,
            timings = base.timings.copy(itnMs = base.timings.itnMs + itnMs),
        )
    }

    companion object {
        const val DECODER_START_ID: Int = 13764
        const val EOS_ID: Int = 3
        const val CACHE_LENGTH: Int = 352
        const val MAX_ENCODER_FRAMES: Int = 188

        @JvmStatic
        fun encoderFrames(melFrames: Int): Int {
            var t = melFrames
            repeat(3) { t = (t - 1) / 2 + 1 }
            return t
        }

        @JvmStatic
        fun makePromptIds(language: Core12Language?, mode: TranscriptMode): IntArray {
            val langId = language?.promptTokenId ?: Core12Language.AUTO_TOKEN_ID
            return intArrayOf(DECODER_START_ID, 7, 4, 5, mode.globalPromptTokenId, langId)
        }

        /**
         * Guard against degenerate 4-gram repetition (5 consecutive identical 4-grams).
         */
        @JvmStatic
        fun detectRepeatLoop(ids: IntArray): Boolean {
            val n = ids.size
            if (n < 20) return false
            var consecutive = 1
            var idx = n - 8
            while (idx >= 0) {
                if (ids[idx] == ids[n - 4] &&
                    ids[idx + 1] == ids[n - 3] &&
                    ids[idx + 2] == ids[n - 2] &&
                    ids[idx + 3] == ids[n - 1]
                ) {
                    consecutive += 1
                    if (consecutive >= 5) return true
                    idx -= 4
                } else {
                    break
                }
            }
            return false
        }

        internal fun resolveKbinPath(path: File): String {
            if (path.isFile) return path.absolutePath
            if (path.isDirectory) {
                val found = KirinkiModelDownloader.findKbinFile(path, KirinkiModel.GLOBAL.kbinFileName)
                if (found != null) return found.absolutePath
            }
            throw KirinkiLoadException(
                -2,
                "Kirinki-Global .kbin file not found at '${path.absolutePath}'",
            )
        }
    }
}
