package ai.feanorlabs.kirinki

import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Native Android ARM64/NEON transcriber for **Kirinki-110M v2 + Kirinki-Edit-14M + Offline ITN v2**
 * (~76 MB portable `.kbin` ZIP English dictation stack).
 *
 * Mirrors Swift's `Kirinki110MTranscriber` and Python's `Kirinki110MTranscriber` 1:1.
 * Opens the self-contained `kirinki-110m-v2.kbin` via read-only `MAP_SHARED` `mmap`.
 */
class Kirinki110MTranscriber internal constructor(
    handle: Long,
    val config: KirinkiRuntimeConfig,
    private val backend: KirinkiNativeBackend,
) : Closeable {

    private val handleRef = AtomicLong(handle)
    private val inferenceLock = Any()

    val isClosed: Boolean
        get() = handleRef.get() == 0L

    /**
     * Loads Kirinki-110M (+ embedded Kirinki-Edit-14M when `config.loadEditModel == true`)
     * from a `.kbin` file or directory containing `kirinki-110m-v2.kbin`.
     */
    @JvmOverloads
    constructor(
        modelPath: File,
        config: KirinkiRuntimeConfig = KirinkiRuntimeConfig.mainApp(),
    ) : this(
        handle = KirinkiNativeBridge.en110mOpenPath(resolveKbinPath(modelPath), config),
        config = config,
        backend = KirinkiNativeBridge,
    )

    /**
     * Loads Kirinki-110M directly from an open POSIX file descriptor (e.g. Android `AssetFileDescriptor`).
     */
    @JvmOverloads
    constructor(
        fd: Int,
        offset: Long,
        length: Long,
        config: KirinkiRuntimeConfig = KirinkiRuntimeConfig.mainApp(),
    ) : this(
        handle = KirinkiNativeBridge.en110mOpenFd(fd, offset, length, config),
        config = config,
        backend = KirinkiNativeBridge,
    )

    private fun requireHandle(): Long {
        val h = handleRef.get()
        check(h != 0L) { "Kirinki110MTranscriber has already been closed" }
        return h
    }

    /**
     * Transcribes 16 kHz mono Float32 PCM samples in `[-1.0, 1.0]`.
     */
    @JvmOverloads
    fun transcribe(
        samples: FloatArray,
        mode: TranscriptMode = TranscriptMode.CLEAN,
        applyItn: Boolean = config.applyItn,
        deleteThreshold: Float? = null,
        returnTokenIds: Boolean = false,
    ): KirinkiTranscription {
        val tau = deleteThreshold ?: config.deleteThreshold
        require(tau in 0.0f..1.0f) { "deleteThreshold must be in [0.0, 1.0], got $tau" }
        val nativeRes = synchronized(inferenceLock) {
            val handle = requireHandle()
            if (samples.isEmpty()) {
                return KirinkiTranscription(
                    text = "",
                    rawText = "",
                    language = "en",
                    mode = mode.wireValue,
                    audioDurationSeconds = 0.0,
                    totalLatencyMs = 0.0,
                    numChunks = 0,
                )
            }
            backend.en110mTranscribeFloat(
                handle = handle,
                samples = samples,
                modeWireValue = mode.wireValue,
                applyItn = applyItn,
                deleteThreshold = tau,
                returnTokenIds = returnTokenIds,
            )
        }
        return finalizeResult(nativeRes, applyItn)
    }

    /**
     * Transcribes 16 kHz mono 16-bit signed linear PCM samples directly from Android `AudioRecord`
     * (`ENCODING_PCM_16BIT`).
     */
    @JvmOverloads
    fun transcribe(
        pcm16: ShortArray,
        mode: TranscriptMode = TranscriptMode.CLEAN,
        applyItn: Boolean = config.applyItn,
        deleteThreshold: Float? = null,
        returnTokenIds: Boolean = false,
    ): KirinkiTranscription {
        val tau = deleteThreshold ?: config.deleteThreshold
        require(tau in 0.0f..1.0f) { "deleteThreshold must be in [0.0, 1.0], got $tau" }
        val nativeRes = synchronized(inferenceLock) {
            val handle = requireHandle()
            if (pcm16.isEmpty()) {
                return KirinkiTranscription(
                    text = "",
                    rawText = "",
                    language = "en",
                    mode = mode.wireValue,
                    audioDurationSeconds = 0.0,
                    totalLatencyMs = 0.0,
                    numChunks = 0,
                )
            }
            backend.en110mTranscribePcm16(
                handle = handle,
                pcm16 = pcm16,
                modeWireValue = mode.wireValue,
                applyItn = applyItn,
                deleteThreshold = tau,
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
        mode: TranscriptMode = TranscriptMode.CLEAN,
        applyItn: Boolean = config.applyItn,
        deleteThreshold: Float? = null,
        returnTokenIds: Boolean = false,
    ): KirinkiTranscription {
        val samples = KirinkiAudio.loadWavPcm16Mono16k(wavFile)
        return transcribe(
            samples = samples,
            mode = mode,
            applyItn = applyItn,
            deleteThreshold = deleteThreshold,
            returnTokenIds = returnTokenIds,
        )
    }

    /**
     * Returns live mapped-weight vs. dirty-scratchpad memory statistics from `libkirinki.so`.
     */
    fun memoryStats(): KirinkiMemoryStats = synchronized(inferenceLock) {
        backend.en110mMemoryStats(requireHandle())
    }

    override fun close() {
        synchronized(inferenceLock) {
            val h = handleRef.getAndSet(0L)
            if (h != 0L) {
                backend.en110mDestroy(h)
            }
        }
    }

    private fun finalizeResult(
        nativeRes: NativeTranscriptionResult,
        applyItn: Boolean,
    ): KirinkiTranscription {
        val rawItn = if (applyItn && nativeRes.rawText.isNotEmpty()) {
            OfflineItnFormatter.format(nativeRes.rawText)
        } else {
            nativeRes.rawText
        }
        return nativeRes.toTranscription(rawItnText = rawItn)
    }

    companion object {
        const val SAMPLE_RATE: Int = 16_000
        const val MAX_AUDIO_SAMPLES: Int = 240_000 // 15.0 s
        const val CHUNK_OVERLAP_SECONDS: Double = 2.0
        const val CHUNK_STEP_SAMPLES: Int = 208_000 // 13.0 s
        const val FRAME_DURATION_SECONDS: Double = 0.08
        const val BLANK_ID: Int = 1024
        const val DECODER_HIDDEN: Int = 640
        const val MAX_SYMBOLS_PER_STEP: Int = 10

        internal fun resolveKbinPath(path: File): String {
            if (path.isFile) return path.absolutePath
            if (path.isDirectory) {
                val found = KirinkiModelDownloader.findKbinFile(path, KirinkiModel.EN_110M.kbinFileName)
                if (found != null) return found.absolutePath
            }
            throw KirinkiLoadException(
                -2,
                "Kirinki-110M .kbin file not found at '${path.absolutePath}'",
            )
        }
    }
}
