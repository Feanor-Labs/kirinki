package ai.feanorlabs.kirinki

/**
 * Raw transcription payload returned across JNI from `libkirinki_jni.so`.
 */
data class NativeTranscriptionResult(
    val text: String,
    val rawText: String,
    val language: String,
    val mode: String,
    val audioDurationSeconds: Double,
    val totalLatencyMs: Double,
    val numChunks: Int,
    val melMs: Double = 0.0,
    val encoderMs: Double = 0.0,
    val decoderMs: Double = 0.0,
    val editMs: Double = 0.0,
    val itnMs: Double = 0.0,
    val tokenIds: IntArray = IntArray(0),
) {
    fun toTranscription(rawItnText: String = rawText): KirinkiTranscription =
        KirinkiTranscription(
            text = text,
            rawText = rawText,
            language = language,
            mode = mode,
            audioDurationSeconds = audioDurationSeconds,
            totalLatencyMs = totalLatencyMs,
            numChunks = numChunks,
            rawItnText = rawItnText,
            tokenIds = tokenIds,
            timings = KirinkiStageTimings(
                melMs = melMs,
                encoderMs = encoderMs,
                decoderMs = decoderMs,
                editMs = editMs,
                itnMs = itnMs,
            ),
        )

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is NativeTranscriptionResult) return false
        return text == other.text &&
            rawText == other.rawText &&
            language == other.language &&
            mode == other.mode &&
            audioDurationSeconds == other.audioDurationSeconds &&
            totalLatencyMs == other.totalLatencyMs &&
            numChunks == other.numChunks &&
            melMs == other.melMs &&
            encoderMs == other.encoderMs &&
            decoderMs == other.decoderMs &&
            editMs == other.editMs &&
            itnMs == other.itnMs &&
            tokenIds.contentEquals(other.tokenIds)
    }

    override fun hashCode(): Int {
        var r = text.hashCode()
        r = 31 * r + rawText.hashCode()
        r = 31 * r + language.hashCode()
        r = 31 * r + mode.hashCode()
        r = 31 * r + audioDurationSeconds.hashCode()
        r = 31 * r + totalLatencyMs.hashCode()
        r = 31 * r + numChunks
        r = 31 * r + tokenIds.contentHashCode()
        return r
    }
}

/**
 * Raw edit payload returned across JNI from `libkirinki_jni.so` (`kirinki_edit_result_t`).
 */
data class NativeEditResult(
    val text: String,
    val editMs: Double,
    val itnMs: Double = 0.0,
    val numChunks: Int = 1,
    val guardReverted: Boolean = false,
) {
    val latencyMs: Double
        get() = editMs + itnMs
}

/**
 * Internal backend abstraction over `libkirinki_jni.so` so Kotlin transcribers and taggers
 * can be thoroughly tested on pure JVM without loading native Android `.so` binaries.
 */
internal interface KirinkiNativeBackend {
    fun version(): String
    fun isaInfo(): String
    fun isaDetails(): KirinkiIsaInfo

    // Kirinki-Global
    fun globalOpenPath(path: String, config: KirinkiRuntimeConfig): Long
    fun globalOpenFd(fd: Int, offset: Long, length: Long, config: KirinkiRuntimeConfig): Long
    fun globalTranscribeFloat(
        handle: Long,
        samples: FloatArray,
        languageCode: String?,
        modeWireValue: String,
        languageIdentifier: KirinkiLanguageIdentifier?,
        returnTokenIds: Boolean = false,
    ): NativeTranscriptionResult

    fun globalTranscribePcm16(
        handle: Long,
        pcm16: ShortArray,
        languageCode: String?,
        modeWireValue: String,
        languageIdentifier: KirinkiLanguageIdentifier?,
        returnTokenIds: Boolean = false,
    ): NativeTranscriptionResult

    fun globalTranscribeChunkFloat(
        handle: Long,
        samples: FloatArray,
        languageCode: String?,
        modeWireValue: String,
        force5sWindow: Boolean,
        returnTokenIds: Boolean = false,
    ): NativeTranscriptionResult

    fun globalMemoryStats(handle: Long): KirinkiMemoryStats
    fun globalDestroy(handle: Long)

    // Kirinki-110M (+ embedded Edit-14M)
    fun en110mOpenPath(path: String, config: KirinkiRuntimeConfig): Long
    fun en110mOpenFd(fd: Int, offset: Long, length: Long, config: KirinkiRuntimeConfig): Long
    fun en110mTranscribeFloat(
        handle: Long,
        samples: FloatArray,
        modeWireValue: String,
        applyItn: Boolean,
        deleteThreshold: Float,
        returnTokenIds: Boolean = false,
    ): NativeTranscriptionResult

    fun en110mTranscribePcm16(
        handle: Long,
        pcm16: ShortArray,
        modeWireValue: String,
        applyItn: Boolean,
        deleteThreshold: Float,
        returnTokenIds: Boolean = false,
    ): NativeTranscriptionResult

    fun en110mMemoryStats(handle: Long): KirinkiMemoryStats
    fun en110mDestroy(handle: Long)

    // Standalone Kirinki-Edit-14M
    fun editOpenPath(path: String, config: KirinkiRuntimeConfig): Long
    fun editOpenFd(fd: Int, offset: Long, length: Long, config: KirinkiRuntimeConfig): Long
    fun editRun(
        handle: Long,
        text: String,
        deleteThreshold: Float,
        applyItn: Boolean,
    ): NativeEditResult

    fun editMemoryStats(handle: Long): KirinkiMemoryStats
    fun editDestroy(handle: Long)
}

/**
 * JNI bridge to `libkirinki_jni.so` (which links `libkirinki.so` from `public_repo/cpp/`).
 */
object KirinkiNativeBridge : KirinkiNativeBackend {
    @Volatile
    private var loaded: Boolean = false

    /**
     * Marks the native JNI library as already loaded (for custom `System.load(...)` paths
     * or desktop JVM test harnesses).
     */
    @JvmStatic
    fun markLoaded() {
        loaded = true
    }

    private fun ensureLoaded() {
        if (!loaded) {
            synchronized(this) {
                if (!loaded) {
                    System.loadLibrary("kirinki_jni")
                    loaded = true
                }
            }
        }
    }

    /** Returns the native `libkirinki` semantic version string. */
    override fun version(): String {
        ensureLoaded()
        return nativeVersion()
    }

    /** Returns active native SIMD/ISA capabilities (e.g. `"arm64-neon-fp16"`). */
    override fun isaInfo(): String {
        ensureLoaded()
        return nativeIsaInfo().isaName
    }

    /** Returns full native ISA capability bitmasks and CPU core topology. */
    override fun isaDetails(): KirinkiIsaInfo {
        ensureLoaded()
        return nativeIsaInfo()
    }

    override fun globalOpenPath(path: String, config: KirinkiRuntimeConfig): Long {
        ensureLoaded()
        return nativeGlobalOpenPath(
            path,
            config.profile.nativeProfileId,
            config.numThreads,
            config.useMmap,
            config.bigCoreAffinity,
            config.verifyChecksum,
            config.isaOverrideMask,
        )
    }

    override fun globalOpenFd(fd: Int, offset: Long, length: Long, config: KirinkiRuntimeConfig): Long {
        ensureLoaded()
        return nativeGlobalOpenFd(
            fd,
            offset,
            length,
            config.profile.nativeProfileId,
            config.numThreads,
            config.useMmap,
            config.bigCoreAffinity,
            config.verifyChecksum,
            config.isaOverrideMask,
        )
    }

    override fun globalTranscribeFloat(
        handle: Long,
        samples: FloatArray,
        languageCode: String?,
        modeWireValue: String,
        languageIdentifier: KirinkiLanguageIdentifier?,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult {
        ensureLoaded()
        return nativeGlobalTranscribeFloat(
            handle,
            samples,
            languageCode,
            modeWireValue,
            languageIdentifier,
            returnTokenIds,
        )
    }

    override fun globalTranscribePcm16(
        handle: Long,
        pcm16: ShortArray,
        languageCode: String?,
        modeWireValue: String,
        languageIdentifier: KirinkiLanguageIdentifier?,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult {
        ensureLoaded()
        return nativeGlobalTranscribePcm16(
            handle,
            pcm16,
            languageCode,
            modeWireValue,
            languageIdentifier,
            returnTokenIds,
        )
    }

    override fun globalTranscribeChunkFloat(
        handle: Long,
        samples: FloatArray,
        languageCode: String?,
        modeWireValue: String,
        force5sWindow: Boolean,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult {
        ensureLoaded()
        return nativeGlobalTranscribeChunkFloat(
            handle,
            samples,
            languageCode,
            modeWireValue,
            force5sWindow,
            returnTokenIds,
        )
    }

    override fun globalMemoryStats(handle: Long): KirinkiMemoryStats {
        ensureLoaded()
        val raw = nativeGlobalMemoryStats(handle)
        return KirinkiMemoryStats(
            mappedWeightBytes = raw[0],
            scratchHeapBytes = raw[1],
            peakScratchBytes = raw[2],
        )
    }

    override fun globalDestroy(handle: Long) {
        ensureLoaded()
        nativeGlobalDestroy(handle)
    }

    override fun en110mOpenPath(path: String, config: KirinkiRuntimeConfig): Long {
        ensureLoaded()
        return native110mOpenPath(
            path,
            config.profile.nativeProfileId,
            config.numThreads,
            config.useMmap,
            config.bigCoreAffinity,
            config.verifyChecksum,
            config.loadEditModel,
            config.deleteThreshold,
            config.applyItn,
            config.isaOverrideMask,
        )
    }

    override fun en110mOpenFd(fd: Int, offset: Long, length: Long, config: KirinkiRuntimeConfig): Long {
        ensureLoaded()
        return native110mOpenFd(
            fd,
            offset,
            length,
            config.profile.nativeProfileId,
            config.numThreads,
            config.useMmap,
            config.bigCoreAffinity,
            config.verifyChecksum,
            config.loadEditModel,
            config.deleteThreshold,
            config.applyItn,
            config.isaOverrideMask,
        )
    }

    override fun en110mTranscribeFloat(
        handle: Long,
        samples: FloatArray,
        modeWireValue: String,
        applyItn: Boolean,
        deleteThreshold: Float,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult {
        ensureLoaded()
        return native110mTranscribeFloat(
            handle,
            samples,
            modeWireValue,
            applyItn,
            deleteThreshold,
            returnTokenIds,
        )
    }

    override fun en110mTranscribePcm16(
        handle: Long,
        pcm16: ShortArray,
        modeWireValue: String,
        applyItn: Boolean,
        deleteThreshold: Float,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult {
        ensureLoaded()
        return native110mTranscribePcm16(
            handle,
            pcm16,
            modeWireValue,
            applyItn,
            deleteThreshold,
            returnTokenIds,
        )
    }

    override fun en110mMemoryStats(handle: Long): KirinkiMemoryStats {
        ensureLoaded()
        val raw = native110mMemoryStats(handle)
        return KirinkiMemoryStats(
            mappedWeightBytes = raw[0],
            scratchHeapBytes = raw[1],
            peakScratchBytes = raw[2],
        )
    }

    override fun en110mDestroy(handle: Long) {
        ensureLoaded()
        native110mDestroy(handle)
    }

    override fun editOpenPath(path: String, config: KirinkiRuntimeConfig): Long {
        ensureLoaded()
        return nativeEditOpenPath(
            path,
            config.numThreads,
            config.useMmap,
            config.bigCoreAffinity,
            config.verifyChecksum,
            config.deleteThreshold,
            config.isaOverrideMask,
        )
    }

    override fun editOpenFd(fd: Int, offset: Long, length: Long, config: KirinkiRuntimeConfig): Long {
        ensureLoaded()
        return nativeEditOpenFd(
            fd,
            offset,
            length,
            config.numThreads,
            config.useMmap,
            config.bigCoreAffinity,
            config.verifyChecksum,
            config.deleteThreshold,
            config.isaOverrideMask,
        )
    }

    override fun editRun(
        handle: Long,
        text: String,
        deleteThreshold: Float,
        applyItn: Boolean,
    ): NativeEditResult {
        ensureLoaded()
        return nativeEditRun(handle, text, deleteThreshold, applyItn)
    }

    override fun editMemoryStats(handle: Long): KirinkiMemoryStats {
        ensureLoaded()
        val raw = nativeEditMemoryStats(handle)
        return KirinkiMemoryStats(
            mappedWeightBytes = raw[0],
            scratchHeapBytes = raw[1],
            peakScratchBytes = raw[2],
        )
    }

    override fun editDestroy(handle: Long) {
        ensureLoaded()
        nativeEditDestroy(handle)
    }

    // --- JNI externals implemented in src/main/cpp/kirinki_jni.cpp ---

    @JvmStatic
    private external fun nativeVersion(): String

    @JvmStatic
    private external fun nativeIsaInfo(): KirinkiIsaInfo

    @JvmStatic
    private external fun nativeGlobalOpenPath(
        path: String,
        profileId: Int,
        numThreads: Int,
        useMmap: Boolean,
        bigCoreAffinity: Boolean,
        verifyChecksum: Boolean,
        isaOverrideMask: Int,
    ): Long

    @JvmStatic
    private external fun nativeGlobalOpenFd(
        fd: Int,
        offset: Long,
        length: Long,
        profileId: Int,
        numThreads: Int,
        useMmap: Boolean,
        bigCoreAffinity: Boolean,
        verifyChecksum: Boolean,
        isaOverrideMask: Int,
    ): Long

    @JvmStatic
    private external fun nativeGlobalTranscribeFloat(
        handle: Long,
        samples: FloatArray,
        languageCode: String?,
        modeWireValue: String,
        languageIdentifier: KirinkiLanguageIdentifier?,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult

    @JvmStatic
    private external fun nativeGlobalTranscribePcm16(
        handle: Long,
        pcm16: ShortArray,
        languageCode: String?,
        modeWireValue: String,
        languageIdentifier: KirinkiLanguageIdentifier?,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult

    @JvmStatic
    private external fun nativeGlobalTranscribeChunkFloat(
        handle: Long,
        samples: FloatArray,
        languageCode: String?,
        modeWireValue: String,
        force5sWindow: Boolean,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult

    @JvmStatic
    private external fun nativeGlobalMemoryStats(handle: Long): LongArray

    @JvmStatic
    private external fun nativeGlobalDestroy(handle: Long)

    @JvmStatic
    private external fun native110mOpenPath(
        path: String,
        profileId: Int,
        numThreads: Int,
        useMmap: Boolean,
        bigCoreAffinity: Boolean,
        verifyChecksum: Boolean,
        loadEditModel: Boolean,
        deleteThreshold: Float,
        applyItn: Boolean,
        isaOverrideMask: Int,
    ): Long

    @JvmStatic
    private external fun native110mOpenFd(
        fd: Int,
        offset: Long,
        length: Long,
        profileId: Int,
        numThreads: Int,
        useMmap: Boolean,
        bigCoreAffinity: Boolean,
        verifyChecksum: Boolean,
        loadEditModel: Boolean,
        deleteThreshold: Float,
        applyItn: Boolean,
        isaOverrideMask: Int,
    ): Long

    @JvmStatic
    private external fun native110mTranscribeFloat(
        handle: Long,
        samples: FloatArray,
        modeWireValue: String,
        applyItn: Boolean,
        deleteThreshold: Float,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult

    @JvmStatic
    private external fun native110mTranscribePcm16(
        handle: Long,
        pcm16: ShortArray,
        modeWireValue: String,
        applyItn: Boolean,
        deleteThreshold: Float,
        returnTokenIds: Boolean,
    ): NativeTranscriptionResult

    @JvmStatic
    private external fun native110mMemoryStats(handle: Long): LongArray

    @JvmStatic
    private external fun native110mDestroy(handle: Long)

    @JvmStatic
    private external fun nativeEditOpenPath(
        path: String,
        numThreads: Int,
        useMmap: Boolean,
        bigCoreAffinity: Boolean,
        verifyChecksum: Boolean,
        deleteThreshold: Float,
        isaOverrideMask: Int,
    ): Long

    @JvmStatic
    private external fun nativeEditOpenFd(
        fd: Int,
        offset: Long,
        length: Long,
        numThreads: Int,
        useMmap: Boolean,
        bigCoreAffinity: Boolean,
        verifyChecksum: Boolean,
        deleteThreshold: Float,
        isaOverrideMask: Int,
    ): Long

    @JvmStatic
    private external fun nativeEditRun(
        handle: Long,
        text: String,
        deleteThreshold: Float,
        applyItn: Boolean,
    ): NativeEditResult

    @JvmStatic
    private external fun nativeEditMemoryStats(handle: Long): LongArray

    @JvmStatic
    private external fun nativeEditDestroy(handle: Long)
}
