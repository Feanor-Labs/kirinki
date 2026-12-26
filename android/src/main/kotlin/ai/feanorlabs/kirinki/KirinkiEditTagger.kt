package ai.feanorlabs.kirinki

import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Non-autoregressive 16-class word-edit tagger (**Kirinki-Edit-14M**) for removing spoken
 * fillers, stutters, and self-corrections with zero hallucination.
 *
 * Mirrors Swift's `KirinkiEditTagger` and Python's `KirinkiEditCoreML` 1:1.
 * Can open either the combined `kirinki-110m-v1.kbin` (demand-paging ONLY `edit.*` weights
 * via `mmap` without touching ASR pages) or a standalone `kirinki-edit-14m-v1.kbin`.
 */
class KirinkiEditTagger internal constructor(
    handle: Long,
    val config: KirinkiRuntimeConfig,
    private val backend: KirinkiNativeBackend,
) : Closeable {

    private val handleRef = AtomicLong(handle)
    private val inferenceLock = Any()

    val defaultDeleteThreshold: Float
        get() = config.deleteThreshold

    val isClosed: Boolean
        get() = handleRef.get() == 0L

    /**
     * Loads Kirinki-Edit-14M from `kirinki-110m-v1.kbin`, `kirinki-edit-14m-v1.kbin`,
     * or a directory containing either file.
     */
    @JvmOverloads
    constructor(
        modelPath: File,
        config: KirinkiRuntimeConfig = KirinkiRuntimeConfig.mainApp(),
    ) : this(
        handle = KirinkiNativeBridge.editOpenPath(resolveEditKbinPath(modelPath), config),
        config = config,
        backend = KirinkiNativeBridge,
    )

    /**
     * Loads Kirinki-Edit-14M directly from an open POSIX file descriptor.
     */
    @JvmOverloads
    constructor(
        fd: Int,
        offset: Long,
        length: Long,
        config: KirinkiRuntimeConfig = KirinkiRuntimeConfig.mainApp(),
    ) : this(
        handle = KirinkiNativeBridge.editOpenFd(fd, offset, length, config),
        config = config,
        backend = KirinkiNativeBridge,
    )

    private fun requireHandle(): Long {
        val h = handleRef.get()
        check(h != 0L) { "KirinkiEditTagger has already been closed" }
        return h
    }

    /**
     * Cleans spoken fillers, stutters, and self-corrections from [text].
     *
     * @param text Raw ASR transcript.
     * @param applyItn When `true`, applies [OfflineItnFormatter.format] after word editing.
     * @param deleteThreshold Optional per-call override for delete probability threshold.
     */
    @JvmOverloads
    fun edit(
        text: String,
        applyItn: Boolean = false,
        deleteThreshold: Float? = null,
    ): String {
        return editWithTiming(text, applyItn, deleteThreshold).text
    }

    /**
     * Runs word-level cleanup and returns both the cleaned string and native latency/guard telemetry.
     */
    @JvmOverloads
    fun editWithTiming(
        text: String,
        applyItn: Boolean = false,
        deleteThreshold: Float? = null,
    ): NativeEditResult {
        val stripped = text.trim()
        if (stripped.isEmpty()) return NativeEditResult(text, editMs = 0.0)
        val words = stripped.split(WHITESPACE_RE).filter { it.isNotEmpty() }
        if (words.size <= 1) {
            val out = if (applyItn) OfflineItnFormatter.format(stripped) else stripped
            return NativeEditResult(out, editMs = 0.0)
        }
        val tau = deleteThreshold ?: config.deleteThreshold
        require(tau in 0.0f..1.0f) { "deleteThreshold must be in [0.0, 1.0], got $tau" }
        return synchronized(inferenceLock) {
            backend.editRun(
                handle = requireHandle(),
                text = stripped,
                deleteThreshold = tau,
                applyItn = applyItn,
            )
        }
    }

    fun memoryStats(): KirinkiMemoryStats = synchronized(inferenceLock) {
        backend.editMemoryStats(requireHandle())
    }

    override fun close() {
        synchronized(inferenceLock) {
            val h = handleRef.getAndSet(0L)
            if (h != 0L) {
                backend.editDestroy(h)
            }
        }
    }

    companion object {
        const val LABEL_DELETE: Int = KirinkiEditLogic.LABEL_DELETE
        const val LABEL_KEEP_IDENTITY: Int = KirinkiEditLogic.LABEL_KEEP_IDENTITY
        const val NUM_LABELS: Int = KirinkiEditLogic.NUM_LABELS
        const val DEFAULT_DELETE_THRESHOLD: Float = KirinkiEditLogic.DEFAULT_DELETE_THRESHOLD

        private val WHITESPACE_RE = Regex("\\s+")

        @JvmStatic
        fun decodeLabel(label: Int): EditLabel = KirinkiEditLogic.decodeLabel(label)

        @JvmStatic
        fun applyLabels(words: List<String>, labels: IntArray): String =
            KirinkiEditLogic.applyLabels(words, labels)

        @JvmStatic
        @JvmOverloads
        fun acceptsCleanup(cleaned: String, raw: String, minRetainedShare: Double = 0.50): Boolean =
            KirinkiEditLogic.acceptsCleanup(cleaned, raw, minRetainedShare)

        internal fun resolveEditKbinPath(path: File): String {
            if (path.isFile) return path.absolutePath
            if (path.isDirectory) {
                val standalone = KirinkiModelDownloader.findKbinFile(path, "kirinki-edit-14m-v1.kbin")
                if (standalone != null) return standalone.absolutePath
                val combined = KirinkiModelDownloader.findKbinFile(path, KirinkiModel.EN_110M.kbinFileName)
                if (combined != null) return combined.absolutePath
            }
            throw KirinkiLoadException(
                -2,
                "Kirinki-Edit-14M .kbin file not found at '${path.absolutePath}'",
            )
        }
    }
}
