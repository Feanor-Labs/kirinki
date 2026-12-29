package ai.feanorlabs.kirinki

import java.util.Locale

/**
 * Official Kirinki model families published by Feanor Labs on Hugging Face.
 *
 * Both models run on Android through a single shared native library (`libkirinki.so`) using
 * read-only `MAP_SHARED` `mmap` `.kbin` weights downloaded on demand.
 */
enum class KirinkiModel(
    val key: String,
    val displayName: String,
    val huggingFaceRepoId: String,
    val fallbackHuggingFaceRepoId: String?,
    val portableArchivePath: String,
    val kbinFileName: String,
    val portableArchiveSha256: String,
    val expectedArchiveBytes: Long,
    val unpackedKbinBytes: Long,
    val kbinFileSha256: String,
    val license: String,
    val supportedLanguages: List<String>,
) {
    /**
     * 75.77 MB (72.26 MiB) ZIP / 82.32 MB (78.51 MiB) unpacked English dictation stack
     * (Kirinki-110M v2 FastConformer-TDT-CTC + Kirinki-Edit-14M + Offline ITN v2).
     *
     * Ships as a single self-contained `kirinki-110m-v2.kbin` combining `asr.*` and `edit.*`
     * tensors plus embedded vocab/config assets (zero sidecar files).
     */
    EN_110M(
        key = "110m",
        displayName = "Kirinki-110M + Kirinki-Edit-14M",
        huggingFaceRepoId = "FeanorLabs/Kirinki-110M",
        fallbackHuggingFaceRepoId = null,
        portableArchivePath = "portable/kirinki-110m-v2-719d142a0191ac46.zip",
        kbinFileName = "kirinki-110m-v2.kbin",
        portableArchiveSha256 = "719d142a0191ac46a5f030460d5048e6e45138eb095f869c747cef5504ac2074",
        expectedArchiveBytes = 75_768_395L,
        unpackedKbinBytes = 82_320_960L,
        kbinFileSha256 = "2fb22bebc06c4b0a3a999cd9a12eb2ca34da75677db4b004b38954c83963554f",
        license = "CC BY 4.0 (ASR) + Apache-2.0 (Edit-14M & ITN)",
        supportedLanguages = listOf("en"),
    ),

    /**
     * 133.23 MB (127.06 MiB) ZIP / 138.55 MB (132.13 MiB) unpacked 12-language (`core12`) ASR
     * + native `<|verbatim|>` / `<|clean|>` disfluency control.
     *
     * Ships as a single self-contained `kirinki-global-v1.kbin` with built-in tied `embed`/`lm_head`
     * offset aliasing (zero install-time KEBD reconstruction required).
     */
    GLOBAL(
        key = "global",
        displayName = "Kirinki-Global",
        huggingFaceRepoId = "FeanorLabs/Kirinki-Global",
        fallbackHuggingFaceRepoId = "mgrev/Kirinki-Global",
        portableArchivePath = "portable/kirinki-global-v1.zip",
        kbinFileName = "kirinki-global-v1.kbin",
        portableArchiveSha256 = "ac0e9efac7337aac28cd6973a9b3bb8741a36a7e578417e9153ed451063d39e9",
        expectedArchiveBytes = 133_233_274L,
        unpackedKbinBytes = 138_551_104L,
        kbinFileSha256 = "d306e155b15787e1377e360eee16c978c4688ed9dd666cf6cd9229a87d32049e",
        license = "Apache-2.0",
        supportedLanguages = Core12Language.entries.map { it.code },
    );

    /**
     * Returns candidate Hugging Face resolve URLs for this model's portable archive,
     * primary repo first followed by any fallback repo.
     */
    fun downloadUrls(revision: String = "main"): List<String> {
        val repos = buildList {
            add(huggingFaceRepoId)
            fallbackHuggingFaceRepoId?.let { add(it) }
        }
        return repos.map { repo ->
            "https://huggingface.co/$repo/resolve/$revision/$portableArchivePath"
        }
    }

    companion object {
        private val ALIASES: Map<String, KirinkiModel> = mapOf(
            "110m" to EN_110M,
            "kirinki-110m" to EN_110M,
            "kirinki-110m-en" to EN_110M,
            "en" to EN_110M,
            "en110m" to EN_110M,
            "global" to GLOBAL,
            "kirinki-global" to GLOBAL,
            "multilingual" to GLOBAL,
        )

        @JvmStatic
        fun fromKey(key: String): KirinkiModel {
            val normalized = key.trim().lowercase(Locale.ROOT)
            return ALIASES[normalized]
                ?: throw IllegalArgumentException(
                    "Unknown Kirinki model '$key'. Expected one of: 110m, global",
                )
        }
    }
}

/**
 * Primary 12 shipping languages (`core12`) supported by Kirinki-Global.
 */
enum class Core12Language(
    val code: String,
    /** SentencePiece special prompt token ID in Kirinki-Global's 16,384-token vocabulary. */
    val promptTokenId: Int,
) {
    EN("en", 62),
    ES("es", 169),
    FR("fr", 69),
    DE("de", 76),
    IT("it", 97),
    PT("pt", 149),
    PL("pl", 148),
    ZH("zh", 50),
    JA("ja", 98),
    KO("ko", 110),
    AR("ar", 28),
    VI("vi", 194);

    companion object {
        /** Automatic language identification (`<|unklang|>`) prompt token ID. */
        const val AUTO_TOKEN_ID: Int = 21

        private val BY_CODE: Map<String, Core12Language> = entries.associateBy { it.code }

        /**
         * Resolves an ISO-639-1 code or BCP-47 tag (e.g. `"en"`, `"zh-Hans"`, `"pt-BR"`, `"es_419"`)
         * to a [Core12Language], or `null` if unknown / `"auto"` / `"und"`.
         */
        @JvmStatic
        fun fromCode(code: String?): Core12Language? {
            if (code.isNullOrBlank()) return null
            val normalized = code.trim().lowercase(Locale.ROOT).replace('_', '-')
            if (normalized == "auto" || normalized == "und") return null
            BY_CODE[normalized]?.let { return it }
            val primary = normalized.substringBefore('-')
            if (primary == "cmn" || primary == "yue") return ZH
            if (primary == "arb") return AR
            return BY_CODE[primary]
        }
    }
}

/**
 * Disfluency handling mode for transcription.
 */
enum class TranscriptMode(
    val wireValue: String,
    val globalPromptTokenId: Int,
) {
    /** Preserves spoken hesitations (`um`, `uh`, false starts) verbatim. */
    VERBATIM("verbatim", 221),

    /** Removes fillers and disfluencies cleanly. */
    CLEAN("clean", 222);

    companion object {
        @JvmStatic
        fun fromWireValue(value: String): TranscriptMode {
            return when (value.trim().lowercase(Locale.ROOT)) {
                "verbatim" -> VERBATIM
                "clean" -> CLEAN
                else -> throw IllegalArgumentException("Unknown TranscriptMode '$value'. Expected 'verbatim' or 'clean'.")
            }
        }
    }
}

/**
 * Hardware and memory deployment envelope for Android apps and `InputMethodService` keyboards.
 */
enum class DeploymentProfile(
    val nativeProfileId: Int,
    val windowSeconds: Double,
    val overlapSeconds: Double,
) {
    /**
     * Full-app 15-second window profile (2 s overlap / 13 s stride) for highest long-form throughput.
     */
    MAIN_APP_15S(
        nativeProfileId = 0,
        windowSeconds = 15.0,
        overlapSeconds = 2.0,
    ),

    /**
     * Production Android `InputMethodService` keyboard profile: keeps weights `mmap`-backed as
     * clean file-backed pages and allocates only 5-second activation scratchpads (1 s overlap / 4 s stride)
     * so anonymous dirty RSS stays safely below Android `lmkd` pressure thresholds.
     */
    KEYBOARD_RESIDENT_5S(
        nativeProfileId = 1,
        windowSeconds = 5.0,
        overlapSeconds = 1.0,
    ),
}

/**
 * Native runtime configuration passed to `libkirinki.so`.
 *
 * Replaces Apple's `MLComputePlan` routing with explicit Android memory envelope,
 * thread count, `mmap` weight backing, and heterogeneous big-core affinity controls.
 */
data class KirinkiRuntimeConfig @JvmOverloads constructor(
    val profile: DeploymentProfile = DeploymentProfile.MAIN_APP_15S,
    /** Worker thread count (`0` = auto-detect performance cores). */
    val numThreads: Int = 0,
    /** Map `.kbin` weights read-only via `MAP_SHARED` `mmap` to avoid anonymous dirty RSS. */
    val useMmap: Boolean = true,
    /** Prefer performance/big cores on heterogeneous ARM64 SoCs when scheduling worker threads. */
    val bigCoreAffinity: Boolean = true,
    /** Verify full-file `.kbin` SHA-256 on open (`false` by default for <1 ms mmap cold start). */
    val verifyChecksum: Boolean = false,
    /** Load embedded Kirinki-Edit-14M weights when opening `kirinki-110m-v2.kbin`. */
    val loadEditModel: Boolean = true,
    /** Default delete probability threshold for Kirinki-Edit-14M (`0.65f` matches Swift/Python SDKs). */
    val deleteThreshold: Float = 0.65f,
    /** Apply deterministic English Offline ITN v2 by default on Kirinki-110M. */
    val applyItn: Boolean = true,
    /** Optional ISA bitmask override (`0` = automatic ARM64 NEON/FP16/DotProd detection). */
    val isaOverrideMask: Int = 0,
) {
    init {
        require(numThreads >= 0) { "numThreads must be >= 0, got $numThreads" }
        require(deleteThreshold in 0.0f..1.0f) {
            "deleteThreshold must be within [0.0, 1.0], got $deleteThreshold"
        }
    }

    companion object {
        @JvmStatic
        fun mainApp(numThreads: Int = 0): KirinkiRuntimeConfig =
            KirinkiRuntimeConfig(
                profile = DeploymentProfile.MAIN_APP_15S,
                numThreads = numThreads,
                useMmap = true,
                bigCoreAffinity = true,
            )

        @JvmStatic
        fun keyboardResident5s(numThreads: Int = 0): KirinkiRuntimeConfig =
            KirinkiRuntimeConfig(
                profile = DeploymentProfile.KEYBOARD_RESIDENT_5S,
                numThreads = numThreads,
                useMmap = true,
                bigCoreAffinity = true,
            )
    }
}

/**
 * Native memory footprint breakdown reported by `libkirinki.so` (`kirinki_*_memory_stats`).
 *
 * Separates clean file-backed `mmap` weight mappings (reclaimable by Linux page cache) from
 * anonymous writable scratchpad/KV-cache heap allocations (counted toward Android `lmkd` pressure).
 */
data class KirinkiMemoryStats(
    val mappedWeightBytes: Long,
    val scratchHeapBytes: Long,
    val peakScratchBytes: Long,
) {
    /** Resident writable dirty-heap bytes (`scratchHeapBytes`). */
    val dirtyBytes: Long
        get() = scratchHeapBytes
}

/**
 * Runtime SIMD/ISA capability and CPU topology snapshot returned by `kirinki_isa_info()`.
 */
data class KirinkiIsaInfo(
    val compiledIsaFlags: Int,
    val detectedIsaFlags: Int,
    val activeIsaFlags: Int,
    val cpuCoresTotal: Int,
    val cpuCoresPerf: Int,
    val isaName: String,
)

/**
 * Per-stage latency telemetry (milliseconds).
 */
data class KirinkiStageTimings(
    val melMs: Double = 0.0,
    val encoderMs: Double = 0.0,
    val decoderMs: Double = 0.0,
    val editMs: Double = 0.0,
    val itnMs: Double = 0.0,
)

/**
 * Structured transcription result returned by both [KirinkiGlobalTranscriber] and [Kirinki110MTranscriber].
 *
 * Mirrors Swift's `KirinkiTranscription` 1:1 while exposing optional ITN, token-ID, and stage timing fields.
 */
data class KirinkiTranscription(
    val text: String,
    val rawText: String,
    val language: String,
    val mode: String,
    val audioDurationSeconds: Double,
    val totalLatencyMs: Double,
    val numChunks: Int,
    val rawItnText: String = rawText,
    val tokenIds: IntArray = IntArray(0),
    val timings: KirinkiStageTimings = KirinkiStageTimings(),
) {
    /** Real-time factor multiplier (`audioDuration / processingTime`; higher is faster). */
    val rtfx: Double
        get() = if (totalLatencyMs > 0.0) (audioDurationSeconds * 1000.0) / totalLatencyMs else 0.0

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is KirinkiTranscription) return false
        return text == other.text &&
            rawText == other.rawText &&
            language == other.language &&
            mode == other.mode &&
            audioDurationSeconds == other.audioDurationSeconds &&
            totalLatencyMs == other.totalLatencyMs &&
            numChunks == other.numChunks &&
            rawItnText == other.rawItnText &&
            tokenIds.contentEquals(other.tokenIds) &&
            timings == other.timings
    }

    override fun hashCode(): Int {
        var result = text.hashCode()
        result = 31 * result + rawText.hashCode()
        result = 31 * result + language.hashCode()
        result = 31 * result + mode.hashCode()
        result = 31 * result + audioDurationSeconds.hashCode()
        result = 31 * result + totalLatencyMs.hashCode()
        result = 31 * result + numChunks
        result = 31 * result + rawItnText.hashCode()
        result = 31 * result + tokenIds.contentHashCode()
        result = 31 * result + timings.hashCode()
        return result
    }
}

/**
 * Base exception for Kirinki SDK errors.
 */
open class KirinkiException @JvmOverloads constructor(
    val errorCode: Int,
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

class KirinkiLoadException @JvmOverloads constructor(
    errorCode: Int,
    message: String,
    cause: Throwable? = null,
) : KirinkiException(errorCode, message, cause)

class KirinkiDownloadException @JvmOverloads constructor(
    message: String,
    cause: Throwable? = null,
) : KirinkiException(-100, message, cause)

class KirinkiAudioException @JvmOverloads constructor(
    message: String,
    cause: Throwable? = null,
) : KirinkiException(-101, message, cause)

class KirinkiInferenceException @JvmOverloads constructor(
    errorCode: Int,
    message: String,
    cause: Throwable? = null,
) : KirinkiException(errorCode, message, cause)
