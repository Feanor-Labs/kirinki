/*
 * kirinki.h — Stable Portable C ABI for the Kirinki On-Device Speech Runtime
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 *
 * Unified zero-dependency C/C++20/ARM64-NEON runtime ABI covering:
 *   1. Kirinki-Global (12-language core12 ASR + native <|verbatim|>/<|clean|>,
 *      15 s main-app and 5 s resident keyboard profiles, Chunk-1 LID hook)
 *   2. Kirinki-110M + Kirinki-Edit-14M (English FastConformer-TDT-CTC + LSTM
 *      + Lean Joint + 16-class word-edit tagger + Offline ITN v2)
 *   3. Standalone Kirinki-Edit-14M (opens either standalone edit .kbin or
 *      combined 110M+Edit .kbin via demand-paged read-only mmap)
 *   4. Standalone Offline ITN v2 (deterministic zero-weight English formatter)
 *
 * ABI stability & thread-safety contract:
 *   - Pure C11/C++20 compatible header; all struct sizes are versioned via
 *     `struct_size`. Always initialize config/option structs with the provided
 *     `*_default()` helpers.
 *   - Handle instances (`kirinki_global_t*`, `kirinki_110m_t*`, `kirinki_edit_t*`)
 *     own reusable scratch arenas and KV caches: do NOT invoke inference
 *     concurrently on the same handle without external locking. Separate handles
 *     opened on the same `.kbin` file safely share read-only `MAP_SHARED` weight
 *     pages across threads.
 *   - `kirinki_last_error()` returns a thread-local NUL-terminated UTF-8 string
 *     cleared upon any `KIRINKI_OK` call on the same thread.
 *   - `kirinki_version()`, `kirinki_isa_info()`, `kirinki_language_*()`, and
 *     `kirinki_itn_format()` are completely thread-safe and reentrant.
 */

#ifndef KIRINKI_H
#define KIRINKI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/* Symbol Visibility & Library Version                                        */
/* ========================================================================== */

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(KIRINKI_BUILD_SHARED)
#    define KIRINKI_API __declspec(dllexport)
#  elif defined(KIRINKI_USE_SHARED)
#    define KIRINKI_API __declspec(dllimport)
#  else
#    define KIRINKI_API
#  endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#  define KIRINKI_API __attribute__((visibility("default")))
#else
#  define KIRINKI_API
#endif

#define KIRINKI_ABI_VERSION_MAJOR 1
#define KIRINKI_ABI_VERSION_MINOR 0
#define KIRINKI_ABI_VERSION_PATCH 0

#define KIRINKI_SAMPLE_RATE       16000

/* ========================================================================== */
/* Error Codes, Profiles, Modes, Languages, ISA Flags                         */
/* ========================================================================== */

typedef enum kirinki_status_t {
    KIRINKI_OK                    = 0,
    KIRINKI_ERR_INVALID_ARG       = 1, /**< NULL pointer, bad struct_size, or out-of-range arg. */
    KIRINKI_ERR_IO                = 2, /**< File open, stat, read, or mmap failed. */
    KIRINKI_ERR_INVALID_FORMAT    = 3, /**< Malformed .kbin header, descriptors, or assets. */
    KIRINKI_ERR_CHECKSUM_MISMATCH = 4, /**< .kbin SHA-256 verification failed. */
    KIRINKI_ERR_MODEL_MISMATCH    = 5, /**< Wrong model kind for requested open API. */
    KIRINKI_ERR_OUT_OF_MEMORY     = 6, /**< Host heap allocation failed. */
    KIRINKI_ERR_MISSING_COMPONENT = 7, /**< Requested sub-model (e.g., Edit-14M) absent in file. */
    KIRINKI_ERR_UNSUPPORTED       = 8, /**< Unsupported dtype, config, or platform feature. */
    KIRINKI_ERR_INTERNAL          = 9  /**< Unexpected runtime invariant failure. */
} kirinki_status_t;

typedef enum kirinki_profile_t {
    /** Full 15 s windows (2 s overlap); standard scratch workspace. */
    KIRINKI_PROFILE_MAIN_APP_15S         = 0,
    /** Keyboard extension / IME resident 5 s windows (1 s overlap); minimal dirty RSS. */
    KIRINKI_PROFILE_KEYBOARD_RESIDENT_5S = 1
} kirinki_profile_t;

typedef enum kirinki_mode_t {
    /** Removes spoken fillers and self-corrections (Global <|clean|>; 110M + Edit-14M). */
    KIRINKI_MODE_CLEAN    = 0,
    /** Preserves spoken hesitations verbatim (Global <|verbatim|>; 110M raw ASR). */
    KIRINKI_MODE_VERBATIM = 1
} kirinki_mode_t;

typedef enum kirinki_language_t {
    KIRINKI_LANG_INVALID = -1,
    KIRINKI_LANG_AUTO    =  0, /**< <|unklang|> (token 21) */
    KIRINKI_LANG_EN      =  1, /**< English     (token 62) */
    KIRINKI_LANG_ES      =  2, /**< Spanish     (token 169) */
    KIRINKI_LANG_FR      =  3, /**< French      (token 69) */
    KIRINKI_LANG_DE      =  4, /**< German      (token 76) */
    KIRINKI_LANG_IT      =  5, /**< Italian     (token 97) */
    KIRINKI_LANG_PT      =  6, /**< Portuguese  (token 149) */
    KIRINKI_LANG_PL      =  7, /**< Polish      (token 148) */
    KIRINKI_LANG_ZH      =  8, /**< Mandarin    (token 50) */
    KIRINKI_LANG_JA      =  9, /**< Japanese    (token 98) */
    KIRINKI_LANG_KO      = 10, /**< Korean      (token 110) */
    KIRINKI_LANG_AR      = 11, /**< Arabic      (token 28) */
    KIRINKI_LANG_VI      = 12  /**< Vietnamese  (token 194) */
} kirinki_language_t;

typedef enum kirinki_isa_flags_t {
    KIRINKI_ISA_SCALAR       = 0u,         /**< Reported capability value when no SIMD is active. */
    KIRINKI_ISA_ARM_NEON     = (1u << 0),
    KIRINKI_ISA_ARM_FP16     = (1u << 1),  /**< ARMv8.2-A FP16 vector arithmetic. */
    KIRINKI_ISA_ARM_DOTPROD  = (1u << 2),  /**< ARMv8.2-A SDOT/UDOT (int8 acceleration). */
    KIRINKI_ISA_ARM_I8MM     = (1u << 3),
    KIRINKI_ISA_ARM_SVE      = (1u << 4),
    KIRINKI_ISA_X86_AVX2     = (1u << 8),
    KIRINKI_ISA_X86_F16C     = (1u << 9),
    KIRINKI_ISA_X86_AVX512   = (1u << 10),
    KIRINKI_ISA_WASM_SIMD128 = (1u << 16),
    /** Pass in kirinki_config_t::isa_override_mask to force portable scalar kernels. */
    KIRINKI_ISA_FORCE_SCALAR = (1u << 30)
} kirinki_isa_flags_t;

/* ========================================================================== */
/* Opaque Handles                                                             */
/* ========================================================================== */

typedef struct kirinki_global kirinki_global_t;
typedef struct kirinki_110m   kirinki_110m_t;
typedef struct kirinki_edit   kirinki_edit_t;

/* ========================================================================== */
/* Configuration, Callback, Telemetry, and Result Structures                  */
/* ========================================================================== */

/**
 * Runtime loader and execution configuration.
 * Always initialize via `kirinki_config_default()`.
 */
typedef struct kirinki_config_t {
    uint32_t          struct_size;       /**< Must equal sizeof(kirinki_config_t). */
    kirinki_profile_t profile;           /**< MAIN_APP_15S (default) or KEYBOARD_RESIDENT_5S. */
    int32_t           num_threads;       /**< 0 = auto (prefer perf cores); >0 = explicit count. */
    uint32_t          use_mmap;          /**< 1 = read-only MAP_SHARED mmap (default); 0 = heap copy. */
    uint32_t          big_core_affinity; /**< 1 = pin worker threads to perf cores on big.LITTLE; 0 = OS default. */
    uint32_t          verify_checksum;   /**< 0 = fast header check (default); 1 = full SHA-256 on open. */
    uint32_t          load_edit_model;   /**< 110M only: 1 = enable embedded Edit-14M (default); 0 = ASR only. */
    float             delete_threshold;  /**< Edit-14M only: <= 0.0f uses model default (0.65f); else (0, 1]. */
    uint32_t          apply_itn;         /**< 110M/Edit default ITN flag: 1 = enabled (default for 110M); 0 = off. */
    /** 0 = auto best ISA; KIRINKI_ISA_FORCE_SCALAR = force scalar; else bitmask of allowed SIMD ISAs. */
    uint32_t          isa_override_mask;
} kirinki_config_t;

/**
 * Optional Chunk-1 language-identification hook for multi-chunk Kirinki-Global
 * transcription when `language == KIRINKI_LANG_AUTO` (e.g., >5 s keyboard audio).
 *
 * Invoked synchronously after Chunk 1 completes with its UTF-8 transcript.
 * Return a detected Core12 language to lock Chunks 2..N, or KIRINKI_LANG_AUTO
 * to leave subsequent chunks unlocked.
 */
typedef kirinki_language_t (*kirinki_lid_fn)(
    const char* chunk1_utf8,
    void*       user_data
);

/** Per-call options for Kirinki-Global transcription. */
typedef struct kirinki_global_options_t {
    uint32_t           struct_size;      /**< Must equal sizeof(kirinki_global_options_t). */
    kirinki_language_t language;         /**< KIRINKI_LANG_AUTO or explicit Core12 language. */
    kirinki_mode_t     mode;             /**< KIRINKI_MODE_CLEAN (default) or KIRINKI_MODE_VERBATIM. */
    kirinki_lid_fn     lid_callback;     /**< Optional Chunk-1 LID hook (NULL = disabled). */
    void*              lid_user_data;    /**< Opaque context passed to lid_callback. */
    uint32_t           return_token_ids; /**< 1 = populate result.token_ids; 0 = omit (default). */
} kirinki_global_options_t;

/** Per-call options for Kirinki-110M transcription. */
typedef struct kirinki_110m_options_t {
    uint32_t       struct_size;      /**< Must equal sizeof(kirinki_110m_options_t). */
    kirinki_mode_t mode;             /**< KIRINKI_MODE_CLEAN (default) or KIRINKI_MODE_VERBATIM. */
    float          delete_threshold; /**< <= 0.0f = handle/model default (0.65f); else (0, 1]. */
    int32_t        apply_itn;        /**< -1 = handle default, 0 = off, 1 = on. */
    uint32_t       return_token_ids; /**< 1 = populate result.token_ids; 0 = omit (default). */
} kirinki_110m_options_t;

/** Per-stage latency breakdown in milliseconds. */
typedef struct kirinki_timings_t {
    double mel_ms;
    double encoder_ms;
    double decoder_ms;
    double edit_ms;
    double itn_ms;
    double total_ms;
} kirinki_timings_t;

/**
 * Structured ASR transcription output (1:1 with Swift `KirinkiTranscription`).
 * Free with `kirinki_result_free()`.
 */
typedef struct kirinki_result_t {
    char*              text;               /**< Final UTF-8 transcript (owned). */
    char*              raw_text;           /**< Pre-edit / pre-ITN UTF-8 transcript (owned). */
    kirinki_language_t language;           /**< Resolved language (explicit, Chunk-1 locked, or AUTO). */
    kirinki_mode_t     mode;               /**< Mode used. */
    double             audio_duration_sec; /**< Input audio length in seconds. */
    kirinki_timings_t  timings;            /**< Stage & total wall-clock timings (ms). */
    int32_t            num_chunks;         /**< Number of acoustic windows decoded. */
    int32_t*           token_ids;          /**< Optional emitted token IDs (NULL unless requested). */
    size_t             num_token_ids;      /**< Element count of `token_ids`. */
} kirinki_result_t;

/**
 * Output of standalone `kirinki_edit_run()`.
 * Free with `kirinki_edit_result_free()`.
 */
typedef struct kirinki_edit_result_t {
    char*   text;           /**< Cleaned UTF-8 output (owned). */
    double  edit_ms;        /**< Neural ELECTRA-small tagger time (ms). */
    double  itn_ms;         /**< Offline ITN v2 time (ms; 0.0 if not applied). */
    int32_t num_chunks;     /**< Number of word chunks processed. */
    int32_t guard_reverted; /**< 1 if 50% retention guard reverted to raw input, else 0. */
} kirinki_edit_result_t;

/** Runtime ISA capabilities & core topology diagnostics. */
typedef struct kirinki_isa_info_t {
    uint32_t    struct_size;        /**< sizeof(kirinki_isa_info_t). */
    uint32_t    compiled_isa_flags; /**< kirinki_isa_flags_t built into this binary. */
    uint32_t    detected_isa_flags; /**< kirinki_isa_flags_t detected on host CPU. */
    uint32_t    active_isa_flags;   /**< kirinki_isa_flags_t actively selected for kernels. */
    uint32_t    cpu_cores_total;    /**< Online logical CPU count. */
    uint32_t    cpu_cores_perf;     /**< Detected performance / big cores (0 if unknown). */
    const char* isa_name;           /**< Static string (e.g., "arm64-neon-fp16", "scalar"). */
} kirinki_isa_info_t;

/** Clean mmap vs. writable dirty-heap memory telemetry for a loaded handle. */
typedef struct kirinki_memory_stats_t {
    uint64_t mapped_weight_bytes; /**< Clean read-only MAP_SHARED file-backed weight bytes. */
    uint64_t scratch_heap_bytes;  /**< Resident writable workspace / KV-cache heap bytes. */
    uint64_t peak_scratch_bytes;  /**< Peak writable workspace bytes observed on this handle. */
} kirinki_memory_stats_t;

/* ========================================================================== */
/* Default Struct Initializers (Inline — Safe Across ABI Minor Upgrades)      */
/* ========================================================================== */

static inline kirinki_config_t kirinki_config_default(void) {
    kirinki_config_t c;
    c.struct_size       = (uint32_t)sizeof(kirinki_config_t);
    c.profile           = KIRINKI_PROFILE_MAIN_APP_15S;
    c.num_threads       = 0;
    c.use_mmap          = 1u;
    c.big_core_affinity = 1u;
    c.verify_checksum   = 0u;
    c.load_edit_model   = 1u;
    c.delete_threshold  = 0.0f; /* Use model default (0.65f) */
    c.apply_itn         = 1u;
    c.isa_override_mask = 0u;
    return c;
}

static inline kirinki_global_options_t kirinki_global_options_default(void) {
    kirinki_global_options_t o;
    o.struct_size      = (uint32_t)sizeof(kirinki_global_options_t);
    o.language         = KIRINKI_LANG_AUTO;
    o.mode             = KIRINKI_MODE_CLEAN;
    o.lid_callback     = NULL;
    o.lid_user_data    = NULL;
    o.return_token_ids = 0u;
    return o;
}

static inline kirinki_110m_options_t kirinki_110m_options_default(void) {
    kirinki_110m_options_t o;
    o.struct_size      = (uint32_t)sizeof(kirinki_110m_options_t);
    o.mode             = KIRINKI_MODE_CLEAN;
    o.delete_threshold = 0.0f;
    o.apply_itn        = -1; /* Inherit handle default */
    o.return_token_ids = 0u;
    return o;
}

/* ========================================================================== */
/* Runtime Diagnostics, Errors, and Language Helpers                          */
/* ========================================================================== */

/** Static semantic version string (e.g., "1.0.0"). */
KIRINKI_API const char* kirinki_version(void);

/** Thread-local UTF-8 error message from the last failing API call ("" if OK). */
KIRINKI_API const char* kirinki_last_error(void);

/** Static human-readable name for a status code. */
KIRINKI_API const char* kirinki_status_string(kirinki_status_t status);

/**
 * Populate host CPU & compiled/active ISA diagnostics.
 * Accepts an uninitialized `out_info`; overwrites `out_info->struct_size = sizeof(kirinki_isa_info_t)`
 * and fills all fields. Returns KIRINKI_ERR_INVALID_ARG only if `out_info == NULL`.
 */
KIRINKI_API kirinki_status_t kirinki_isa_info(kirinki_isa_info_t* out_info);

/** ISO-639-1 code ("en", "es", ..., "vi", or "auto"); NULL if invalid. */
KIRINKI_API const char* kirinki_language_code(kirinki_language_t lang);

/** Parse ISO code (case-insensitive; NULL/""/"auto" -> KIRINKI_LANG_AUTO; unknown -> INVALID). */
KIRINKI_API kirinki_language_t kirinki_language_from_code(const char* iso_code);

/** Kirinki-Global prompt token ID for a language, or -1 if invalid. */
KIRINKI_API int32_t kirinki_language_prompt_token_id(kirinki_language_t lang);

/* ========================================================================== */
/* Result & String Deallocation                                               */
/* ========================================================================== */

/** Free owned fields inside `result` and zero the struct (NULL-safe, idempotent). */
KIRINKI_API void kirinki_result_free(kirinki_result_t* result);

/** Free owned fields inside `result` and zero the struct (NULL-safe, idempotent). */
KIRINKI_API void kirinki_edit_result_free(kirinki_edit_result_t* result);

/** Free a heap string returned by `kirinki_itn_format()` (NULL-safe). */
KIRINKI_API void kirinki_string_free(char* str);

/* ========================================================================== */
/* 1. Kirinki-Global (12-Language ASR + Native <|verbatim|>/<|clean|>)        */
/* ========================================================================== */

KIRINKI_API kirinki_status_t kirinki_global_open(
    const char*             kbin_path,
    const kirinki_config_t* config, /* NULL = kirinki_config_default() */
    kirinki_global_t**      out_handle
);

/**
 * Open Kirinki-Global from an open POSIX file descriptor (e.g., Android
 * AssetFileDescriptor for zero-copy Play Asset Delivery / APK mmap).
 * Does not take ownership of `fd`.
 *
 * Alignment contract: `byte_offset` need not be page-aligned (the runtime aligns
 * the mmap base down to the OS page size), but when `use_mmap == 1`, `byte_offset`
 * MUST be 64-byte aligned (`byte_offset % 64 == 0`) to preserve 64-byte tensor
 * alignment and prevent misaligned UB; unaligned offsets return KIRINKI_ERR_INVALID_ARG.
 * When `use_mmap == 0`, any `byte_offset` is accepted (copied into a 64B-aligned heap buffer).
 */
KIRINKI_API kirinki_status_t kirinki_global_open_fd(
    int                     fd,
    uint64_t                byte_offset,
    uint64_t                byte_size,
    const kirinki_config_t* config,
    kirinki_global_t**      out_handle
);

/**
 * Open Kirinki-Global from a caller-owned 64-byte aligned memory buffer
 * (WASM, unit tests, embedded assets). Caller keeps `data` valid until destroy.
 */
KIRINKI_API kirinki_status_t kirinki_global_open_memory(
    const void*             data,
    size_t                  size,
    const kirinki_config_t* config,
    kirinki_global_t**      out_handle
);

KIRINKI_API void kirinki_global_destroy(kirinki_global_t* handle);

KIRINKI_API kirinki_status_t kirinki_global_memory_stats(
    const kirinki_global_t* handle,
    kirinki_memory_stats_t* out_stats
);

/**
 * Transcribe 16 kHz mono Float32 PCM samples in [-1, 1].
 * Automatically chunks and overlap-stitches utterances longer than the active
 * profile window (15 s / 2 s overlap or 5 s / 1 s overlap), invoking
 * `options->lid_callback` after Chunk 1 when `language == KIRINKI_LANG_AUTO`.
 */
KIRINKI_API kirinki_status_t kirinki_global_transcribe_f32(
    kirinki_global_t*               handle,
    const float*                    pcm_samples,
    size_t                          num_samples,
    const kirinki_global_options_t* options, /* NULL = auto lang, clean mode */
    kirinki_result_t*               out_result
);

/** Transcribe 16 kHz mono signed 16-bit PCM samples (divided by 32768.0f). */
KIRINKI_API kirinki_status_t kirinki_global_transcribe_i16(
    kirinki_global_t*               handle,
    const int16_t*                  pcm_samples,
    size_t                          num_samples,
    const kirinki_global_options_t* options,
    kirinki_result_t*               out_result
);

/**
 * Decode a single acoustic window without internal chunking or overlap stitching.
 * Useful when the host SDK (Kotlin/Swift) drives custom streaming or chunking.
 */
KIRINKI_API kirinki_status_t kirinki_global_transcribe_chunk_f32(
    kirinki_global_t*  handle,
    const float*       pcm_samples,
    size_t             num_samples,
    kirinki_language_t language,
    kirinki_mode_t     mode,
    uint32_t           force_5s_window,
    uint32_t           return_token_ids,
    kirinki_result_t*  out_result
);

/* ========================================================================== */
/* 2. Kirinki-110M + Kirinki-Edit-14M (English Dictation Stack)               */
/* ========================================================================== */

KIRINKI_API kirinki_status_t kirinki_110m_open(
    const char*             kbin_path,
    const kirinki_config_t* config,
    kirinki_110m_t**        out_handle
);

/** Same fd/offset contract as `kirinki_global_open_fd` (64B-aligned `byte_offset` when `use_mmap == 1`). */
KIRINKI_API kirinki_status_t kirinki_110m_open_fd(
    int                     fd,
    uint64_t                byte_offset,
    uint64_t                byte_size,
    const kirinki_config_t* config,
    kirinki_110m_t**        out_handle
);

KIRINKI_API kirinki_status_t kirinki_110m_open_memory(
    const void*             data,
    size_t                  size,
    const kirinki_config_t* config,
    kirinki_110m_t**        out_handle
);

KIRINKI_API void kirinki_110m_destroy(kirinki_110m_t* handle);

KIRINKI_API kirinki_status_t kirinki_110m_memory_stats(
    const kirinki_110m_t*   handle,
    kirinki_memory_stats_t* out_stats
);

/** Transcribe 16 kHz mono Float32 PCM (English ASR + optional Edit-14M + ITN v2). */
KIRINKI_API kirinki_status_t kirinki_110m_transcribe_f32(
    kirinki_110m_t*               handle,
    const float*                  pcm_samples,
    size_t                        num_samples,
    const kirinki_110m_options_t* options, /* NULL = clean mode, default ITN & threshold */
    kirinki_result_t*             out_result
);

/** Transcribe 16 kHz mono signed 16-bit PCM (divided by 32768.0f). */
KIRINKI_API kirinki_status_t kirinki_110m_transcribe_i16(
    kirinki_110m_t*               handle,
    const int16_t*                pcm_samples,
    size_t                        num_samples,
    const kirinki_110m_options_t* options,
    kirinki_result_t*             out_result
);

/* ========================================================================== */
/* 3. Standalone Kirinki-Edit-14M (16-Class Word-Edit Disfluency Tagger)      */
/* ========================================================================== */

/**
 * Opens either a standalone Kirinki-Edit-14M `.kbin` OR a combined
 * Kirinki-110M + Edit-14M `.kbin` (demand-paging ONLY the `edit.*` tensors).
 */
KIRINKI_API kirinki_status_t kirinki_edit_open(
    const char*             kbin_path,
    const kirinki_config_t* config,
    kirinki_edit_t**        out_handle
);

/** Same fd/offset contract as `kirinki_global_open_fd` (64B-aligned `byte_offset` when `use_mmap == 1`). */
KIRINKI_API kirinki_status_t kirinki_edit_open_fd(
    int                     fd,
    uint64_t                byte_offset,
    uint64_t                byte_size,
    const kirinki_config_t* config,
    kirinki_edit_t**        out_handle
);

KIRINKI_API kirinki_status_t kirinki_edit_open_memory(
    const void*             data,
    size_t                  size,
    const kirinki_config_t* config,
    kirinki_edit_t**        out_handle
);

KIRINKI_API void kirinki_edit_destroy(kirinki_edit_t* handle);

KIRINKI_API kirinki_status_t kirinki_edit_memory_stats(
    const kirinki_edit_t*   handle,
    kirinki_memory_stats_t* out_stats
);

/**
 * Clean fillers, stutters, and mid-sentence self-corrections from raw English text.
 * `delete_threshold <= 0.0f` uses the handle/model default (0.65f).
 * `apply_itn`: 1 = apply Offline ITN v2 after editing, 0 = neural edit only.
 */
KIRINKI_API kirinki_status_t kirinki_edit_run(
    kirinki_edit_t*        handle,
    const char*            input_utf8,
    float                  delete_threshold,
    uint32_t               apply_itn,
    kirinki_edit_result_t* out_result
);

/* ========================================================================== */
/* 4. Standalone Offline ITN v2 (Zero-Weight Deterministic English Formatter) */
/* ========================================================================== */

/**
 * Apply deterministic English Inverse Text Normalization v2 (numbers, decimals,
 * percentages, currencies, times, dates, versions, phone numbers, IDs, domains).
 * On success, `*out_formatted_utf8` receives a heap-allocated NUL-terminated
 * string that the caller frees with `kirinki_string_free()`.
 */
KIRINKI_API kirinki_status_t kirinki_itn_format(
    const char* input_utf8,
    char**      out_formatted_utf8
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KIRINKI_H */
