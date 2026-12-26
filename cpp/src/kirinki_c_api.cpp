/*
 * kirinki_c_api.cpp — Public C11/C++20 ABI implementation for kirinki.h
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kirinki.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "edit_runner.h"
#include "en110m_runner.h"
#include "global_runner.h"
#include "kbin_loader.h"
#include "offline_itn.h"
#include "thread_pool.h"

/* ========================================================================== */
/* Opaque Handle Definitions                                                  */
/* ========================================================================== */

struct kirinki_global {
    kirinki::GlobalRunner runner;
};

struct kirinki_110m {
    kirinki::En110mRunner runner;
};

struct kirinki_edit {
    kirinki::EditRunner runner;
};

namespace {

thread_local std::string g_last_error;

kirinki_status_t set_ok() noexcept {
    g_last_error.clear();
    return KIRINKI_OK;
}

kirinki_status_t set_err(kirinki_status_t status, const std::string& msg) noexcept {
    try {
        g_last_error = msg;
    } catch (...) {
    }
    return status;
}

kirinki_status_t set_err_cstr(kirinki_status_t status, const char* msg) noexcept {
    try {
        g_last_error = (msg != nullptr) ? msg : "";
    } catch (...) {
    }
    return status;
}

char* dup_cstr(const std::string& s) noexcept {
    char* p = static_cast<char*>(std::malloc(s.size() + 1u));
    if (p == nullptr) return nullptr;
    if (!s.empty()) {
        std::memcpy(p, s.data(), s.size());
    }
    p[s.size()] = '\0';
    return p;
}

int32_t* dup_i32_vec(const std::vector<int32_t>& v) noexcept {
    if (v.empty()) return nullptr;
    int32_t* p = static_cast<int32_t*>(std::malloc(v.size() * sizeof(int32_t)));
    if (p == nullptr) return nullptr;
    std::memcpy(p, v.data(), v.size() * sizeof(int32_t));
    return p;
}

kirinki_status_t validate_config(
    const kirinki_config_t* config,
    kirinki_config_t& out_cfg
) noexcept {
    if (config == nullptr) {
        out_cfg = kirinki_config_default();
        return KIRINKI_OK;
    }
    if (config->struct_size != sizeof(kirinki_config_t)) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "kirinki_config_t::struct_size mismatch");
    }
    if (config->profile != KIRINKI_PROFILE_MAIN_APP_15S &&
        config->profile != KIRINKI_PROFILE_KEYBOARD_RESIDENT_5S) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid kirinki_profile_t value");
    }
    if (config->num_threads < 0) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "kirinki_config_t::num_threads must be >= 0");
    }
    if (config->delete_threshold > 1.0f) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "kirinki_config_t::delete_threshold must be <= 1.0");
    }
    out_cfg = *config;
    return KIRINKI_OK;
}

kirinki_status_t validate_global_options(
    const kirinki_global_options_t* options,
    kirinki_global_options_t& out_opts
) noexcept {
    if (options == nullptr) {
        out_opts = kirinki_global_options_default();
        return KIRINKI_OK;
    }
    if (options->struct_size != sizeof(kirinki_global_options_t)) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "kirinki_global_options_t::struct_size mismatch");
    }
    if (kirinki_language_prompt_token_id(options->language) < 0) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid kirinki_language_t value");
    }
    if (options->mode != KIRINKI_MODE_CLEAN && options->mode != KIRINKI_MODE_VERBATIM) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid kirinki_mode_t value");
    }
    out_opts = *options;
    return KIRINKI_OK;
}

kirinki_status_t validate_110m_options(
    const kirinki_110m_options_t* options,
    kirinki_110m_options_t& out_opts
) noexcept {
    if (options == nullptr) {
        out_opts = kirinki_110m_options_default();
        return KIRINKI_OK;
    }
    if (options->struct_size != sizeof(kirinki_110m_options_t)) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "kirinki_110m_options_t::struct_size mismatch");
    }
    if (options->mode != KIRINKI_MODE_CLEAN && options->mode != KIRINKI_MODE_VERBATIM) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid kirinki_mode_t value");
    }
    if (options->delete_threshold > 1.0f) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "kirinki_110m_options_t::delete_threshold must be <= 1.0");
    }
    out_opts = *options;
    return KIRINKI_OK;
}

kirinki_status_t populate_result(
    const std::string& text,
    const std::string& raw_text,
    kirinki_language_t language,
    kirinki_mode_t mode,
    double audio_duration_sec,
    const kirinki_timings_t& timings,
    int32_t num_chunks,
    const std::vector<int32_t>& token_ids,
    bool include_tokens,
    kirinki_result_t* out_result
) noexcept {
    std::memset(out_result, 0, sizeof(*out_result));
    char* t_dup = dup_cstr(text);
    char* r_dup = dup_cstr(raw_text);
    int32_t* ids_dup = (include_tokens && !token_ids.empty()) ? dup_i32_vec(token_ids) : nullptr;
    if (t_dup == nullptr || r_dup == nullptr || (include_tokens && !token_ids.empty() && ids_dup == nullptr)) {
        std::free(t_dup);
        std::free(r_dup);
        std::free(ids_dup);
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Failed to allocate kirinki_result_t buffers");
    }

    out_result->text = t_dup;
    out_result->raw_text = r_dup;
    out_result->language = language;
    out_result->mode = mode;
    out_result->audio_duration_sec = audio_duration_sec;
    out_result->timings = timings;
    out_result->num_chunks = num_chunks;
    out_result->token_ids = ids_dup;
    out_result->num_token_ids = (ids_dup != nullptr) ? token_ids.size() : 0u;
    return set_ok();
}

void convert_i16_to_f32(const int16_t* pcm, size_t n, std::vector<float>& out) {
    out.resize(n);
    constexpr float kScale = 1.0f / 32768.0f;
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(pcm[i]) * kScale;
    }
}

}  // namespace

/* ========================================================================== */
/* Runtime Diagnostics, Errors, and Language Helpers                          */
/* ========================================================================== */

extern "C" {

KIRINKI_API const char* kirinki_version(void) {
    return "1.0.0";
}

KIRINKI_API const char* kirinki_last_error(void) {
    return g_last_error.c_str();
}

KIRINKI_API const char* kirinki_status_string(kirinki_status_t status) {
    switch (status) {
        case KIRINKI_OK:                    return "KIRINKI_OK";
        case KIRINKI_ERR_INVALID_ARG:       return "KIRINKI_ERR_INVALID_ARG";
        case KIRINKI_ERR_IO:                return "KIRINKI_ERR_IO";
        case KIRINKI_ERR_INVALID_FORMAT:    return "KIRINKI_ERR_INVALID_FORMAT";
        case KIRINKI_ERR_CHECKSUM_MISMATCH: return "KIRINKI_ERR_CHECKSUM_MISMATCH";
        case KIRINKI_ERR_MODEL_MISMATCH:    return "KIRINKI_ERR_MODEL_MISMATCH";
        case KIRINKI_ERR_OUT_OF_MEMORY:     return "KIRINKI_ERR_OUT_OF_MEMORY";
        case KIRINKI_ERR_MISSING_COMPONENT: return "KIRINKI_ERR_MISSING_COMPONENT";
        case KIRINKI_ERR_UNSUPPORTED:       return "KIRINKI_ERR_UNSUPPORTED";
        case KIRINKI_ERR_INTERNAL:          return "KIRINKI_ERR_INTERNAL";
        default:                            return "KIRINKI_ERR_UNKNOWN";
    }
}

KIRINKI_API kirinki_status_t kirinki_isa_info(kirinki_isa_info_t* out_info) {
    if (out_info == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "out_info must not be NULL");
    }
    kirinki::fill_isa_info(out_info, 0u);
    return set_ok();
}

KIRINKI_API const char* kirinki_language_code(kirinki_language_t lang) {
    switch (lang) {
        case KIRINKI_LANG_AUTO: return "auto";
        case KIRINKI_LANG_EN:   return "en";
        case KIRINKI_LANG_ES:   return "es";
        case KIRINKI_LANG_FR:   return "fr";
        case KIRINKI_LANG_DE:   return "de";
        case KIRINKI_LANG_IT:   return "it";
        case KIRINKI_LANG_PT:   return "pt";
        case KIRINKI_LANG_PL:   return "pl";
        case KIRINKI_LANG_ZH:   return "zh";
        case KIRINKI_LANG_JA:   return "ja";
        case KIRINKI_LANG_KO:   return "ko";
        case KIRINKI_LANG_AR:   return "ar";
        case KIRINKI_LANG_VI:   return "vi";
        default:                return nullptr;
    }
}

KIRINKI_API kirinki_language_t kirinki_language_from_code(const char* iso_code) {
    if (iso_code == nullptr || iso_code[0] == '\0') {
        return KIRINKI_LANG_AUTO;
    }
    std::string norm;
    for (const char* p = iso_code; *p != '\0'; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (std::isspace(c)) continue;
        if (*p == '-' || *p == '_') break;  // Accept BCP-47 tags like "en-US", "zh-Hans"
        norm.push_back(static_cast<char>(std::tolower(c)));
    }
    if (norm.empty() || norm == "auto") return KIRINKI_LANG_AUTO;
    if (norm == "en") return KIRINKI_LANG_EN;
    if (norm == "es") return KIRINKI_LANG_ES;
    if (norm == "fr") return KIRINKI_LANG_FR;
    if (norm == "de") return KIRINKI_LANG_DE;
    if (norm == "it") return KIRINKI_LANG_IT;
    if (norm == "pt") return KIRINKI_LANG_PT;
    if (norm == "pl") return KIRINKI_LANG_PL;
    if (norm == "zh") return KIRINKI_LANG_ZH;
    if (norm == "ja") return KIRINKI_LANG_JA;
    if (norm == "ko") return KIRINKI_LANG_KO;
    if (norm == "ar") return KIRINKI_LANG_AR;
    if (norm == "vi") return KIRINKI_LANG_VI;
    return KIRINKI_LANG_INVALID;
}

KIRINKI_API int32_t kirinki_language_prompt_token_id(kirinki_language_t lang) {
    switch (lang) {
        case KIRINKI_LANG_AUTO: return 21;
        case KIRINKI_LANG_EN:   return 62;
        case KIRINKI_LANG_ES:   return 169;
        case KIRINKI_LANG_FR:   return 69;
        case KIRINKI_LANG_DE:   return 76;
        case KIRINKI_LANG_IT:   return 97;
        case KIRINKI_LANG_PT:   return 149;
        case KIRINKI_LANG_PL:   return 148;
        case KIRINKI_LANG_ZH:   return 50;
        case KIRINKI_LANG_JA:   return 98;
        case KIRINKI_LANG_KO:   return 110;
        case KIRINKI_LANG_AR:   return 28;
        case KIRINKI_LANG_VI:   return 194;
        default:                return -1;
    }
}

/* ========================================================================== */
/* Result & String Deallocation                                               */
/* ========================================================================== */

KIRINKI_API void kirinki_result_free(kirinki_result_t* result) {
    if (result == nullptr) return;
    std::free(result->text);
    std::free(result->raw_text);
    std::free(result->token_ids);
    std::memset(result, 0, sizeof(*result));
}

KIRINKI_API void kirinki_edit_result_free(kirinki_edit_result_t* result) {
    if (result == nullptr) return;
    std::free(result->text);
    std::memset(result, 0, sizeof(*result));
}

KIRINKI_API void kirinki_string_free(char* str) {
    std::free(str);
}

/* ========================================================================== */
/* 1. Kirinki-Global C API                                                    */
/* ========================================================================== */

static kirinki_status_t open_global_from_kbin(
    kirinki::KbinFile&& kbin,
    const kirinki_config_t& cfg,
    kirinki_global_t** out_handle
) noexcept {
    try {
        auto handle = std::make_unique<kirinki_global>();
        std::string err;
        kirinki_status_t st = handle->runner.init(std::move(kbin), cfg, &err);
        if (st != KIRINKI_OK) {
            return set_err(st, err);
        }
        *out_handle = handle.release();
        return set_ok();
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory initializing Kirinki-Global");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_global_open(
    const char*             kbin_path,
    const kirinki_config_t* config,
    kirinki_global_t**      out_handle
) {
    if (kbin_path == nullptr || out_handle == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "kbin_path and out_handle must not be NULL");
    }
    *out_handle = nullptr;
    kirinki_config_t cfg{};
    kirinki_status_t st = validate_config(config, cfg);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::KbinFile kbin;
        std::string err;
        st = kirinki::KbinFile::open(kbin_path, cfg.use_mmap != 0u, cfg.verify_checksum != 0u, kbin, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        return open_global_from_kbin(std::move(kbin), cfg, out_handle);
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory opening Kirinki-Global");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_global_open_fd(
    int                     fd,
    uint64_t                byte_offset,
    uint64_t                byte_size,
    const kirinki_config_t* config,
    kirinki_global_t**      out_handle
) {
    if (fd < 0 || byte_size == 0u || out_handle == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid fd, byte_size, or out_handle");
    }
    *out_handle = nullptr;
    kirinki_config_t cfg{};
    kirinki_status_t st = validate_config(config, cfg);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::KbinFile kbin;
        std::string err;
        st = kirinki::KbinFile::open_fd(
            fd, byte_offset, byte_size, cfg.use_mmap != 0u, cfg.verify_checksum != 0u, kbin, &err
        );
        if (st != KIRINKI_OK) return set_err(st, err);
        return open_global_from_kbin(std::move(kbin), cfg, out_handle);
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory opening Kirinki-Global fd");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_global_open_memory(
    const void*             data,
    size_t                  size,
    const kirinki_config_t* config,
    kirinki_global_t**      out_handle
) {
    if (data == nullptr || size == 0u || out_handle == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "data, size, and out_handle must be valid");
    }
    *out_handle = nullptr;
    kirinki_config_t cfg{};
    kirinki_status_t st = validate_config(config, cfg);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::KbinFile kbin;
        std::string err;
        st = kirinki::KbinFile::open_memory(data, size, cfg.verify_checksum != 0u, kbin, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        return open_global_from_kbin(std::move(kbin), cfg, out_handle);
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory opening Kirinki-Global memory");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API void kirinki_global_destroy(kirinki_global_t* handle) {
    delete handle;
}

KIRINKI_API kirinki_status_t kirinki_global_memory_stats(
    const kirinki_global_t* handle,
    kirinki_memory_stats_t* out_stats
) {
    if (handle == nullptr || out_stats == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "handle and out_stats must not be NULL");
    }
    handle->runner.memory_stats(*out_stats);
    return set_ok();
}

KIRINKI_API kirinki_status_t kirinki_global_transcribe_f32(
    kirinki_global_t*               handle,
    const float*                    pcm_samples,
    size_t                          num_samples,
    const kirinki_global_options_t* options,
    kirinki_result_t*               out_result
) {
    if (handle == nullptr || out_result == nullptr || (num_samples > 0u && pcm_samples == nullptr)) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid arguments to kirinki_global_transcribe_f32");
    }
    kirinki_global_options_t opts{};
    kirinki_status_t st = validate_global_options(options, opts);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::GlobalRunResult res;
        std::string err;
        st = handle->runner.transcribe(pcm_samples, num_samples, opts, res, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        return populate_result(
            res.text, res.text, res.resolved_language, res.mode,
            res.audio_duration_sec, res.timings, res.num_chunks,
            res.token_ids, opts.return_token_ids != 0u, out_result
        );
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory during Kirinki-Global transcription");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_global_transcribe_i16(
    kirinki_global_t*               handle,
    const int16_t*                  pcm_samples,
    size_t                          num_samples,
    const kirinki_global_options_t* options,
    kirinki_result_t*               out_result
) {
    if (handle == nullptr || out_result == nullptr || (num_samples > 0u && pcm_samples == nullptr)) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid arguments to kirinki_global_transcribe_i16");
    }
    try {
        std::vector<float> f32;
        if (num_samples > 0u) convert_i16_to_f32(pcm_samples, num_samples, f32);
        return kirinki_global_transcribe_f32(
            handle, f32.empty() ? nullptr : f32.data(), num_samples, options, out_result
        );
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory converting i16 PCM");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_global_transcribe_chunk_f32(
    kirinki_global_t*  handle,
    const float*       pcm_samples,
    size_t             num_samples,
    kirinki_language_t language,
    kirinki_mode_t     mode,
    uint32_t           force_5s_window,
    uint32_t           return_token_ids,
    kirinki_result_t*  out_result
) {
    if (handle == nullptr || out_result == nullptr || (num_samples > 0u && pcm_samples == nullptr)) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid arguments to kirinki_global_transcribe_chunk_f32");
    }
    if (kirinki_language_prompt_token_id(language) < 0) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid kirinki_language_t");
    }
    if (mode != KIRINKI_MODE_CLEAN && mode != KIRINKI_MODE_VERBATIM) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid kirinki_mode_t");
    }

    try {
        kirinki::GlobalRunResult res;
        std::string err;
        kirinki_status_t st = handle->runner.transcribe_chunk(
            pcm_samples, num_samples, language, mode,
            force_5s_window != 0u, return_token_ids != 0u, res, &err
        );
        if (st != KIRINKI_OK) return set_err(st, err);
        return populate_result(
            res.text, res.text, res.resolved_language, res.mode,
            res.audio_duration_sec, res.timings, res.num_chunks,
            res.token_ids, return_token_ids != 0u, out_result
        );
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory during single-chunk decode");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

/* ========================================================================== */
/* 2. Kirinki-110M + Kirinki-Edit-14M C API                                   */
/* ========================================================================== */

static kirinki_status_t open_110m_from_kbin(
    kirinki::KbinFile&& kbin,
    const kirinki_config_t& cfg,
    kirinki_110m_t** out_handle
) noexcept {
    try {
        auto handle = std::make_unique<kirinki_110m>();
        std::string err;
        kirinki_status_t st = handle->runner.init(std::move(kbin), cfg, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        *out_handle = handle.release();
        return set_ok();
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory initializing Kirinki-110M");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_110m_open(
    const char*             kbin_path,
    const kirinki_config_t* config,
    kirinki_110m_t**        out_handle
) {
    if (kbin_path == nullptr || out_handle == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "kbin_path and out_handle must not be NULL");
    }
    *out_handle = nullptr;
    kirinki_config_t cfg{};
    kirinki_status_t st = validate_config(config, cfg);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::KbinFile kbin;
        std::string err;
        st = kirinki::KbinFile::open(kbin_path, cfg.use_mmap != 0u, cfg.verify_checksum != 0u, kbin, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        return open_110m_from_kbin(std::move(kbin), cfg, out_handle);
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory opening Kirinki-110M");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_110m_open_fd(
    int                     fd,
    uint64_t                byte_offset,
    uint64_t                byte_size,
    const kirinki_config_t* config,
    kirinki_110m_t**        out_handle
) {
    if (fd < 0 || byte_size == 0u || out_handle == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid fd, byte_size, or out_handle");
    }
    *out_handle = nullptr;
    kirinki_config_t cfg{};
    kirinki_status_t st = validate_config(config, cfg);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::KbinFile kbin;
        std::string err;
        st = kirinki::KbinFile::open_fd(
            fd, byte_offset, byte_size, cfg.use_mmap != 0u, cfg.verify_checksum != 0u, kbin, &err
        );
        if (st != KIRINKI_OK) return set_err(st, err);
        return open_110m_from_kbin(std::move(kbin), cfg, out_handle);
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory opening Kirinki-110M fd");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_110m_open_memory(
    const void*             data,
    size_t                  size,
    const kirinki_config_t* config,
    kirinki_110m_t**        out_handle
) {
    if (data == nullptr || size == 0u || out_handle == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "data, size, and out_handle must be valid");
    }
    *out_handle = nullptr;
    kirinki_config_t cfg{};
    kirinki_status_t st = validate_config(config, cfg);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::KbinFile kbin;
        std::string err;
        st = kirinki::KbinFile::open_memory(data, size, cfg.verify_checksum != 0u, kbin, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        return open_110m_from_kbin(std::move(kbin), cfg, out_handle);
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory opening Kirinki-110M memory");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API void kirinki_110m_destroy(kirinki_110m_t* handle) {
    delete handle;
}

KIRINKI_API kirinki_status_t kirinki_110m_memory_stats(
    const kirinki_110m_t*   handle,
    kirinki_memory_stats_t* out_stats
) {
    if (handle == nullptr || out_stats == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "handle and out_stats must not be NULL");
    }
    handle->runner.memory_stats(*out_stats);
    return set_ok();
}

KIRINKI_API kirinki_status_t kirinki_110m_transcribe_f32(
    kirinki_110m_t*               handle,
    const float*                  pcm_samples,
    size_t                        num_samples,
    const kirinki_110m_options_t* options,
    kirinki_result_t*             out_result
) {
    if (handle == nullptr || out_result == nullptr || (num_samples > 0u && pcm_samples == nullptr)) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid arguments to kirinki_110m_transcribe_f32");
    }
    kirinki_110m_options_t opts{};
    kirinki_status_t st = validate_110m_options(options, opts);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::En110mRunResult res;
        std::string err;
        st = handle->runner.transcribe(pcm_samples, num_samples, opts, res, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        return populate_result(
            res.text, res.raw_text, KIRINKI_LANG_EN, res.mode,
            res.audio_duration_sec, res.timings, res.num_chunks,
            res.token_ids, opts.return_token_ids != 0u, out_result
        );
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory during Kirinki-110M transcription");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_110m_transcribe_i16(
    kirinki_110m_t*               handle,
    const int16_t*                pcm_samples,
    size_t                        num_samples,
    const kirinki_110m_options_t* options,
    kirinki_result_t*             out_result
) {
    if (handle == nullptr || out_result == nullptr || (num_samples > 0u && pcm_samples == nullptr)) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid arguments to kirinki_110m_transcribe_i16");
    }
    try {
        std::vector<float> f32;
        if (num_samples > 0u) convert_i16_to_f32(pcm_samples, num_samples, f32);
        return kirinki_110m_transcribe_f32(
            handle, f32.empty() ? nullptr : f32.data(), num_samples, options, out_result
        );
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory converting i16 PCM");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

/* ========================================================================== */
/* 3. Standalone Kirinki-Edit-14M C API                                       */
/* ========================================================================== */

static kirinki_status_t open_edit_from_kbin(
    kirinki::KbinFile&& kbin,
    const kirinki_config_t& cfg,
    kirinki_edit_t** out_handle
) noexcept {
    try {
        auto handle = std::make_unique<kirinki_edit>();
        std::string err;
        kirinki_status_t st = handle->runner.init_standalone(std::move(kbin), cfg, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        *out_handle = handle.release();
        return set_ok();
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory initializing Kirinki-Edit-14M");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_edit_open(
    const char*             kbin_path,
    const kirinki_config_t* config,
    kirinki_edit_t**        out_handle
) {
    if (kbin_path == nullptr || out_handle == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "kbin_path and out_handle must not be NULL");
    }
    *out_handle = nullptr;
    kirinki_config_t cfg{};
    kirinki_status_t st = validate_config(config, cfg);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::KbinFile kbin;
        std::string err;
        st = kirinki::KbinFile::open(kbin_path, cfg.use_mmap != 0u, cfg.verify_checksum != 0u, kbin, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        return open_edit_from_kbin(std::move(kbin), cfg, out_handle);
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory opening Kirinki-Edit-14M");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_edit_open_fd(
    int                     fd,
    uint64_t                byte_offset,
    uint64_t                byte_size,
    const kirinki_config_t* config,
    kirinki_edit_t**        out_handle
) {
    if (fd < 0 || byte_size == 0u || out_handle == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "Invalid fd, byte_size, or out_handle");
    }
    *out_handle = nullptr;
    kirinki_config_t cfg{};
    kirinki_status_t st = validate_config(config, cfg);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::KbinFile kbin;
        std::string err;
        st = kirinki::KbinFile::open_fd(
            fd, byte_offset, byte_size, cfg.use_mmap != 0u, cfg.verify_checksum != 0u, kbin, &err
        );
        if (st != KIRINKI_OK) return set_err(st, err);
        return open_edit_from_kbin(std::move(kbin), cfg, out_handle);
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory opening Kirinki-Edit-14M fd");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API kirinki_status_t kirinki_edit_open_memory(
    const void*             data,
    size_t                  size,
    const kirinki_config_t* config,
    kirinki_edit_t**        out_handle
) {
    if (data == nullptr || size == 0u || out_handle == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "data, size, and out_handle must be valid");
    }
    *out_handle = nullptr;
    kirinki_config_t cfg{};
    kirinki_status_t st = validate_config(config, cfg);
    if (st != KIRINKI_OK) return st;

    try {
        kirinki::KbinFile kbin;
        std::string err;
        st = kirinki::KbinFile::open_memory(data, size, cfg.verify_checksum != 0u, kbin, &err);
        if (st != KIRINKI_OK) return set_err(st, err);
        return open_edit_from_kbin(std::move(kbin), cfg, out_handle);
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory opening Kirinki-Edit-14M memory");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

KIRINKI_API void kirinki_edit_destroy(kirinki_edit_t* handle) {
    delete handle;
}

KIRINKI_API kirinki_status_t kirinki_edit_memory_stats(
    const kirinki_edit_t*   handle,
    kirinki_memory_stats_t* out_stats
) {
    if (handle == nullptr || out_stats == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "handle and out_stats must not be NULL");
    }
    handle->runner.memory_stats(*out_stats);
    return set_ok();
}

KIRINKI_API kirinki_status_t kirinki_edit_run(
    kirinki_edit_t*        handle,
    const char*            input_utf8,
    float                  delete_threshold,
    uint32_t               apply_itn,
    kirinki_edit_result_t* out_result
) {
    if (handle == nullptr || input_utf8 == nullptr || out_result == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "handle, input_utf8, and out_result must not be NULL");
    }
    if (delete_threshold > 1.0f) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "delete_threshold must be <= 1.0");
    }

    try {
        kirinki::EditRunResult res;
        std::string err;
        kirinki_status_t st = handle->runner.run(
            input_utf8, delete_threshold, apply_itn != 0u, res, &err
        );
        if (st != KIRINKI_OK) return set_err(st, err);

        std::memset(out_result, 0, sizeof(*out_result));
        char* t_dup = dup_cstr(res.text);
        if (t_dup == nullptr) {
            return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Failed to allocate edit result text");
        }
        out_result->text = t_dup;
        out_result->edit_ms = res.edit_ms;
        out_result->itn_ms = res.itn_ms;
        out_result->num_chunks = res.num_chunks;
        out_result->guard_reverted = res.guard_reverted ? 1 : 0;
        return set_ok();
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory during Kirinki-Edit-14M run");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

/* ========================================================================== */
/* 4. Standalone Offline ITN v2 C API                                         */
/* ========================================================================== */

KIRINKI_API kirinki_status_t kirinki_itn_format(
    const char* input_utf8,
    char**      out_formatted_utf8
) {
    if (input_utf8 == nullptr || out_formatted_utf8 == nullptr) {
        return set_err_cstr(KIRINKI_ERR_INVALID_ARG, "input_utf8 and out_formatted_utf8 must not be NULL");
    }
    *out_formatted_utf8 = nullptr;
    try {
        std::string formatted = kirinki::format_offline_itn(input_utf8);
        char* dup = dup_cstr(formatted);
        if (dup == nullptr) {
            return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Failed to allocate ITN formatted string");
        }
        *out_formatted_utf8 = dup;
        return set_ok();
    } catch (const std::bad_alloc&) {
        return set_err_cstr(KIRINKI_ERR_OUT_OF_MEMORY, "Out of memory during Offline ITN");
    } catch (const std::exception& e) {
        return set_err_cstr(KIRINKI_ERR_INTERNAL, e.what());
    }
}

}  // extern "C"
