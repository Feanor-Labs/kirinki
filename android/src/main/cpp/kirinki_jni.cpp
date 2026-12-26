/*
 * kirinki_jni.cpp — Android & JVM JNI bridge for the Kirinki Portable C ABI (kirinki.h)
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include <jni.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "kirinki.h"

namespace {

constexpr const char* kClsLoadException = "ai/feanorlabs/kirinki/KirinkiLoadException";
constexpr const char* kClsInferenceException = "ai/feanorlabs/kirinki/KirinkiInferenceException";
constexpr const char* kClsTranscriptionResult = "ai/feanorlabs/kirinki/NativeTranscriptionResult";
constexpr const char* kClsEditResult = "ai/feanorlabs/kirinki/NativeEditResult";
constexpr const char* kClsIsaInfo = "ai/feanorlabs/kirinki/KirinkiIsaInfo";
constexpr const char* kClsLangIdentifier = "ai/feanorlabs/kirinki/KirinkiLanguageIdentifier";
constexpr const char* kClsCore12Language = "ai/feanorlabs/kirinki/Core12Language";

// Strict RFC-3629 UTF-8 -> UTF-16 conversion so supplementary Unicode characters
// (4-byte UTF-8 sequences such as CJK Ext-B or emoji) are never mangled by JNI Modified UTF-8.
jstring utf8_to_jstring(JNIEnv* env, const char* utf8) {
    if (utf8 == nullptr) {
        return env->NewString(reinterpret_cast<const jchar*>(u""), 0);
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(utf8);
    const size_t len = std::strlen(utf8);
    std::vector<jchar> u16;
    u16.reserve(len);

    size_t i = 0;
    while (i < len) {
        uint32_t cp = 0xFFFDu;
        const uint8_t b0 = bytes[i];
        if (b0 < 0x80u) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < len && (bytes[i + 1] & 0xC0u) == 0x80u) {
            uint32_t c = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(bytes[i + 1] & 0x3Fu);
            cp = (c >= 0x80u) ? c : 0xFFFDu;
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < len &&
                   (bytes[i + 1] & 0xC0u) == 0x80u && (bytes[i + 2] & 0xC0u) == 0x80u) {
            uint32_t c = ((uint32_t)(b0 & 0x0Fu) << 12) |
                         ((uint32_t)(bytes[i + 1] & 0x3Fu) << 6) |
                         (uint32_t)(bytes[i + 2] & 0x3Fu);
            cp = (c >= 0x800u && !(c >= 0xD800u && c <= 0xDFFFu)) ? c : 0xFFFDu;
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < len &&
                   (bytes[i + 1] & 0xC0u) == 0x80u &&
                   (bytes[i + 2] & 0xC0u) == 0x80u &&
                   (bytes[i + 3] & 0xC0u) == 0x80u) {
            uint32_t c = ((uint32_t)(b0 & 0x07u) << 18) |
                         ((uint32_t)(bytes[i + 1] & 0x3Fu) << 12) |
                         ((uint32_t)(bytes[i + 2] & 0x3Fu) << 6) |
                         (uint32_t)(bytes[i + 3] & 0x3Fu);
            cp = (c >= 0x10000u && c <= 0x10FFFFu) ? c : 0xFFFDu;
            i += 4;
        } else {
            i += 1;
        }

        if (cp <= 0xFFFFu) {
            u16.push_back(static_cast<jchar>(cp));
        } else {
            const uint32_t v = cp - 0x10000u;
            u16.push_back(static_cast<jchar>(0xD800u + (v >> 10)));
            u16.push_back(static_cast<jchar>(0xDC00u + (v & 0x3FFu)));
        }
    }

    const jchar* data_ptr = u16.empty() ? reinterpret_cast<const jchar*>(u"") : u16.data();
    return env->NewString(data_ptr, static_cast<jsize>(u16.size()));
}

// Strict UTF-16 -> RFC-3629 UTF-8 conversion avoiding JNI Modified UTF-8 pitfalls.
std::string jstring_to_utf8(JNIEnv* env, jstring jstr) {
    if (jstr == nullptr) return {};
    const jsize len = env->GetStringLength(jstr);
    if (len <= 0) return {};
    const jchar* chars = env->GetStringChars(jstr, nullptr);
    if (chars == nullptr) return {};

    std::string out;
    out.reserve(static_cast<size_t>(len) * 2u);
    jsize i = 0;
    while (i < len) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu && i + 1 < len) {
            const uint32_t lo = chars[i + 1];
            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                i += 2;
            } else {
                cp = 0xFFFDu;
                i += 1;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
            i += 1;
        } else {
            i += 1;
        }

        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    env->ReleaseStringChars(jstr, chars);
    return out;
}

void throw_kirinki_exception(
    JNIEnv* env,
    const char* exception_class,
    kirinki_status_t status,
    const char* fallback_detail = nullptr
) {
    if (env->ExceptionCheck()) return;

    const char* status_name = kirinki_status_string(status);
    const char* last_err = kirinki_last_error();
    std::string msg = status_name ? status_name : "KIRINKI_ERR";
    if (last_err != nullptr && last_err[0] != '\0') {
        msg += ": ";
        msg += last_err;
    } else if (fallback_detail != nullptr && fallback_detail[0] != '\0') {
        msg += ": ";
        msg += fallback_detail;
    }

    jclass cls = env->FindClass(exception_class);
    if (cls == nullptr) return;
    jmethodID ctor = env->GetMethodID(cls, "<init>", "(ILjava/lang/String;)V");
    if (ctor == nullptr) {
        env->DeleteLocalRef(cls);
        return;
    }
    jstring jmsg = utf8_to_jstring(env, msg.c_str());
    if (jmsg != nullptr) {
        jobject exc = env->NewObject(cls, ctor, static_cast<jint>(status), jmsg);
        if (exc != nullptr) {
            env->Throw(reinterpret_cast<jthrowable>(exc));
            env->DeleteLocalRef(exc);
        }
        env->DeleteLocalRef(jmsg);
    }
    env->DeleteLocalRef(cls);
}

struct ResultGuard {
    kirinki_result_t res{};
    ~ResultGuard() { kirinki_result_free(&res); }
};

struct EditResultGuard {
    kirinki_edit_result_t res{};
    ~EditResultGuard() { kirinki_edit_result_free(&res); }
};

bool parse_profile(JNIEnv* env, jint profile_id, kirinki_profile_t* out_profile) {
    if (profile_id == static_cast<jint>(KIRINKI_PROFILE_MAIN_APP_15S)) {
        *out_profile = KIRINKI_PROFILE_MAIN_APP_15S;
        return true;
    }
    if (profile_id == static_cast<jint>(KIRINKI_PROFILE_KEYBOARD_RESIDENT_5S)) {
        *out_profile = KIRINKI_PROFILE_KEYBOARD_RESIDENT_5S;
        return true;
    }
    throw_kirinki_exception(env, kClsLoadException, KIRINKI_ERR_INVALID_ARG, "Unknown deployment profile ID");
    return false;
}

bool parse_mode(JNIEnv* env, jstring mode_str, kirinki_mode_t* out_mode) {
    const std::string mode = jstring_to_utf8(env, mode_str);
    if (mode == "clean") {
        *out_mode = KIRINKI_MODE_CLEAN;
        return true;
    }
    if (mode == "verbatim") {
        *out_mode = KIRINKI_MODE_VERBATIM;
        return true;
    }
    throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Invalid transcript mode");
    return false;
}

bool parse_language(JNIEnv* env, jstring lang_str, kirinki_language_t* out_lang) {
    if (lang_str == nullptr) {
        *out_lang = KIRINKI_LANG_AUTO;
        return true;
    }
    const std::string code = jstring_to_utf8(env, lang_str);
    const kirinki_language_t lang = kirinki_language_from_code(code.c_str());
    if (lang == KIRINKI_LANG_INVALID) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Unsupported language code");
        return false;
    }
    *out_lang = lang;
    return true;
}

struct JniLidContext {
    JNIEnv* env = nullptr;
    jobject identifier = nullptr;
    jmethodID identify_mid = nullptr;
    jmethodID get_code_mid = nullptr;
};

kirinki_language_t jni_lid_trampoline(const char* chunk1_utf8, void* user_data) {
    auto* ctx = static_cast<JniLidContext*>(user_data);
    if (ctx == nullptr || ctx->env == nullptr || ctx->identifier == nullptr ||
        ctx->identify_mid == nullptr || ctx->get_code_mid == nullptr || chunk1_utf8 == nullptr) {
        return KIRINKI_LANG_AUTO;
    }
    JNIEnv* env = ctx->env;
    jstring jchunk = utf8_to_jstring(env, chunk1_utf8);
    if (jchunk == nullptr) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return KIRINKI_LANG_AUTO;
    }

    jobject lang_obj = env->CallObjectMethod(ctx->identifier, ctx->identify_mid, jchunk);
    env->DeleteLocalRef(jchunk);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        if (lang_obj != nullptr) env->DeleteLocalRef(lang_obj);
        return KIRINKI_LANG_AUTO;
    }
    if (lang_obj == nullptr) {
        return KIRINKI_LANG_AUTO;
    }

    auto jcode = static_cast<jstring>(env->CallObjectMethod(lang_obj, ctx->get_code_mid));
    env->DeleteLocalRef(lang_obj);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        if (jcode != nullptr) env->DeleteLocalRef(jcode);
        return KIRINKI_LANG_AUTO;
    }
    if (jcode == nullptr) {
        return KIRINKI_LANG_AUTO;
    }

    const std::string code = jstring_to_utf8(env, jcode);
    env->DeleteLocalRef(jcode);
    const kirinki_language_t resolved = kirinki_language_from_code(code.c_str());
    return (resolved == KIRINKI_LANG_INVALID) ? KIRINKI_LANG_AUTO : resolved;
}

bool prepare_lid_context(JNIEnv* env, jobject lid_obj, JniLidContext* out_ctx) {
    if (lid_obj == nullptr) return true;
    jclass lid_cls = env->FindClass(kClsLangIdentifier);
    if (lid_cls == nullptr) return false;
    jmethodID identify_mid = env->GetMethodID(
        lid_cls, "identify", "(Ljava/lang/String;)Lai/feanorlabs/kirinki/Core12Language;"
    );
    env->DeleteLocalRef(lid_cls);
    if (identify_mid == nullptr) return false;

    jclass lang_cls = env->FindClass(kClsCore12Language);
    if (lang_cls == nullptr) return false;
    jmethodID get_code_mid = env->GetMethodID(lang_cls, "getCode", "()Ljava/lang/String;");
    env->DeleteLocalRef(lang_cls);
    if (get_code_mid == nullptr) return false;

    out_ctx->env = env;
    out_ctx->identifier = lid_obj;
    out_ctx->identify_mid = identify_mid;
    out_ctx->get_code_mid = get_code_mid;
    return true;
}

jobject build_transcription_result(JNIEnv* env, const kirinki_result_t& res) {
    jclass cls = env->FindClass(kClsTranscriptionResult);
    if (cls == nullptr) return nullptr;
    jmethodID ctor = env->GetMethodID(
        cls,
        "<init>",
        "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;DDIDDDDD[I)V"
    );
    if (ctor == nullptr) {
        env->DeleteLocalRef(cls);
        return nullptr;
    }

    jstring jtext = utf8_to_jstring(env, res.text ? res.text : "");
    jstring jraw = utf8_to_jstring(env, res.raw_text ? res.raw_text : (res.text ? res.text : ""));
    const char* lang_cstr = kirinki_language_code(res.language);
    jstring jlang = utf8_to_jstring(env, lang_cstr ? lang_cstr : "auto");
    const char* mode_cstr = (res.mode == KIRINKI_MODE_VERBATIM) ? "verbatim" : "clean";
    jstring jmode = utf8_to_jstring(env, mode_cstr);

    const jsize ntoks = (res.token_ids != nullptr && res.num_token_ids > 0)
        ? static_cast<jsize>(res.num_token_ids)
        : 0;
    jintArray jtokens = env->NewIntArray(ntoks);
    if (jtokens != nullptr && ntoks > 0) {
        static_assert(sizeof(jint) == sizeof(int32_t), "jint must match int32_t");
        env->SetIntArrayRegion(jtokens, 0, ntoks, reinterpret_cast<const jint*>(res.token_ids));
    }

    jobject result_obj = nullptr;
    if (!env->ExceptionCheck() && jtext != nullptr && jraw != nullptr &&
        jlang != nullptr && jmode != nullptr && jtokens != nullptr) {
        result_obj = env->NewObject(
            cls,
            ctor,
            jtext,
            jraw,
            jlang,
            jmode,
            static_cast<jdouble>(res.audio_duration_sec),
            static_cast<jdouble>(res.timings.total_ms),
            static_cast<jint>(res.num_chunks),
            static_cast<jdouble>(res.timings.mel_ms),
            static_cast<jdouble>(res.timings.encoder_ms),
            static_cast<jdouble>(res.timings.decoder_ms),
            static_cast<jdouble>(res.timings.edit_ms),
            static_cast<jdouble>(res.timings.itn_ms),
            jtokens
        );
    }

    if (jtokens != nullptr) env->DeleteLocalRef(jtokens);
    if (jmode != nullptr) env->DeleteLocalRef(jmode);
    if (jlang != nullptr) env->DeleteLocalRef(jlang);
    if (jraw != nullptr) env->DeleteLocalRef(jraw);
    if (jtext != nullptr) env->DeleteLocalRef(jtext);
    env->DeleteLocalRef(cls);
    return result_obj;
}

jobject build_edit_result(JNIEnv* env, const kirinki_edit_result_t& res) {
    jclass cls = env->FindClass(kClsEditResult);
    if (cls == nullptr) return nullptr;
    jmethodID ctor = env->GetMethodID(cls, "<init>", "(Ljava/lang/String;DDIZ)V");
    if (ctor == nullptr) {
        env->DeleteLocalRef(cls);
        return nullptr;
    }
    jstring jtext = utf8_to_jstring(env, res.text ? res.text : "");
    jobject obj = nullptr;
    if (!env->ExceptionCheck() && jtext != nullptr) {
        obj = env->NewObject(
            cls,
            ctor,
            jtext,
            static_cast<jdouble>(res.edit_ms),
            static_cast<jdouble>(res.itn_ms),
            static_cast<jint>(res.num_chunks),
            static_cast<jboolean>(res.guard_reverted != 0 ? JNI_TRUE : JNI_FALSE)
        );
    }
    if (jtext != nullptr) env->DeleteLocalRef(jtext);
    env->DeleteLocalRef(cls);
    return obj;
}

jlongArray pack_memory_stats(JNIEnv* env, const kirinki_memory_stats_t& stats) {
    jlongArray arr = env->NewLongArray(3);
    if (arr == nullptr) return nullptr;
    const jlong vals[3] = {
        static_cast<jlong>(stats.mapped_weight_bytes),
        static_cast<jlong>(stats.scratch_heap_bytes),
        static_cast<jlong>(stats.peak_scratch_bytes),
    };
    env->SetLongArrayRegion(arr, 0, 3, vals);
    return arr;
}

}  // namespace

extern "C" {

/* ========================================================================== */
/* Diagnostics                                                                */
/* ========================================================================== */

JNIEXPORT jstring JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeVersion(JNIEnv* env, [[maybe_unused]] jclass clazz) {
    const char* ver = kirinki_version();
    return utf8_to_jstring(env, ver ? ver : "0.0.0");
}

JNIEXPORT jobject JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeIsaInfo(JNIEnv* env, [[maybe_unused]] jclass clazz) {
    kirinki_isa_info_t info{};
    info.struct_size = static_cast<uint32_t>(sizeof(kirinki_isa_info_t));
    const kirinki_status_t st = kirinki_isa_info(&info);
    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st, "kirinki_isa_info failed");
        return nullptr;
    }

    jclass cls = env->FindClass(kClsIsaInfo);
    if (cls == nullptr) return nullptr;
    jmethodID ctor = env->GetMethodID(cls, "<init>", "(IIIIILjava/lang/String;)V");
    if (ctor == nullptr) {
        env->DeleteLocalRef(cls);
        return nullptr;
    }
    jstring jname = utf8_to_jstring(env, info.isa_name ? info.isa_name : "unknown");
    jobject obj = nullptr;
    if (!env->ExceptionCheck() && jname != nullptr) {
        obj = env->NewObject(
            cls,
            ctor,
            static_cast<jint>(info.compiled_isa_flags),
            static_cast<jint>(info.detected_isa_flags),
            static_cast<jint>(info.active_isa_flags),
            static_cast<jint>(info.cpu_cores_total),
            static_cast<jint>(info.cpu_cores_perf),
            jname
        );
    }
    if (jname != nullptr) env->DeleteLocalRef(jname);
    env->DeleteLocalRef(cls);
    return obj;
}

/* ========================================================================== */
/* 1. Kirinki-Global                                                          */
/* ========================================================================== */

JNIEXPORT jlong JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeGlobalOpenPath(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jstring path,
    jint profile_id,
    jint num_threads,
    jboolean use_mmap,
    jboolean big_core_affinity,
    jboolean verify_checksum,
    jint isa_override_mask
) {
    if (path == nullptr) {
        throw_kirinki_exception(env, kClsLoadException, KIRINKI_ERR_INVALID_ARG, "Model path is null");
        return 0;
    }
    kirinki_config_t cfg = kirinki_config_default();
    if (!parse_profile(env, profile_id, &cfg.profile)) return 0;
    cfg.num_threads = static_cast<int32_t>(num_threads);
    cfg.use_mmap = use_mmap ? 1u : 0u;
    cfg.big_core_affinity = big_core_affinity ? 1u : 0u;
    cfg.verify_checksum = verify_checksum ? 1u : 0u;
    cfg.isa_override_mask = static_cast<uint32_t>(isa_override_mask);

    const std::string utf8_path = jstring_to_utf8(env, path);
    kirinki_global_t* handle = nullptr;
    const kirinki_status_t st = kirinki_global_open(utf8_path.c_str(), &cfg, &handle);
    if (st != KIRINKI_OK || handle == nullptr) {
        throw_kirinki_exception(env, kClsLoadException, st != KIRINKI_OK ? st : KIRINKI_ERR_INTERNAL);
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

JNIEXPORT jlong JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeGlobalOpenFd(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jint fd,
    jlong offset,
    jlong length,
    jint profile_id,
    jint num_threads,
    jboolean use_mmap,
    jboolean big_core_affinity,
    jboolean verify_checksum,
    jint isa_override_mask
) {
    if (fd < 0 || offset < 0 || length <= 0) {
        throw_kirinki_exception(env, kClsLoadException, KIRINKI_ERR_INVALID_ARG, "Invalid fd/offset/length");
        return 0;
    }
    kirinki_config_t cfg = kirinki_config_default();
    if (!parse_profile(env, profile_id, &cfg.profile)) return 0;
    cfg.num_threads = static_cast<int32_t>(num_threads);
    cfg.use_mmap = use_mmap ? 1u : 0u;
    cfg.big_core_affinity = big_core_affinity ? 1u : 0u;
    cfg.verify_checksum = verify_checksum ? 1u : 0u;
    cfg.isa_override_mask = static_cast<uint32_t>(isa_override_mask);

    kirinki_global_t* handle = nullptr;
    const kirinki_status_t st = kirinki_global_open_fd(
        static_cast<int>(fd),
        static_cast<uint64_t>(offset),
        static_cast<uint64_t>(length),
        &cfg,
        &handle
    );
    if (st != KIRINKI_OK || handle == nullptr) {
        throw_kirinki_exception(env, kClsLoadException, st != KIRINKI_OK ? st : KIRINKI_ERR_INTERNAL);
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

JNIEXPORT jobject JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeGlobalTranscribeFloat(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr,
    jfloatArray samples,
    jstring language_code,
    jstring mode_wire_value,
    jobject language_identifier,
    jboolean return_token_ids
) {
    auto* handle = reinterpret_cast<kirinki_global_t*>(handle_ptr);
    if (handle == nullptr || samples == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Null handle or samples");
        return nullptr;
    }

    kirinki_global_options_t opts = kirinki_global_options_default();
    if (!parse_language(env, language_code, &opts.language)) return nullptr;
    if (!parse_mode(env, mode_wire_value, &opts.mode)) return nullptr;
    opts.return_token_ids = return_token_ids ? 1u : 0u;

    JniLidContext lid_ctx{};
    if (language_identifier != nullptr) {
        if (!prepare_lid_context(env, language_identifier, &lid_ctx)) return nullptr;
        opts.lid_callback = &jni_lid_trampoline;
        opts.lid_user_data = &lid_ctx;
    }

    const jsize n = env->GetArrayLength(samples);
    jfloat* ptr = (n > 0) ? env->GetFloatArrayElements(samples, nullptr) : nullptr;
    if (n > 0 && ptr == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_OUT_OF_MEMORY, "Failed to pin float array");
        return nullptr;
    }

    ResultGuard guard;
    const kirinki_status_t st = kirinki_global_transcribe_f32(
        handle,
        reinterpret_cast<const float*>(ptr),
        static_cast<size_t>(n > 0 ? n : 0),
        &opts,
        &guard.res
    );
    if (ptr != nullptr) {
        env->ReleaseFloatArrayElements(samples, ptr, JNI_ABORT);
    }

    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st);
        return nullptr;
    }
    return build_transcription_result(env, guard.res);
}

JNIEXPORT jobject JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeGlobalTranscribePcm16(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr,
    jshortArray pcm16,
    jstring language_code,
    jstring mode_wire_value,
    jobject language_identifier,
    jboolean return_token_ids
) {
    auto* handle = reinterpret_cast<kirinki_global_t*>(handle_ptr);
    if (handle == nullptr || pcm16 == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Null handle or pcm16");
        return nullptr;
    }

    kirinki_global_options_t opts = kirinki_global_options_default();
    if (!parse_language(env, language_code, &opts.language)) return nullptr;
    if (!parse_mode(env, mode_wire_value, &opts.mode)) return nullptr;
    opts.return_token_ids = return_token_ids ? 1u : 0u;

    JniLidContext lid_ctx{};
    if (language_identifier != nullptr) {
        if (!prepare_lid_context(env, language_identifier, &lid_ctx)) return nullptr;
        opts.lid_callback = &jni_lid_trampoline;
        opts.lid_user_data = &lid_ctx;
    }

    const jsize n = env->GetArrayLength(pcm16);
    jshort* ptr = (n > 0) ? env->GetShortArrayElements(pcm16, nullptr) : nullptr;
    if (n > 0 && ptr == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_OUT_OF_MEMORY, "Failed to pin short array");
        return nullptr;
    }

    ResultGuard guard;
    const kirinki_status_t st = kirinki_global_transcribe_i16(
        handle,
        reinterpret_cast<const int16_t*>(ptr),
        static_cast<size_t>(n > 0 ? n : 0),
        &opts,
        &guard.res
    );
    if (ptr != nullptr) {
        env->ReleaseShortArrayElements(pcm16, ptr, JNI_ABORT);
    }

    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st);
        return nullptr;
    }
    return build_transcription_result(env, guard.res);
}

JNIEXPORT jobject JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeGlobalTranscribeChunkFloat(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr,
    jfloatArray samples,
    jstring language_code,
    jstring mode_wire_value,
    jboolean force_5s_window,
    jboolean return_token_ids
) {
    auto* handle = reinterpret_cast<kirinki_global_t*>(handle_ptr);
    if (handle == nullptr || samples == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Null handle or samples");
        return nullptr;
    }

    kirinki_language_t lang = KIRINKI_LANG_AUTO;
    kirinki_mode_t mode = KIRINKI_MODE_CLEAN;
    if (!parse_language(env, language_code, &lang)) return nullptr;
    if (!parse_mode(env, mode_wire_value, &mode)) return nullptr;

    const jsize n = env->GetArrayLength(samples);
    jfloat* ptr = (n > 0) ? env->GetFloatArrayElements(samples, nullptr) : nullptr;
    if (n > 0 && ptr == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_OUT_OF_MEMORY, "Failed to pin float array");
        return nullptr;
    }

    ResultGuard guard;
    const kirinki_status_t st = kirinki_global_transcribe_chunk_f32(
        handle,
        reinterpret_cast<const float*>(ptr),
        static_cast<size_t>(n > 0 ? n : 0),
        lang,
        mode,
        force_5s_window ? 1u : 0u,
        return_token_ids ? 1u : 0u,
        &guard.res
    );
    if (ptr != nullptr) {
        env->ReleaseFloatArrayElements(samples, ptr, JNI_ABORT);
    }

    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st);
        return nullptr;
    }
    return build_transcription_result(env, guard.res);
}

JNIEXPORT jlongArray JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeGlobalMemoryStats(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr
) {
    auto* handle = reinterpret_cast<kirinki_global_t*>(handle_ptr);
    if (handle == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Null handle");
        return nullptr;
    }
    kirinki_memory_stats_t stats{};
    const kirinki_status_t st = kirinki_global_memory_stats(handle, &stats);
    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st);
        return nullptr;
    }
    return pack_memory_stats(env, stats);
}

JNIEXPORT void JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeGlobalDestroy(
    [[maybe_unused]] JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr
) {
    auto* handle = reinterpret_cast<kirinki_global_t*>(handle_ptr);
    if (handle != nullptr) {
        kirinki_global_destroy(handle);
    }
}

/* ========================================================================== */
/* 2. Kirinki-110M + Kirinki-Edit-14M                                         */
/* ========================================================================== */

JNIEXPORT jlong JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_native110mOpenPath(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jstring path,
    jint profile_id,
    jint num_threads,
    jboolean use_mmap,
    jboolean big_core_affinity,
    jboolean verify_checksum,
    jboolean load_edit_model,
    jfloat delete_threshold,
    jboolean apply_itn,
    jint isa_override_mask
) {
    if (path == nullptr) {
        throw_kirinki_exception(env, kClsLoadException, KIRINKI_ERR_INVALID_ARG, "Model path is null");
        return 0;
    }
    kirinki_config_t cfg = kirinki_config_default();
    if (!parse_profile(env, profile_id, &cfg.profile)) return 0;
    cfg.num_threads = static_cast<int32_t>(num_threads);
    cfg.use_mmap = use_mmap ? 1u : 0u;
    cfg.big_core_affinity = big_core_affinity ? 1u : 0u;
    cfg.verify_checksum = verify_checksum ? 1u : 0u;
    cfg.load_edit_model = load_edit_model ? 1u : 0u;
    cfg.delete_threshold = static_cast<float>(delete_threshold);
    cfg.apply_itn = apply_itn ? 1u : 0u;
    cfg.isa_override_mask = static_cast<uint32_t>(isa_override_mask);

    const std::string utf8_path = jstring_to_utf8(env, path);
    kirinki_110m_t* handle = nullptr;
    const kirinki_status_t st = kirinki_110m_open(utf8_path.c_str(), &cfg, &handle);
    if (st != KIRINKI_OK || handle == nullptr) {
        throw_kirinki_exception(env, kClsLoadException, st != KIRINKI_OK ? st : KIRINKI_ERR_INTERNAL);
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

JNIEXPORT jlong JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_native110mOpenFd(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jint fd,
    jlong offset,
    jlong length,
    jint profile_id,
    jint num_threads,
    jboolean use_mmap,
    jboolean big_core_affinity,
    jboolean verify_checksum,
    jboolean load_edit_model,
    jfloat delete_threshold,
    jboolean apply_itn,
    jint isa_override_mask
) {
    if (fd < 0 || offset < 0 || length <= 0) {
        throw_kirinki_exception(env, kClsLoadException, KIRINKI_ERR_INVALID_ARG, "Invalid fd/offset/length");
        return 0;
    }
    kirinki_config_t cfg = kirinki_config_default();
    if (!parse_profile(env, profile_id, &cfg.profile)) return 0;
    cfg.num_threads = static_cast<int32_t>(num_threads);
    cfg.use_mmap = use_mmap ? 1u : 0u;
    cfg.big_core_affinity = big_core_affinity ? 1u : 0u;
    cfg.verify_checksum = verify_checksum ? 1u : 0u;
    cfg.load_edit_model = load_edit_model ? 1u : 0u;
    cfg.delete_threshold = static_cast<float>(delete_threshold);
    cfg.apply_itn = apply_itn ? 1u : 0u;
    cfg.isa_override_mask = static_cast<uint32_t>(isa_override_mask);

    kirinki_110m_t* handle = nullptr;
    const kirinki_status_t st = kirinki_110m_open_fd(
        static_cast<int>(fd),
        static_cast<uint64_t>(offset),
        static_cast<uint64_t>(length),
        &cfg,
        &handle
    );
    if (st != KIRINKI_OK || handle == nullptr) {
        throw_kirinki_exception(env, kClsLoadException, st != KIRINKI_OK ? st : KIRINKI_ERR_INTERNAL);
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

JNIEXPORT jobject JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_native110mTranscribeFloat(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr,
    jfloatArray samples,
    jstring mode_wire_value,
    jboolean apply_itn,
    jfloat delete_threshold,
    jboolean return_token_ids
) {
    auto* handle = reinterpret_cast<kirinki_110m_t*>(handle_ptr);
    if (handle == nullptr || samples == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Null handle or samples");
        return nullptr;
    }

    kirinki_110m_options_t opts = kirinki_110m_options_default();
    if (!parse_mode(env, mode_wire_value, &opts.mode)) return nullptr;
    opts.delete_threshold = static_cast<float>(delete_threshold);
    opts.apply_itn = apply_itn ? 1 : 0;
    opts.return_token_ids = return_token_ids ? 1u : 0u;

    const jsize n = env->GetArrayLength(samples);
    jfloat* ptr = (n > 0) ? env->GetFloatArrayElements(samples, nullptr) : nullptr;
    if (n > 0 && ptr == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_OUT_OF_MEMORY, "Failed to pin float array");
        return nullptr;
    }

    ResultGuard guard;
    const kirinki_status_t st = kirinki_110m_transcribe_f32(
        handle,
        reinterpret_cast<const float*>(ptr),
        static_cast<size_t>(n > 0 ? n : 0),
        &opts,
        &guard.res
    );
    if (ptr != nullptr) {
        env->ReleaseFloatArrayElements(samples, ptr, JNI_ABORT);
    }

    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st);
        return nullptr;
    }
    return build_transcription_result(env, guard.res);
}

JNIEXPORT jobject JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_native110mTranscribePcm16(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr,
    jshortArray pcm16,
    jstring mode_wire_value,
    jboolean apply_itn,
    jfloat delete_threshold,
    jboolean return_token_ids
) {
    auto* handle = reinterpret_cast<kirinki_110m_t*>(handle_ptr);
    if (handle == nullptr || pcm16 == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Null handle or pcm16");
        return nullptr;
    }

    kirinki_110m_options_t opts = kirinki_110m_options_default();
    if (!parse_mode(env, mode_wire_value, &opts.mode)) return nullptr;
    opts.delete_threshold = static_cast<float>(delete_threshold);
    opts.apply_itn = apply_itn ? 1 : 0;
    opts.return_token_ids = return_token_ids ? 1u : 0u;

    const jsize n = env->GetArrayLength(pcm16);
    jshort* ptr = (n > 0) ? env->GetShortArrayElements(pcm16, nullptr) : nullptr;
    if (n > 0 && ptr == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_OUT_OF_MEMORY, "Failed to pin short array");
        return nullptr;
    }

    ResultGuard guard;
    const kirinki_status_t st = kirinki_110m_transcribe_i16(
        handle,
        reinterpret_cast<const int16_t*>(ptr),
        static_cast<size_t>(n > 0 ? n : 0),
        &opts,
        &guard.res
    );
    if (ptr != nullptr) {
        env->ReleaseShortArrayElements(pcm16, ptr, JNI_ABORT);
    }

    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st);
        return nullptr;
    }
    return build_transcription_result(env, guard.res);
}

JNIEXPORT jlongArray JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_native110mMemoryStats(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr
) {
    auto* handle = reinterpret_cast<kirinki_110m_t*>(handle_ptr);
    if (handle == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Null handle");
        return nullptr;
    }
    kirinki_memory_stats_t stats{};
    const kirinki_status_t st = kirinki_110m_memory_stats(handle, &stats);
    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st);
        return nullptr;
    }
    return pack_memory_stats(env, stats);
}

JNIEXPORT void JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_native110mDestroy(
    [[maybe_unused]] JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr
) {
    auto* handle = reinterpret_cast<kirinki_110m_t*>(handle_ptr);
    if (handle != nullptr) {
        kirinki_110m_destroy(handle);
    }
}

/* ========================================================================== */
/* 3. Standalone Kirinki-Edit-14M                                             */
/* ========================================================================== */

JNIEXPORT jlong JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeEditOpenPath(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jstring path,
    jint num_threads,
    jboolean use_mmap,
    jboolean big_core_affinity,
    jboolean verify_checksum,
    jfloat delete_threshold,
    jint isa_override_mask
) {
    if (path == nullptr) {
        throw_kirinki_exception(env, kClsLoadException, KIRINKI_ERR_INVALID_ARG, "Model path is null");
        return 0;
    }
    kirinki_config_t cfg = kirinki_config_default();
    cfg.num_threads = static_cast<int32_t>(num_threads);
    cfg.use_mmap = use_mmap ? 1u : 0u;
    cfg.big_core_affinity = big_core_affinity ? 1u : 0u;
    cfg.verify_checksum = verify_checksum ? 1u : 0u;
    cfg.delete_threshold = static_cast<float>(delete_threshold);
    cfg.isa_override_mask = static_cast<uint32_t>(isa_override_mask);

    const std::string utf8_path = jstring_to_utf8(env, path);
    kirinki_edit_t* handle = nullptr;
    const kirinki_status_t st = kirinki_edit_open(utf8_path.c_str(), &cfg, &handle);
    if (st != KIRINKI_OK || handle == nullptr) {
        throw_kirinki_exception(env, kClsLoadException, st != KIRINKI_OK ? st : KIRINKI_ERR_INTERNAL);
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

JNIEXPORT jlong JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeEditOpenFd(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jint fd,
    jlong offset,
    jlong length,
    jint num_threads,
    jboolean use_mmap,
    jboolean big_core_affinity,
    jboolean verify_checksum,
    jfloat delete_threshold,
    jint isa_override_mask
) {
    if (fd < 0 || offset < 0 || length <= 0) {
        throw_kirinki_exception(env, kClsLoadException, KIRINKI_ERR_INVALID_ARG, "Invalid fd/offset/length");
        return 0;
    }
    kirinki_config_t cfg = kirinki_config_default();
    cfg.num_threads = static_cast<int32_t>(num_threads);
    cfg.use_mmap = use_mmap ? 1u : 0u;
    cfg.big_core_affinity = big_core_affinity ? 1u : 0u;
    cfg.verify_checksum = verify_checksum ? 1u : 0u;
    cfg.delete_threshold = static_cast<float>(delete_threshold);
    cfg.isa_override_mask = static_cast<uint32_t>(isa_override_mask);

    kirinki_edit_t* handle = nullptr;
    const kirinki_status_t st = kirinki_edit_open_fd(
        static_cast<int>(fd),
        static_cast<uint64_t>(offset),
        static_cast<uint64_t>(length),
        &cfg,
        &handle
    );
    if (st != KIRINKI_OK || handle == nullptr) {
        throw_kirinki_exception(env, kClsLoadException, st != KIRINKI_OK ? st : KIRINKI_ERR_INTERNAL);
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

JNIEXPORT jobject JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeEditRun(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr,
    jstring text,
    jfloat delete_threshold,
    jboolean apply_itn
) {
    auto* handle = reinterpret_cast<kirinki_edit_t*>(handle_ptr);
    if (handle == nullptr || text == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Null handle or text");
        return nullptr;
    }
    const std::string utf8_in = jstring_to_utf8(env, text);
    EditResultGuard guard;
    const kirinki_status_t st = kirinki_edit_run(
        handle,
        utf8_in.c_str(),
        static_cast<float>(delete_threshold),
        apply_itn ? 1u : 0u,
        &guard.res
    );
    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st);
        return nullptr;
    }
    return build_edit_result(env, guard.res);
}

JNIEXPORT jlongArray JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeEditMemoryStats(
    JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr
) {
    auto* handle = reinterpret_cast<kirinki_edit_t*>(handle_ptr);
    if (handle == nullptr) {
        throw_kirinki_exception(env, kClsInferenceException, KIRINKI_ERR_INVALID_ARG, "Null handle");
        return nullptr;
    }
    kirinki_memory_stats_t stats{};
    const kirinki_status_t st = kirinki_edit_memory_stats(handle, &stats);
    if (st != KIRINKI_OK) {
        throw_kirinki_exception(env, kClsInferenceException, st);
        return nullptr;
    }
    return pack_memory_stats(env, stats);
}

JNIEXPORT void JNICALL
Java_ai_feanorlabs_kirinki_KirinkiNativeBridge_nativeEditDestroy(
    [[maybe_unused]] JNIEnv* env,
    [[maybe_unused]] jclass clazz,
    jlong handle_ptr
) {
    auto* handle = reinterpret_cast<kirinki_edit_t*>(handle_ptr);
    if (handle != nullptr) {
        kirinki_edit_destroy(handle);
    }
}

}  // extern "C"
