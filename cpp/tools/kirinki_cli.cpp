/*
 * kirinki_cli.cpp — Native CLI for Kirinki-Global, Kirinki-110M, Edit-14M, & Offline ITN v2
 *
 * Transcribes 16 kHz mono PCM16 WAV files, prints JSON or human-readable output,
 * verifies parity, and reports RTFx, per-stage timings, and OS clean/dirty RSS.
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kirinki.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/task_info.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace {

struct ProcessMemoryInfo {
    double rss_mib = 0.0;
    double phys_footprint_mib = 0.0;  // Dirty/anonymous footprint on macOS; RssAnon on Linux
    double file_backed_mib = 0.0;     // Clean file-backed RSS on Linux (if available)
};

ProcessMemoryInfo sample_process_memory() {
    ProcessMemoryInfo info{};
#if defined(__APPLE__)
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
        info.phys_footprint_mib = static_cast<double>(vm_info.phys_footprint) / (1024.0 * 1024.0);
        info.rss_mib = static_cast<double>(vm_info.resident_size) / (1024.0 * 1024.0);
        if (vm_info.resident_size > vm_info.phys_footprint) {
            info.file_backed_mib =
                static_cast<double>(vm_info.resident_size - vm_info.phys_footprint) / (1024.0 * 1024.0);
        }
    }
#elif defined(__linux__)
    std::ifstream st("/proc/self/status");
    std::string line;
    auto parse_kb = [](const std::string& l) -> double {
        size_t pos = l.find(':');
        if (pos == std::string::npos) return 0.0;
        return std::strtod(l.c_str() + pos + 1, nullptr) / 1024.0;
    };
    while (std::getline(st, line)) {
        if (line.rfind("VmRSS:", 0) == 0) info.rss_mib = parse_kb(line);
        else if (line.rfind("RssAnon:", 0) == 0) info.phys_footprint_mib = parse_kb(line);
        else if (line.rfind("RssFile:", 0) == 0) info.file_backed_mib = parse_kb(line);
    }
#endif
    return info;
}

bool load_wav_pcm16_mono_16k(const std::string& path, std::vector<float>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "Cannot open WAV file: " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff fsize = f.tellg();
    if (fsize < 44) {
        err = "WAV file shorter than 44 bytes";
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    if (!f.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        err = "Failed to read WAV file";
        return false;
    }
    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        err = "Not a RIFF/WAVE file";
        return false;
    }

    auto u16 = [&](size_t off) -> uint16_t {
        return static_cast<uint16_t>(buf[off] | (static_cast<uint16_t>(buf[off + 1]) << 8));
    };
    auto u32 = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(buf[off]) |
               (static_cast<uint32_t>(buf[off + 1]) << 8) |
               (static_cast<uint32_t>(buf[off + 2]) << 16) |
               (static_cast<uint32_t>(buf[off + 3]) << 24);
    };

    uint16_t audio_fmt = 1;
    uint16_t channels = 1;
    uint32_t sample_rate = 16000;
    uint16_t bits_per_sample = 16;
    size_t data_off = 0;
    size_t data_size = 0;

    size_t off = 12;
    while (off + 8 <= buf.size()) {
        const uint32_t csize = u32(off + 4);
        if (std::memcmp(buf.data() + off, "fmt ", 4) == 0 && csize >= 16 && off + 8 + csize <= buf.size()) {
            audio_fmt = u16(off + 8);
            channels = u16(off + 10);
            sample_rate = u32(off + 12);
            bits_per_sample = u16(off + 22);
        } else if (std::memcmp(buf.data() + off, "data", 4) == 0) {
            data_off = off + 8;
            data_size = std::min<size_t>(csize, buf.size() - data_off);
            break;
        }
        off += 8u + static_cast<size_t>(csize) + (csize & 1u);
    }

    if (data_off == 0) {
        err = "WAV missing data chunk";
        return false;
    }
    if (sample_rate != KIRINKI_SAMPLE_RATE || channels != 1 || audio_fmt != 1 || bits_per_sample != 16) {
        err = "Expected 16 kHz mono 16-bit PCM WAV (got sr=" + std::to_string(sample_rate) +
              " ch=" + std::to_string(channels) + " bits=" + std::to_string(bits_per_sample) + ")";
        return false;
    }

    const size_t n_samples = data_size / 2u;
    out.resize(n_samples);
    constexpr float kScale = 1.0f / 32768.0f;
    for (size_t i = 0; i < n_samples; ++i) {
        const int16_t s = static_cast<int16_t>(u16(data_off + i * 2u));
        out[i] = static_cast<float>(s) * kScale;
    }
    return true;
}

std::string json_escape(const char* s) {
    std::string out;
    if (s == nullptr) return out;
    for (; *s != '\0'; ++s) {
        switch (*s) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(*s); break;
        }
    }
    return out;
}

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage:\n"
        "  %s --model <global|110m|edit|itn> [options]\n\n"
        "Options:\n"
        "  --kbin <path>            Path to .kbin v1 model file (required for global/110m/edit)\n"
        "  --wav <path>             16 kHz mono PCM16 WAV file (can be repeated)\n"
        "  --text <utf8>            Input text (for --model edit or --model itn)\n"
        "  --lang <auto|en|...>     Language code for Kirinki-Global (default: auto)\n"
        "  --mode <clean|verbatim>  Transcript mode (default: clean)\n"
        "  --profile <15s|5s>       Deployment profile for Global (default: 15s)\n"
        "  --threads <N>            Worker threads (0 = auto)\n"
        "  --delete-threshold <f>   Edit-14M deletion threshold (default: 0.65)\n"
        "  --no-itn                 Disable Offline ITN v2\n"
        "  --no-edit                Disable Edit-14M on Kirinki-110M\n"
        "  --no-mmap                Load weights into heap instead of mmap\n"
        "  --scalar                 Force portable scalar ISA (KIRINKI_ISA_FORCE_SCALAR)\n"
        "  --verify-sha256          Verify full .kbin SHA-256 on open\n"
        "  --tokens                 Include emitted token IDs in output\n"
        "  --repeats <N>            Run each WAV N times for warm benchmarking (default: 1)\n"
        "  --json                   Emit machine-readable JSON lines\n"
        "  --isa                    Print host CPU / ISA info and exit\n",
        prog
    );
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_kind;
    std::string kbin_path;
    std::vector<std::string> wav_paths;
    std::string text_input;
    std::string lang_code = "auto";
    std::string mode_str = "clean";
    std::string profile_str = "15s";
    int32_t num_threads = 0;
    float delete_threshold = 0.0f;
    bool apply_itn = true;
    bool load_edit = true;
    bool use_mmap = true;
    bool force_scalar = false;
    bool verify_sha256 = false;
    bool return_tokens = false;
    bool json_out = false;
    bool show_isa = false;
    int repeats = 1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--model") model_kind = need_val("--model");
        else if (arg == "--kbin") kbin_path = need_val("--kbin");
        else if (arg == "--wav") wav_paths.emplace_back(need_val("--wav"));
        else if (arg == "--text") text_input = need_val("--text");
        else if (arg == "--lang") lang_code = need_val("--lang");
        else if (arg == "--mode") mode_str = need_val("--mode");
        else if (arg == "--profile") profile_str = need_val("--profile");
        else if (arg == "--threads") num_threads = std::atoi(need_val("--threads"));
        else if (arg == "--delete-threshold") delete_threshold = std::strtof(need_val("--delete-threshold"), nullptr);
        else if (arg == "--no-itn") apply_itn = false;
        else if (arg == "--no-edit") load_edit = false;
        else if (arg == "--no-mmap") use_mmap = false;
        else if (arg == "--scalar") force_scalar = true;
        else if (arg == "--verify-sha256") verify_sha256 = true;
        else if (arg == "--tokens") return_tokens = true;
        else if (arg == "--repeats") repeats = std::max(1, std::atoi(need_val("--repeats")));
        else if (arg == "--json") json_out = true;
        else if (arg == "--isa") show_isa = true;
        else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (show_isa) {
        kirinki_isa_info_t info{};
        kirinki_isa_info(&info);
        std::printf("kirinki v%s | isa=%s | compiled=0x%x detected=0x%x active=0x%x | cores=%u (perf=%u)\n",
                    kirinki_version(), info.isa_name, info.compiled_isa_flags,
                    info.detected_isa_flags, info.active_isa_flags,
                    info.cpu_cores_total, info.cpu_cores_perf);
        return 0;
    }

    if (model_kind.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    if (model_kind == "itn") {
        char* out = nullptr;
        kirinki_status_t st = kirinki_itn_format(text_input.c_str(), &out);
        if (st != KIRINKI_OK) {
            std::fprintf(stderr, "ITN error (%s): %s\n", kirinki_status_string(st), kirinki_last_error());
            return 1;
        }
        std::printf("%s\n", out);
        kirinki_string_free(out);
        return 0;
    }

    kirinki_config_t cfg = kirinki_config_default();
    cfg.profile = (profile_str == "5s") ? KIRINKI_PROFILE_KEYBOARD_RESIDENT_5S : KIRINKI_PROFILE_MAIN_APP_15S;
    cfg.num_threads = num_threads;
    cfg.use_mmap = use_mmap ? 1u : 0u;
    cfg.verify_checksum = verify_sha256 ? 1u : 0u;
    cfg.load_edit_model = load_edit ? 1u : 0u;
    cfg.delete_threshold = delete_threshold;
    cfg.apply_itn = apply_itn ? 1u : 0u;
    cfg.isa_override_mask = force_scalar ? KIRINKI_ISA_FORCE_SCALAR : 0u;

    const kirinki_mode_t mode = (mode_str == "verbatim") ? KIRINKI_MODE_VERBATIM : KIRINKI_MODE_CLEAN;

    if (model_kind == "edit") {
        kirinki_edit_t* handle = nullptr;
        kirinki_status_t st = kirinki_edit_open(kbin_path.c_str(), &cfg, &handle);
        if (st != KIRINKI_OK) {
            std::fprintf(stderr, "edit_open failed (%s): %s\n", kirinki_status_string(st), kirinki_last_error());
            return 1;
        }
        kirinki_edit_result_t res{};
        st = kirinki_edit_run(handle, text_input.c_str(), delete_threshold, apply_itn ? 1u : 0u, &res);
        if (st != KIRINKI_OK) {
            std::fprintf(stderr, "edit_run failed (%s): %s\n", kirinki_status_string(st), kirinki_last_error());
            kirinki_edit_destroy(handle);
            return 1;
        }
        if (json_out) {
            std::printf(
                "{\"text\":\"%s\",\"edit_ms\":%.3f,\"itn_ms\":%.3f,\"num_chunks\":%d,\"guard_reverted\":%d}\n",
                json_escape(res.text).c_str(), res.edit_ms, res.itn_ms, res.num_chunks, res.guard_reverted
            );
        } else {
            std::printf("%s\n[edit=%.2fms itn=%.2fms chunks=%d reverted=%d]\n",
                        res.text, res.edit_ms, res.itn_ms, res.num_chunks, res.guard_reverted);
        }
        kirinki_edit_result_free(&res);
        kirinki_edit_destroy(handle);
        return 0;
    }

    if (kbin_path.empty() || wav_paths.empty()) {
        std::fprintf(stderr, "--kbin and at least one --wav are required for %s\n", model_kind.c_str());
        return 2;
    }

    if (model_kind == "global") {
        const kirinki_language_t lang = kirinki_language_from_code(lang_code.c_str());
        if (lang == KIRINKI_LANG_INVALID) {
            std::fprintf(stderr, "Unsupported language code: %s\n", lang_code.c_str());
            return 2;
        }

        kirinki_global_t* handle = nullptr;
        kirinki_status_t st = kirinki_global_open(kbin_path.c_str(), &cfg, &handle);
        if (st != KIRINKI_OK) {
            std::fprintf(stderr, "global_open failed (%s): %s\n", kirinki_status_string(st), kirinki_last_error());
            return 1;
        }

        kirinki_global_options_t opts = kirinki_global_options_default();
        opts.language = lang;
        opts.mode = mode;
        opts.return_token_ids = return_tokens ? 1u : 0u;

        for (const auto& wp : wav_paths) {
            std::vector<float> pcm;
            std::string wav_err;
            if (!load_wav_pcm16_mono_16k(wp, pcm, wav_err)) {
                std::fprintf(stderr, "%s\n", wav_err.c_str());
                kirinki_global_destroy(handle);
                return 1;
            }
            for (int r = 0; r < repeats; ++r) {
                kirinki_result_t res{};
                st = kirinki_global_transcribe_f32(handle, pcm.data(), pcm.size(), &opts, &res);
                if (st != KIRINKI_OK) {
                    std::fprintf(stderr, "global_transcribe failed (%s): %s\n",
                                 kirinki_status_string(st), kirinki_last_error());
                    kirinki_global_destroy(handle);
                    return 1;
                }
                const double rtfx = (res.timings.total_ms > 0.0)
                    ? (res.audio_duration_sec * 1000.0 / res.timings.total_ms) : 0.0;
                kirinki_memory_stats_t mstats{};
                kirinki_global_memory_stats(handle, &mstats);
                const ProcessMemoryInfo pmem = sample_process_memory();

                if (json_out) {
                    std::printf(
                        "{\"wav\":\"%s\",\"text\":\"%s\",\"language\":\"%s\",\"mode\":\"%s\","
                        "\"audio_sec\":%.3f,\"mel_ms\":%.2f,\"encoder_ms\":%.2f,\"decoder_ms\":%.2f,"
                        "\"total_ms\":%.2f,\"rtfx\":%.2f,\"num_chunks\":%d,"
                        "\"mapped_mib\":%.2f,\"scratch_mib\":%.2f,\"peak_scratch_mib\":%.2f,"
                        "\"proc_rss_mib\":%.2f,\"proc_dirty_mib\":%.2f",
                        json_escape(wp.c_str()).c_str(), json_escape(res.text).c_str(),
                        kirinki_language_code(res.language), mode_str.c_str(),
                        res.audio_duration_sec, res.timings.mel_ms, res.timings.encoder_ms,
                        res.timings.decoder_ms, res.timings.total_ms, rtfx, res.num_chunks,
                        static_cast<double>(mstats.mapped_weight_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(mstats.scratch_heap_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(mstats.peak_scratch_bytes) / (1024.0 * 1024.0),
                        pmem.rss_mib, pmem.phys_footprint_mib
                    );
                    if (return_tokens) {
                        std::printf(",\"token_ids\":[");
                        for (size_t ti = 0; ti < res.num_token_ids; ++ti) {
                            std::printf("%s%d", ti ? "," : "", res.token_ids[ti]);
                        }
                        std::printf("]");
                    }
                    std::printf("}\n");
                } else {
                    std::printf(
                        "%s\n[lang=%s mode=%s dur=%.2fs total=%.1fms (mel=%.1f enc=%.1f dec=%.1f) "
                        "RTFx=%.2fx chunks=%d | mmap=%.1fMiB scratch=%.1fMiB dirty=%.1fMiB rss=%.1fMiB]\n",
                        res.text, kirinki_language_code(res.language), mode_str.c_str(),
                        res.audio_duration_sec, res.timings.total_ms, res.timings.mel_ms,
                        res.timings.encoder_ms, res.timings.decoder_ms, rtfx, res.num_chunks,
                        static_cast<double>(mstats.mapped_weight_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(mstats.scratch_heap_bytes) / (1024.0 * 1024.0),
                        pmem.phys_footprint_mib, pmem.rss_mib
                    );
                }
                kirinki_result_free(&res);
            }
        }
        kirinki_global_destroy(handle);
        return 0;
    }

    if (model_kind == "110m") {
        kirinki_110m_t* handle = nullptr;
        kirinki_status_t st = kirinki_110m_open(kbin_path.c_str(), &cfg, &handle);
        if (st != KIRINKI_OK) {
            std::fprintf(stderr, "110m_open failed (%s): %s\n", kirinki_status_string(st), kirinki_last_error());
            return 1;
        }

        kirinki_110m_options_t opts = kirinki_110m_options_default();
        opts.mode = mode;
        opts.delete_threshold = delete_threshold;
        opts.apply_itn = apply_itn ? 1 : 0;
        opts.return_token_ids = return_tokens ? 1u : 0u;

        for (const auto& wp : wav_paths) {
            std::vector<float> pcm;
            std::string wav_err;
            if (!load_wav_pcm16_mono_16k(wp, pcm, wav_err)) {
                std::fprintf(stderr, "%s\n", wav_err.c_str());
                kirinki_110m_destroy(handle);
                return 1;
            }
            for (int r = 0; r < repeats; ++r) {
                kirinki_result_t res{};
                st = kirinki_110m_transcribe_f32(handle, pcm.data(), pcm.size(), &opts, &res);
                if (st != KIRINKI_OK) {
                    std::fprintf(stderr, "110m_transcribe failed (%s): %s\n",
                                 kirinki_status_string(st), kirinki_last_error());
                    kirinki_110m_destroy(handle);
                    return 1;
                }
                const double rtfx = (res.timings.total_ms > 0.0)
                    ? (res.audio_duration_sec * 1000.0 / res.timings.total_ms) : 0.0;
                kirinki_memory_stats_t mstats{};
                kirinki_110m_memory_stats(handle, &mstats);
                const ProcessMemoryInfo pmem = sample_process_memory();

                if (json_out) {
                    std::printf(
                        "{\"wav\":\"%s\",\"text\":\"%s\",\"raw_text\":\"%s\",\"mode\":\"%s\","
                        "\"audio_sec\":%.3f,\"mel_ms\":%.2f,\"encoder_ms\":%.2f,\"decoder_ms\":%.2f,"
                        "\"edit_ms\":%.2f,\"itn_ms\":%.2f,\"total_ms\":%.2f,\"rtfx\":%.2f,\"num_chunks\":%d,"
                        "\"mapped_mib\":%.2f,\"scratch_mib\":%.2f,\"peak_scratch_mib\":%.2f,"
                        "\"proc_rss_mib\":%.2f,\"proc_dirty_mib\":%.2f",
                        json_escape(wp.c_str()).c_str(), json_escape(res.text).c_str(),
                        json_escape(res.raw_text).c_str(), mode_str.c_str(),
                        res.audio_duration_sec, res.timings.mel_ms, res.timings.encoder_ms,
                        res.timings.decoder_ms, res.timings.edit_ms, res.timings.itn_ms,
                        res.timings.total_ms, rtfx, res.num_chunks,
                        static_cast<double>(mstats.mapped_weight_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(mstats.scratch_heap_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(mstats.peak_scratch_bytes) / (1024.0 * 1024.0),
                        pmem.rss_mib, pmem.phys_footprint_mib
                    );
                    if (return_tokens) {
                        std::printf(",\"token_ids\":[");
                        for (size_t ti = 0; ti < res.num_token_ids; ++ti) {
                            std::printf("%s%d", ti ? "," : "", res.token_ids[ti]);
                        }
                        std::printf("]");
                    }
                    std::printf("}\n");
                } else {
                    std::printf(
                        "%s\n[raw=\"%s\" | dur=%.2fs total=%.1fms (mel=%.1f enc=%.1f dec=%.1f edit=%.1f itn=%.2f) "
                        "RTFx=%.2fx chunks=%d | mmap=%.1fMiB scratch=%.1fMiB dirty=%.1fMiB rss=%.1fMiB]\n",
                        res.text, res.raw_text, res.audio_duration_sec, res.timings.total_ms,
                        res.timings.mel_ms, res.timings.encoder_ms, res.timings.decoder_ms,
                        res.timings.edit_ms, res.timings.itn_ms, rtfx, res.num_chunks,
                        static_cast<double>(mstats.mapped_weight_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(mstats.scratch_heap_bytes) / (1024.0 * 1024.0),
                        pmem.phys_footprint_mib, pmem.rss_mib
                    );
                }
                kirinki_result_free(&res);
            }
        }
        kirinki_110m_destroy(handle);
        return 0;
    }

    std::fprintf(stderr, "Unknown --model: %s\n", model_kind.c_str());
    return 2;
}
