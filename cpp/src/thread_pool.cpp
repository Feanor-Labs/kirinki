/*
 * thread_pool.cpp — Runtime ARM64/x86 ISA detection and persistent pthread worker pool
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#include <sys/auxv.h>
#if defined(__aarch64__)
#include <asm/hwcap.h>
#endif
#endif

namespace kirinki {

namespace {

inline void cpu_relax() noexcept {
#if defined(__aarch64__)
    // ISB stalls the pipeline briefly at much lower power/coherency cost than YIELD
    // (which executes as a 1-cycle NOP on Apple Silicon and several Cortex-X cores).
    asm volatile("isb" ::: "memory");
#elif defined(__arm__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

#if defined(__APPLE__)
bool sysctl_bool(const char* name) noexcept {
    int val = 0;
    size_t sz = sizeof(val);
    if (::sysctlbyname(name, &val, &sz, nullptr, 0) == 0) {
        return val != 0;
    }
    return false;
}

uint32_t sysctl_u32(const char* name) noexcept {
    uint32_t val = 0;
    size_t sz = sizeof(val);
    if (::sysctlbyname(name, &val, &sz, nullptr, 0) == 0) {
        return val;
    }
    return 0u;
}
#endif

#if defined(__linux__) || defined(__ANDROID__)
thread_local const ThreadPool* g_active_affinity_pool = nullptr;

bool intersect_cpu_set(
    const cpu_set_t& caller_set,
    const std::vector<int>& target_cpus,
    cpu_set_t& out_effective
) noexcept {
    CPU_ZERO(&out_effective);
    int matched = 0;
    for (int cpu : target_cpus) {
        if (cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &caller_set)) {
            CPU_SET(cpu, &out_effective);
            ++matched;
        }
    }
    return matched > 0;
}

bool cpu_sets_equal(const cpu_set_t& a, const cpu_set_t& b) noexcept {
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (CPU_ISSET(i, &a) != CPU_ISSET(i, &b)) {
            return false;
        }
    }
    return true;
}

struct LinuxCpuTopology {
    std::vector<int> perf_ids;
    std::vector<int> top_cluster_ids;
};

const LinuxCpuTopology& cached_linux_topology() {
    static const LinuxCpuTopology topo = []() -> LinuxCpuTopology {
        LinuxCpuTopology out;
        const long onln = ::sysconf(_SC_NPROCESSORS_ONLN);
        const long conf = ::sysconf(_SC_NPROCESSORS_CONF);
        const long max_n = std::max<long>(1, std::max(onln, conf));
        const uint32_t scan_count = static_cast<uint32_t>(std::min<long>(max_n, static_cast<long>(CPU_SETSIZE)));
        std::vector<uint64_t> freqs(scan_count, 0u);
        for (uint32_t i = 0; i < scan_count; ++i) {
            char path[128];
            std::snprintf(
                path, sizeof(path),
                "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", i);
            std::ifstream f(path);
            uint64_t khz = 0u;
            if (f >> khz && khz > 0u) {
                freqs[i] = khz;
            }
        }
        out.perf_ids        = select_perf_core_ids_from_freqs(freqs);
        out.top_cluster_ids = select_top_perf_cluster_from_freqs(freqs);
        return out;
    }();
    return topo;
}
#endif

} // namespace

/* ========================================================================== */
/* Runtime ISA Detection & Core Topology                                      */
/* ========================================================================== */

uint32_t compiled_isa_flags() noexcept {
    uint32_t flags = KIRINKI_ISA_SCALAR;
#if defined(__aarch64__) || defined(_M_ARM64)
    flags |= KIRINKI_ISA_ARM_NEON;
    // On Clang/GCC AArch64 we compile ARMv8.2 FP16 and DotProd kernels via per-function
    // target attributes so a single -march=armv8-a binary runs safely on ARMv8.0 and
    // dispatches to FP16/DotProd on ARMv8.2+ CPUs without SIGILL.
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)
    flags |= KIRINKI_ISA_ARM_FP16;
#endif
#if defined(__ARM_FEATURE_DOTPROD) || defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)
    flags |= KIRINKI_ISA_ARM_DOTPROD;
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    flags |= KIRINKI_ISA_ARM_I8MM;
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX2__)
    flags |= KIRINKI_ISA_X86_AVX2;
#endif
#if defined(__F16C__)
    flags |= KIRINKI_ISA_X86_F16C;
#endif
#if defined(__AVX512F__)
    flags |= KIRINKI_ISA_X86_AVX512;
#endif
#elif defined(__wasm_simd128__)
    flags |= KIRINKI_ISA_WASM_SIMD128;
#endif
    return flags;
}

uint32_t detected_isa_flags() noexcept {
    static const uint32_t cached = []() -> uint32_t {
        uint32_t flags = KIRINKI_ISA_SCALAR;
#if defined(__aarch64__) || defined(_M_ARM64)
        flags |= KIRINKI_ISA_ARM_NEON;
#if defined(__linux__) || defined(__ANDROID__)
        const unsigned long hwcap = ::getauxval(AT_HWCAP);
#ifdef HWCAP_ASIMD
        if ((hwcap & HWCAP_ASIMD) == 0ul) {
            flags &= ~static_cast<uint32_t>(KIRINKI_ISA_ARM_NEON);
        }
#endif
#ifdef HWCAP_ASIMDHP
        constexpr unsigned long kFp16Cap = HWCAP_ASIMDHP;
#else
        constexpr unsigned long kFp16Cap = (1ul << 10u);
#endif
        if ((hwcap & kFp16Cap) != 0ul) {
            flags |= KIRINKI_ISA_ARM_FP16;
        }
#ifdef HWCAP_ASIMDDP
        constexpr unsigned long kDpCap = HWCAP_ASIMDDP;
#else
        constexpr unsigned long kDpCap = (1ul << 20u);
#endif
        if ((hwcap & kDpCap) != 0ul) {
            flags |= KIRINKI_ISA_ARM_DOTPROD;
        }
#ifdef AT_HWCAP2
        const unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
#ifdef HWCAP2_I8MM
        constexpr unsigned long kI8mmCap = HWCAP2_I8MM;
#else
        constexpr unsigned long kI8mmCap = (1ul << 13u);
#endif
        if ((hwcap2 & kI8mmCap) != 0ul) {
            flags |= KIRINKI_ISA_ARM_I8MM;
        }
#endif
#elif defined(__APPLE__)
        if (sysctl_bool("hw.optional.arm.FEAT_FP16") ||
            sysctl_bool("hw.optional.neon_fp16")
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            || true
#endif
        ) {
            flags |= KIRINKI_ISA_ARM_FP16;
        }
        if (sysctl_bool("hw.optional.arm.FEAT_DotProd")) {
            flags |= KIRINKI_ISA_ARM_DOTPROD;
        }
        if (sysctl_bool("hw.optional.arm.FEAT_I8MM")) {
            flags |= KIRINKI_ISA_ARM_I8MM;
        }
#else
        // Conservative fallback for unknown ARM64 OS: trust compile-time features.
        flags = compiled_isa_flags();
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx2")) flags |= KIRINKI_ISA_X86_AVX2;
        if (__builtin_cpu_supports("f16c")) flags |= KIRINKI_ISA_X86_F16C;
        if (__builtin_cpu_supports("avx512f")) flags |= KIRINKI_ISA_X86_AVX512;
#else
        flags = compiled_isa_flags();
#endif
#elif defined(__wasm_simd128__)
        flags |= KIRINKI_ISA_WASM_SIMD128;
#endif
        return flags;
    }();
    return cached;
}

uint32_t active_isa_flags(uint32_t isa_override_mask) noexcept {
    if ((isa_override_mask & KIRINKI_ISA_FORCE_SCALAR) != 0u) {
        return KIRINKI_ISA_SCALAR;
    }
    const uint32_t avail = compiled_isa_flags() & detected_isa_flags();
    if (isa_override_mask == 0u) {
        return avail;
    }
    return avail & isa_override_mask;
}

const char* isa_flags_name(uint32_t flags) noexcept {
    if ((flags & KIRINKI_ISA_ARM_NEON) != 0u) {
        if ((flags & KIRINKI_ISA_ARM_FP16) != 0u) {
            if ((flags & KIRINKI_ISA_ARM_DOTPROD) != 0u) {
                return "arm64-neon-fp16-dotprod";
            }
            return "arm64-neon-fp16";
        }
        return "arm64-neon-v8.0";
    }
    if ((flags & KIRINKI_ISA_X86_AVX512) != 0u) return "x86_64-avx512";
    if ((flags & KIRINKI_ISA_X86_AVX2) != 0u)   return "x86_64-avx2";
    if ((flags & KIRINKI_ISA_WASM_SIMD128) != 0u) return "wasm-simd128";
    return "scalar";
}

uint32_t detect_cpu_cores_total() noexcept {
    long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? static_cast<uint32_t>(n) : 1u;
}

std::vector<int> select_perf_core_ids_from_freqs(const std::vector<uint64_t>& max_freqs_khz) {
    std::vector<int> perf_ids;
    uint64_t max_freq = 0u;
    uint64_t min_freq = ~uint64_t{0u};
    uint32_t found = 0u;

    for (uint64_t khz : max_freqs_khz) {
        if (khz > 0u) {
            max_freq = std::max(max_freq, khz);
            min_freq = std::min(min_freq, khz);
            ++found;
        }
    }

    if (found == 0u || max_freq <= min_freq) {
        return perf_ids;
    }

    // Big/prime cluster threshold: >= 75% of max frequency catches 1+4+2, 1+5+2, 1+3+4, and 2+6 SoCs.
    const uint64_t threshold = (max_freq * 3u) / 4u;
    for (size_t i = 0; i < max_freqs_khz.size(); ++i) {
        if (max_freqs_khz[i] >= threshold) {
            perf_ids.push_back(static_cast<int>(i));
        }
    }

    // Sort by descending cpuinfo_max_freq (Prime first, then Big), ascending CPU ID within a tier.
    std::sort(perf_ids.begin(), perf_ids.end(), [&](int a, int b) {
        const uint64_t fa = max_freqs_khz[static_cast<size_t>(a)];
        const uint64_t fb = max_freqs_khz[static_cast<size_t>(b)];
        if (fa != fb) return fa > fb;
        return a < b;
    });
    return perf_ids;
}

std::vector<int> select_top_perf_cluster_from_freqs(const std::vector<uint64_t>& max_freqs_khz) {
    std::vector<int> top_ids;
    uint64_t max_freq = 0u;
    uint64_t min_freq = ~uint64_t{0u};
    uint32_t found = 0u;

    for (uint64_t khz : max_freqs_khz) {
        if (khz > 0u) {
            max_freq = std::max(max_freq, khz);
            min_freq = std::min(min_freq, khz);
            ++found;
        }
    }

    if (found == 0u || max_freq <= min_freq) {
        return top_ids;
    }

    for (size_t i = 0; i < max_freqs_khz.size(); ++i) {
        if (max_freqs_khz[i] == max_freq) {
            top_ids.push_back(static_cast<int>(i));
        }
    }
    return top_ids;
}

std::vector<int> resolve_pin_cores(
    int32_t num_threads,
    bool big_core_affinity,
    const std::vector<int>& perf_ids,
    const std::vector<int>& top_cluster_ids
) {
    if (!big_core_affinity || perf_ids.empty() || num_threads <= 0) {
        return {};
    }
    // Never pin >perf_ids.size() threads onto a smaller perf cluster (prevents severe oversubscription).
    if (static_cast<size_t>(num_threads) > perf_ids.size()) {
        return {};
    }
    if (num_threads == 1 && !top_cluster_ids.empty()) {
        return top_cluster_ids;
    }
    return perf_ids;
}

int32_t resolve_default_threads(
    int32_t requested_threads,
    WorkloadProfile profile,
    uint32_t total_cores,
    uint32_t perf_cores,
    bool is_linux_heterogeneous
) noexcept {
    if (requested_threads > 0) {
        return std::clamp<int32_t>(requested_threads, 1, 64);
    }

    const uint32_t safe_total = std::max<uint32_t>(1u, total_cores);
    const uint32_t base = (perf_cores > 0u) ? perf_cores : safe_total;

    if (is_linux_heterogeneous && perf_cores > 0u && perf_cores < safe_total) {
        switch (profile) {
            case WorkloadProfile::kGlobalAsr: {
                // Leave 1 spare perf core for Android UI/system threads on >=4-perf SoCs.
                const uint32_t chosen = (perf_cores >= 4u) ? (perf_cores - 1u) : perf_cores;
                return static_cast<int32_t>(std::clamp<uint32_t>(chosen, 1u, 8u));
            }
            case WorkloadProfile::kEn110mAsr: {
                const uint32_t chosen = std::min<uint32_t>(perf_cores, 3u);
                return static_cast<int32_t>(std::clamp<uint32_t>(chosen, 1u, 8u));
            }
            case WorkloadProfile::kEditTagger:
                return 1;
            case WorkloadProfile::kGeneral:
            default:
                return static_cast<int32_t>(std::clamp<uint32_t>(base, 1u, 8u));
        }
    }

    return static_cast<int32_t>(std::clamp<uint32_t>(base, 1u, 8u));
}

int32_t default_threads_for_workload(
    int32_t requested_threads,
    WorkloadProfile profile
) noexcept {
    if (requested_threads > 0) {
        return std::clamp<int32_t>(requested_threads, 1, 64);
    }
    const uint32_t total = detect_cpu_cores_total();
    const uint32_t perf  = detect_cpu_cores_perf();
#if defined(__linux__) || defined(__ANDROID__)
    const bool linux_hetero = (perf > 0u && perf < total);
#else
    const bool linux_hetero = false;
#endif
    return resolve_default_threads(requested_threads, profile, total, perf, linux_hetero);
}

std::vector<int> detect_perf_core_ids() {
#if defined(__linux__) || defined(__ANDROID__)
    return cached_linux_topology().perf_ids;
#else
    return {};
#endif
}

uint32_t detect_cpu_cores_perf() noexcept {
#if defined(__APPLE__)
    const uint32_t perf = sysctl_u32("hw.perflevel0.physicalcpu");
    if (perf > 0u) return perf;
    return detect_cpu_cores_total();
#elif defined(__linux__) || defined(__ANDROID__)
    const auto ids = detect_perf_core_ids();
    return static_cast<uint32_t>(ids.size());
#else
    return 0u;
#endif
}

kirinki_status_t fill_isa_info(kirinki_isa_info_t* out_info, uint32_t isa_override_mask) noexcept {
    if (!out_info) return KIRINKI_ERR_INVALID_ARG;
    out_info->struct_size        = static_cast<uint32_t>(sizeof(kirinki_isa_info_t));
    out_info->compiled_isa_flags = compiled_isa_flags();
    out_info->detected_isa_flags = detected_isa_flags();
    out_info->active_isa_flags   = active_isa_flags(isa_override_mask);
    out_info->cpu_cores_total    = detect_cpu_cores_total();
    out_info->cpu_cores_perf     = detect_cpu_cores_perf();
    out_info->isa_name           = isa_flags_name(out_info->active_isa_flags);
    return KIRINKI_OK;
}

/* ========================================================================== */
/* ThreadPool::ScopedPerfAffinity                                             */
/* ========================================================================== */

#if defined(__linux__) || defined(__ANDROID__)
ThreadPool::ScopedPerfAffinity::ScopedPerfAffinity(const ThreadPool* pool) noexcept {
    if (pool == nullptr || !pool->has_pin_cores()) {
        return;
    }
    if (g_active_affinity_pool == pool) {
        return;
    }
    prev_pool_ = g_active_affinity_pool;
    g_active_affinity_pool = pool;
    pushed_scope_ = true;

    CPU_ZERO(&prev_mask_);
    if (::sched_getaffinity(0, sizeof(prev_mask_), &prev_mask_) != 0) {
        return;
    }

    cpu_set_t effective;
    bool has_effective = intersect_cpu_set(prev_mask_, pool->pin_cores_, effective);
    if (!has_effective && !pool->fallback_pin_cores_.empty()) {
        has_effective = intersect_cpu_set(prev_mask_, pool->fallback_pin_cores_, effective);
    }
    if (!has_effective) {
        return;
    }

    // On Linux/Android big.LITTLE (e.g., sched_pixel on Tensor G6 where Prime is
    // 2.71x faster than Big), moving tid=0 from a Little core directly to the shared
    // perf mask {2..6} lands on the lowest-numbered Big core (cpu2, 394 MHz min OPP)
    // via select_fallback_rq() -> cpumask_first_and(). Seed tid=0 onto the top-freq
    // Prime cluster first if allowed by `effective`, then immediately widen back to
    // the shared `effective` mask: Linux keeps tid=0 on Prime (already in mask) while
    // still allowing free migration across all perf cores if Prime is preempted.
    if (!pool->top_cluster_cores_.empty()) {
        cpu_set_t top_effective;
        if (intersect_cpu_set(effective, pool->top_cluster_cores_, top_effective) &&
            !cpu_sets_equal(top_effective, effective)) {
            const int cur_cpu = ::sched_getcpu();
            const bool already_on_top =
                (cur_cpu >= 0 && cur_cpu < CPU_SETSIZE && CPU_ISSET(cur_cpu, &top_effective));
            if (!already_on_top &&
                ::sched_setaffinity(0, sizeof(top_effective), &top_effective) == 0) {
                if (::sched_setaffinity(0, sizeof(effective), &effective) != 0) {
                    need_restore_ = true;
                    return;
                }
                need_restore_ = !cpu_sets_equal(effective, prev_mask_);
                return;
            }
        }
    }

    if (!cpu_sets_equal(effective, prev_mask_)) {
        if (::sched_setaffinity(0, sizeof(effective), &effective) == 0) {
            need_restore_ = true;
        }
    }
}

ThreadPool::ScopedPerfAffinity::~ScopedPerfAffinity() noexcept {
    if (need_restore_) {
        (void)::sched_setaffinity(0, sizeof(prev_mask_), &prev_mask_);
    }
    if (pushed_scope_) {
        g_active_affinity_pool = prev_pool_;
    }
}
#endif

/* ========================================================================== */
/* ThreadPool                                                                 */
/* ========================================================================== */

ThreadPool::ThreadPool(int32_t num_threads, bool big_core_affinity)
    : big_core_affinity_(big_core_affinity) {
    num_threads_ = default_threads_for_workload(num_threads, WorkloadProfile::kGeneral);
    oversubscribed_ = static_cast<uint32_t>(num_threads_) > detect_cpu_cores_total();

#if defined(__linux__) || defined(__ANDROID__)
    if (big_core_affinity_) {
        const auto& topo = cached_linux_topology();
        pin_cores_ = resolve_pin_cores(
            num_threads_, big_core_affinity_, topo.perf_ids, topo.top_cluster_ids);
        if (!pin_cores_.empty()) {
            top_cluster_cores_ = topo.top_cluster_ids;
        }
        if (num_threads_ == 1 && !pin_cores_.empty() &&
            topo.perf_ids.size() > pin_cores_.size()) {
            fallback_pin_cores_ = topo.perf_ids;
        }
    }
#endif

    if (num_threads_ <= 1) {
        return;
    }

    pthread_mutex_init(&mutex_, nullptr);
    pthread_cond_init(&cv_start_, nullptr);
    pthread_cond_init(&cv_done_, nullptr);

    const int32_t num_workers = num_threads_ - 1;
    workers_.resize(static_cast<size_t>(num_workers));
    worker_args_.resize(static_cast<size_t>(num_workers));

    int32_t spawned = 0;
    for (int32_t w = 0; w < num_workers; ++w) {
        worker_args_[static_cast<size_t>(w)] = WorkerArg{this, w + 1};
        if (pthread_create(&workers_[static_cast<size_t>(w)], nullptr, &ThreadPool::worker_entry,
                           &worker_args_[static_cast<size_t>(w)]) == 0) {
            ++spawned;
        } else {
            break;
        }
    }
    workers_.resize(static_cast<size_t>(spawned));
    num_threads_ = spawned + 1;
    if (spawned == 0) {
        pthread_cond_destroy(&cv_done_);
        pthread_cond_destroy(&cv_start_);
        pthread_mutex_destroy(&mutex_);
    }
}

ThreadPool::~ThreadPool() {
    if (workers_.empty()) return;

    pthread_mutex_lock(&mutex_);
    stop_.store(true, std::memory_order_release);
    generation_.fetch_add(1u, std::memory_order_seq_cst);
    pthread_cond_broadcast(&cv_start_);
    pthread_mutex_unlock(&mutex_);

    for (pthread_t t : workers_) {
        pthread_join(t, nullptr);
    }

    pthread_cond_destroy(&cv_done_);
    pthread_cond_destroy(&cv_start_);
    pthread_mutex_destroy(&mutex_);
}

void* ThreadPool::worker_entry(void* arg) {
    auto* wa = static_cast<WorkerArg*>(arg);
    wa->pool->worker_loop(wa->tid);
    return nullptr;
}

void ThreadPool::run_chunks(int32_t tid) {
    const int64_t total = total_items_;
    const int64_t chunk = chunk_size_;
    TaskFn fn = task_fn_;
    void* ctx = task_ctx_;

    while (true) {
        const int64_t begin = next_item_.fetch_add(chunk, std::memory_order_relaxed);
        if (begin >= total) break;
        const int64_t end = std::min(begin + chunk, total);
        fn(begin, end, tid, ctx);
    }
}

void ThreadPool::worker_loop(int32_t tid) {
#if defined(__linux__) || defined(__ANDROID__)
    if (!pin_cores_.empty()) {
        cpu_set_t current_set;
        CPU_ZERO(&current_set);
        if (::sched_getaffinity(0, sizeof(current_set), &current_set) == 0) {
            cpu_set_t effective;
            if (intersect_cpu_set(current_set, pin_cores_, effective) &&
                !cpu_sets_equal(effective, current_set)) {
                (void)::sched_setaffinity(0, sizeof(effective), &effective);
            }
        }
    }
#endif

    uint64_t seen_gen = 0u;
    // Keep 120 us hot `isb` spin (no sched_yield()) when threads <= total online cores:
    // on Android big.LITTLE (e.g., Tensor G6 sched_pixel), hot spinning absorbs Prime-vs-Big
    // chunk asymmetry without futex thrashing and keeps PELT util_avg ramped so OPP stays
    // at peak GHz, while spare perf cores (default 4T Global / 3T 110M) absorb OS/UI preemption.
    // Only shorten spin when truly oversubscribed (> total online cores).
    const auto spin_window = oversubscribed_
        ? std::chrono::microseconds(10)
        : std::chrono::microseconds(120);
    while (true) {
        uint64_t cur_gen = generation_.load(std::memory_order_acquire);
        if (cur_gen == seen_gen) {
            const auto spin_deadline = std::chrono::steady_clock::now() + spin_window;
            do {
                for (int i = 0; i < 32; ++i) {
                    cpu_relax();
                    cur_gen = generation_.load(std::memory_order_acquire);
                    if (cur_gen != seen_gen) break;
                }
            } while (cur_gen == seen_gen && std::chrono::steady_clock::now() < spin_deadline);
        }
        if (cur_gen == seen_gen) {
            pthread_mutex_lock(&mutex_);
            sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
            while ((cur_gen = generation_.load(std::memory_order_seq_cst)) == seen_gen &&
                   !stop_.load(std::memory_order_acquire)) {
                pthread_cond_wait(&cv_start_, &mutex_);
            }
            sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
            pthread_mutex_unlock(&mutex_);
        }
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        seen_gen = cur_gen;

        run_chunks(tid);

        if (remaining_workers_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
            if (main_sleeping_.load(std::memory_order_seq_cst)) {
                pthread_mutex_lock(&mutex_);
                pthread_cond_signal(&cv_done_);
                pthread_mutex_unlock(&mutex_);
            }
        }
    }
}

void ThreadPool::parallel_for_raw(int64_t total_items, int64_t min_chunk, TaskFn fn, void* ctx) {
    if (total_items <= 0 || !fn) return;
    ScopedPerfAffinity perf_scope(this);
    const int64_t clamped_min = (min_chunk > 0) ? min_chunk : 1;
    if (workers_.empty() || total_items <= clamped_min) {
        fn(0, total_items, 0, ctx);
        return;
    }

    // Fine-grained dynamic chunking keeps tail load imbalance <= ~6% across
    // asymmetric thread counts (e.g. 5 perf cores on M3 Pro) with <= ~16 atomics/thread.
    const int64_t target_chunks = static_cast<int64_t>(num_threads_) * 16;
    const int64_t dynamic_chunk = total_items / target_chunks;
    const int64_t chunk = std::max(clamped_min, dynamic_chunk);

    total_items_ = total_items;
    chunk_size_  = chunk;
    task_fn_     = fn;
    task_ctx_    = ctx;
    next_item_.store(0, std::memory_order_relaxed);
    remaining_workers_.store(static_cast<int32_t>(workers_.size()), std::memory_order_release);

    // Lock-free wake fast path: only acquire mutex & broadcast if any worker parked.
    generation_.fetch_add(1u, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&mutex_);
        pthread_cond_broadcast(&cv_start_);
        pthread_mutex_unlock(&mutex_);
    }

    // Calling thread participates as thread_idx = 0.
    run_chunks(0);

    // Wait for all workers to finish their final chunk (lock-free fast path).
    if (remaining_workers_.load(std::memory_order_acquire) > 0) {
        const auto wait_window = oversubscribed_
            ? std::chrono::microseconds(10)
            : std::chrono::microseconds(120);
        const auto wait_deadline = std::chrono::steady_clock::now() + wait_window;
        do {
            for (int i = 0; i < 32; ++i) {
                if (remaining_workers_.load(std::memory_order_acquire) == 0) break;
                cpu_relax();
            }
        } while (remaining_workers_.load(std::memory_order_acquire) > 0 &&
                 std::chrono::steady_clock::now() < wait_deadline);
        if (remaining_workers_.load(std::memory_order_acquire) > 0) {
            pthread_mutex_lock(&mutex_);
            main_sleeping_.store(true, std::memory_order_seq_cst);
            while (remaining_workers_.load(std::memory_order_seq_cst) > 0) {
                pthread_cond_wait(&cv_done_, &mutex_);
            }
            main_sleeping_.store(false, std::memory_order_relaxed);
            pthread_mutex_unlock(&mutex_);
        }
    }
}

} // namespace kirinki
