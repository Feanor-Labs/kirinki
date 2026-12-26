/*
 * thread_pool.h — Runtime ARM64/x86 ISA detection and persistent pthread worker pool
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_THREAD_POOL_H
#define KIRINKI_THREAD_POOL_H

#include "../include/kirinki.h"

#include <atomic>
#include <cstdint>
#include <pthread.h>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

namespace kirinki {

/* ========================================================================== */
/* Runtime ISA Detection & Core Topology                                      */
/* ========================================================================== */

/** Bitmask of kirinki_isa_flags_t compiled into this binary. */
uint32_t compiled_isa_flags() noexcept;

/** Bitmask of kirinki_isa_flags_t dynamically detected on the host CPU. */
uint32_t detected_isa_flags() noexcept;

/**
 * Resolve active ISA flags for kernel dispatch.
 *   - `isa_override_mask == 0` selects all `(compiled & detected)` flags.
 *   - `(isa_override_mask & KIRINKI_ISA_FORCE_SCALAR) != 0` forces `KIRINKI_ISA_SCALAR (0)`.
 *   - Any other non-zero mask restricts active flags to `(compiled & detected & mask)`.
 */
uint32_t active_isa_flags(uint32_t isa_override_mask = 0u) noexcept;

/** Static human-readable ISA name for a resolved flag mask (e.g., "arm64-neon-fp16-dotprod"). */
const char* isa_flags_name(uint32_t flags) noexcept;

/** Online logical CPU count (>= 1). */
uint32_t detect_cpu_cores_total() noexcept;

/** Detected big / performance core count (0 if unknown / symmetric). */
uint32_t detect_cpu_cores_perf() noexcept;

/**
 * Linux/Android performance-core CPU indices detected via
 * `/sys/devices/system/cpu/cpu*\/cpufreq/cpuinfo_max_freq`, sorted by descending
 * max frequency (Prime cores first, then Big cores; ascending CPU ID within a tier).
 * Empty on homogeneous / non-Linux systems.
 */
std::vector<int> detect_perf_core_ids();

/**
 * Pure topology selection helpers (used by detect_perf_core_ids() and unit tests):
 * Given per-CPU max frequencies in kHz (0 = unknown/offline), select perf-core IDs
 * (>= 75% of max when heterogeneous, i.e., max > min) sorted by descending frequency.
 */
std::vector<int> select_perf_core_ids_from_freqs(const std::vector<uint64_t>& max_freqs_khz);

/**
 * Subset of perf-core IDs at the highest frequency tier (e.g., Prime core(s) on
 * 1+4+2 / 1+5+2 / 2+6 SoCs), ascending CPU ID. Empty if homogeneous or unavailable.
 */
std::vector<int> select_top_perf_cluster_from_freqs(const std::vector<uint64_t>& max_freqs_khz);

/**
 * Resolve which CPU IDs a ThreadPool should pin to:
 * - Empty when `big_core_affinity == false`, `perf_ids` is empty, or `num_threads > perf_ids.size()`
 *   (prevents oversubscribing >perf_cores threads onto a smaller perf cluster).
 * - `top_cluster_ids` (if non-empty, else `perf_ids`) when `num_threads == 1`.
 * - Shared `perf_ids` mask when `2 <= num_threads <= perf_ids.size()`.
 */
std::vector<int> resolve_pin_cores(
    int32_t num_threads,
    bool big_core_affinity,
    const std::vector<int>& perf_ids,
    const std::vector<int>& top_cluster_ids);

/** Workload profile for heterogeneous Android/Linux default thread selection. */
enum class WorkloadProfile : uint8_t {
    kGeneral    = 0, /**< Generic ThreadPool(0): perf cores (or total), capped at 8. */
    kGlobalAsr  = 1, /**< Kirinki-Global (24L + 4L): leaves 1 spare perf core when perf >= 4. */
    kEn110mAsr  = 2, /**< Kirinki-110M + Edit-14M: capped at min(perf, 3) on big.LITTLE. */
    kEditTagger = 3, /**< Standalone Edit-14M (~2ms): 1 thread on top perf/Prime cluster. */
};

/**
 * Pure thread-count policy helper (honors explicit requested_threads > 0 verbatim;
 * keeps Apple Silicon / homogeneous defaults untouched).
 */
int32_t resolve_default_threads(
    int32_t requested_threads,
    WorkloadProfile profile,
    uint32_t total_cores,
    uint32_t perf_cores,
    bool is_linux_heterogeneous) noexcept;

/** Resolve default thread count for the host CPU and workload profile. */
int32_t default_threads_for_workload(
    int32_t requested_threads,
    WorkloadProfile profile) noexcept;

/** Populate a kirinki_isa_info_t struct (backs public C ABI kirinki_isa_info()). */
kirinki_status_t fill_isa_info(kirinki_isa_info_t* out_info, uint32_t isa_override_mask = 0u) noexcept;

/* ========================================================================== */
/* Lightweight Persistent Pthreads Worker Pool                                */
/* ========================================================================== */

/**
 * Persistent pthreads worker pool optimized for low-latency parallel_for
 * dispatch across output channel groups, attention heads, and encoder frames.
 *
 * - Calling thread participates as thread_idx = 0 (spawns num_threads - 1 workers).
 * - If num_threads == 1, zero background threads are spawned.
 * - Brief spin-wait before parking on pthread_cond keeps GEMV dispatch latency
 *   minimal while burning 0% CPU when idle.
 * - Optional Android/Linux big-core CPU affinity via sched_setaffinity().
 *
 * Not safe for nested or concurrent parallel_for() calls on the same pool instance.
 */
class ThreadPool {
public:
    using TaskFn = void (*)(int64_t begin, int64_t end, int32_t thread_idx, void* ctx);

    /**
     * RAII guard pinning the calling thread (`tid=0`) to the pool's perf-core mask
     * intersected with the caller's existing CPU affinity mask (never escaping an
     * OS/cgroup cpuset), and restoring the exact original mask on scope exit.
     *
     * Nested scopes on the same pool are zero-syscall no-ops.
     * No-op on macOS / non-Linux platforms or when pinning is disabled.
     */
    class ScopedPerfAffinity {
    public:
#if defined(__linux__) || defined(__ANDROID__)
        explicit ScopedPerfAffinity(const ThreadPool* pool) noexcept;
        ~ScopedPerfAffinity() noexcept;
#else
        explicit ScopedPerfAffinity(const ThreadPool*) noexcept {}
        ~ScopedPerfAffinity() noexcept = default;
#endif
        ScopedPerfAffinity(const ScopedPerfAffinity&) = delete;
        ScopedPerfAffinity& operator=(const ScopedPerfAffinity&) = delete;
        ScopedPerfAffinity(ScopedPerfAffinity&&) = delete;
        ScopedPerfAffinity& operator=(ScopedPerfAffinity&&) = delete;

    private:
#if defined(__linux__) || defined(__ANDROID__)
        const ThreadPool* prev_pool_    = nullptr;
        cpu_set_t         prev_mask_{};
        bool              pushed_scope_ = false;
        bool              need_restore_ = false;
#endif
    };

    /**
     * `num_threads <= 0`: automatically selects perf core count (or total cores, capped at 8).
     * `big_core_affinity`: on Linux/Android big.LITTLE SoCs, pin active pool threads to perf cores.
     */
    explicit ThreadPool(int32_t num_threads = 0, bool big_core_affinity = true);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int32_t num_threads() const noexcept { return num_threads_; }
    bool big_core_affinity() const noexcept { return big_core_affinity_; }
    const std::vector<int>& pin_cores() const noexcept { return pin_cores_; }
    bool has_pin_cores() const noexcept { return !pin_cores_.empty(); }

    /** Zero-allocation low-level parallel_for over [0, total_items) in chunks >= min_chunk. */
    void parallel_for_raw(int64_t total_items, int64_t min_chunk, TaskFn fn, void* ctx);

    /** Convenience template accepting any callable `(int64_t begin, int64_t end, int32_t tid)`. */
    template <typename Fn>
    void parallel_for(int64_t total_items, int64_t min_chunk, Fn&& fn) {
        if (total_items <= 0) return;
        const int64_t chunk = min_chunk > 0 ? min_chunk : 1;
        if (num_threads_ <= 1 || total_items <= chunk) {
            ScopedPerfAffinity perf_scope(this);
            fn(0, total_items, 0);
            return;
        }
        auto* fptr = &fn;
        parallel_for_raw(
            total_items,
            chunk,
            [](int64_t b, int64_t e, int32_t tid, void* ctx) {
                (*static_cast<decltype(fptr)>(ctx))(b, e, tid);
            },
            const_cast<void*>(static_cast<const void*>(fptr)));
    }

private:
    struct WorkerArg {
        ThreadPool* pool;
        int32_t     tid;
    };

    static void* worker_entry(void* arg);
    void worker_loop(int32_t tid);
    void run_chunks(int32_t tid);

    int32_t                num_threads_       = 1;
    bool                   big_core_affinity_ = true;
    bool                   oversubscribed_    = false;
    std::vector<int>       pin_cores_;
#if defined(__linux__) || defined(__ANDROID__)
    std::vector<int>       top_cluster_cores_;
    std::vector<int>       fallback_pin_cores_;
#endif
    std::vector<pthread_t> workers_;
    std::vector<WorkerArg> worker_args_;

    pthread_mutex_t        mutex_{};
    pthread_cond_t         cv_start_{};
    pthread_cond_t         cv_done_{};

    alignas(64) std::atomic<uint64_t>  generation_{0};
    std::atomic<bool>                  stop_{false};
    int64_t                            total_items_ = 0;
    int64_t                            chunk_size_  = 1;
    TaskFn                             task_fn_     = nullptr;
    void*                              task_ctx_    = nullptr;

    alignas(64) std::atomic<int64_t>   next_item_{0};
    alignas(64) std::atomic<int32_t>   remaining_workers_{0};
    alignas(64) std::atomic<int32_t>   sleeping_workers_{0};
    alignas(64) std::atomic<bool>      main_sleeping_{false};
};

/** Helper allowing nullable `ThreadPool*` cleanly in kernels. */
template <typename Fn>
inline void parallel_for(ThreadPool* pool, int64_t total_items, int64_t min_chunk, Fn&& fn) {
    if (total_items <= 0) return;
    if (pool && pool->num_threads() > 1 && total_items > (min_chunk > 0 ? min_chunk : 1)) {
        pool->parallel_for(total_items, min_chunk, static_cast<Fn&&>(fn));
    } else if (pool) {
        ThreadPool::ScopedPerfAffinity perf_scope(pool);
        fn(0, total_items, 0);
    } else {
        fn(0, total_items, 0);
    }
}

} // namespace kirinki

#endif /* KIRINKI_THREAD_POOL_H */
