# Android Integration & Keyboard (`InputMethodService`) Deployment Guide

The **Kirinki Android SDK** (`ai.feanorlabs:kirinki-android`) brings both **Kirinki-Global** (`133.23 MB` / `127.06 MiB` ZIP, `138.55 MB` unpacked, 12 languages, native `<|verbatim|>`/`<|clean|>`) and **Kirinki-110M v2 + Kirinki-Edit-14M** (`75.77 MB` / `72.26 MiB` ZIP, `82.32 MB` unpacked, English dictation + zero-hallucination word-edit tagger + Offline ITN v2) to Android apps and `InputMethodService` keyboards through a **single shared C++20 / ARM64 NEON native engine (`libkirinki.so`)**.

Both models load bit-exact `pgc16` k-means palettized weights (`0.0` max weight diff vs. Core ML) from self-contained `.kbin` v1 files mapped read-only via POSIX `MAP_SHARED` `mmap` — zero ONNX Runtime, zero PyTorch Mobile, zero TensorFlow Lite, and zero sidecar JSON/vocab files.

---

## 1. Gradle Setup & ABI Packaging

Add the Kirinki AAR (or include `android/` as a Gradle module):

```kotlin
dependencies {
    implementation("ai.feanorlabs:kirinki-android:0.3.0")
}
```

### ABI Splits & APK Size

`kirinki-android` compiles the shared C++20/NEON engine (`libkirinki.a`) directly into a single native JNI library (`libkirinki_jni.so`) for:
- **`arm64-v8a`** (`525 KB` stripped with Android NDK r30, API 24, `c++_shared`; uses baseline ARMv8-A + runtime-dispatched ARMv8.2-A FP16 `vqtbl1q_u8`/`vqtbl4q_u8` LUT and DotProd `vdotq_s32` INT8 kernels with zero `SIGILL` on ARMv8.0 devices)
- **`x86_64`** (`516 KB` stripped; Android Studio emulators)

When publishing an APK rather than an Android App Bundle (AAB), filter to `arm64-v8a` or enable ABI splits so the native runtime adds only `~525 KB` to your download size:

```kotlin
android {
    defaultConfig {
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }
}
```

ProGuard/R8 keep rules for JNI bridges and language-identifier callbacks are bundled automatically via `consumer-rules.pro`.

---

## 2. On-Demand Model Download, Storage & Verification

Model weights live in two separate Hugging Face repositories (`FeanorLabs/Kirinki-Global` and `FeanorLabs/Kirinki-110M`) under `portable/`. Adopting one model never downloads the other.

| Model | HF Repo & Archive Path | Download ZIP (DEFLATE-1) | Unpacked `.kbin` | Archive SHA-256 |
|---|---|---:|---:|---|
| **Kirinki-Global** | `FeanorLabs/Kirinki-Global` · `portable/kirinki-global-v1.zip` | `133.23 MB` (`127.06 MiB`) | `138.55 MB` (`132.13 MiB`) | `ac0e9efac7337aac28cd6973a9b3bb8741a36a7e578417e9153ed451063d39e9` |
| **Kirinki-110M v2 + Edit-14M** | `FeanorLabs/Kirinki-110M` · `portable/kirinki-110m-v2-719d142a0191ac46.zip` | `75.77 MB` (`72.26 MiB`) | `82.32 MB` (`78.51 MiB`) | `719d142a0191ac46a5f030460d5048e6e45138eb095f869c747cef5504ac2074` |

> **Backward compatibility:** Legacy `portable/kirinki-110m-v1.zip` stays untouched on `FeanorLabs/Kirinki-110M` `main` so `0.1.0`/`v0.2.0` SDK builds continue verifying SHA-256 checksums cleanly.

```kotlin
import ai.feanorlabs.kirinki.*

// Downloads ONLY Kirinki-Global (133.23 MB ZIP -> kirinki-global-v1.kbin) on demand
// into context.filesDir/kirinki_models/global/ with SHA-256 verification.
val downloaded = KirinkiAndroid.ensureModelDownloaded(
    context = applicationContext,
    model = KirinkiModel.GLOBAL,
    progressListener = { bytesDone, totalBytes ->
        val pct = if (totalBytes > 0) (100 * bytesDone / totalBytes) else -1
        updateProgressUi(pct)
    },
)
```

### Storage Best Practices
1. **Use `context.filesDir` (default in `KirinkiAndroid.defaultModelDir`), NOT `context.cacheDir`**: Android's storage manager evicts `cacheDir` unpredictably under low disk space, forcing unexpected 76–133 MB re-downloads.
2. **Verify SHA-256 once at download time**: `KirinkiModelDownloader` streams downloads through `SHA-256`, rejects mismatches and Zip-Slip path traversal before staging, and writes an atomic `.verified_sha256` marker so repeat launches resolve instantaneously with zero network I/O.
3. **Skip per-open checksum hashing (`verifyChecksum = false`, default)**: Keeping `verifyChecksum = false` lets `open()` complete in `< 1 ms` via lazy `mmap` without faulting every weight page into RAM at startup.
4. **Enterprise / Offline Bundled Assets (Zero-Copy `AssetFileDescriptor`)**: If your app ships `.kbin` weights inside the APK/AAB `assets/` folder, disable APK compression for `.kbin` files so `libkirinki.so` can `mmap` directly from the APK file descriptor with zero extraction or double disk usage:
   ```kotlin
   android {
       androidResources {
           noCompress += "kbin"
       }
   }
   ```
   > **Alignment note:** Read-only `mmap` (`useMmap = true`) requires `afd.startOffset % 64 == 0` so 64-byte aligned `.kbin` tensors stay aligned for NEON vector loads (`kirinki_*_open_fd` returns `KIRINKI_ERR_INVALID_ARG` otherwise). Ensure bundled APK/Play Asset Pack `.kbin` entries are 64-byte (or 4 KiB/16 KiB page) aligned, or extract to `context.filesDir` once on first launch (recommended for most apps).

   Then open directly via:
   ```kotlin
   val transcriber = KirinkiAndroid.openGlobalFromAsset(
       context = applicationContext,
       assetPath = "kirinki-global-v1.kbin",
       config = KirinkiRuntimeConfig.keyboardResident5s(),
   )
   ```

---

## 3. Quickstart Usage (Both Models)

### Kirinki-Global (12 Languages + Native Clean / Verbatim)

```kotlin
val config = KirinkiRuntimeConfig.mainApp(numThreads = 0) // 0 = auto performance cores
KirinkiGlobalTranscriber(globalKbinFile, config).use { asr ->
    // Direct AudioRecord ShortArray (16 kHz mono ENCODING_PCM_16BIT)
    val result = asr.transcribe(
        pcm16 = recordedPcm16,
        language = null,              // auto-detect across all 12 core12 languages
        mode = TranscriptMode.CLEAN,  // single-pass filler & stutter removal
    )
    println("${result.text} [${result.language}, ${"%.1f".format(result.rtfx)}x RTFx]")
}
```

### Kirinki-110M + Kirinki-Edit-14M + Offline ITN v2 (English)

```kotlin
Kirinki110MTranscriber(en110mKbinFile, KirinkiRuntimeConfig.mainApp()).use { asr ->
    val result = asr.transcribe(
        pcm16 = recordedPcm16,
        mode = TranscriptMode.CLEAN,  // runs Kirinki-Edit-14M self-correction cleanup
        applyItn = true,              // deterministic Offline ITN v2 ($4.99, 7:15 PM, v4.2, etc.)
    )
    println("Clean+ITN: ${result.text}")
    println("Raw ASR:   ${result.rawText}")
}
```

### Standalone Kirinki-Edit-14M + Offline ITN v2

`KirinkiEditTagger` opens either a standalone `kirinki-edit-14m-v1.kbin` or the combined `kirinki-110m-v2.kbin` (demand-paging **only** the `~6.9 MB` `edit.*` weight pages via `mmap` without faulting ASR pages):

```kotlin
KirinkiEditTagger(en110mKbinFile).use { editor ->
    val cleaned = editor.edit(
        text = "Um, meet me at seven, actually eight thirty on v four point two.",
        applyItn = true,
    )
}
```

---

## 4. `InputMethodService` Keyboard Deployment & `lmkd` Memory Guidance

Android does not enforce Darwin's hard 120 MiB Jetsam ceiling on keyboard extensions, but **`lmkd` (Low Memory Killer Daemon)** aggressively terminates background or foreground-service IME processes on 4–8 GB devices when **anonymous dirty RSS (`AnonRSS` + swap)** spikes under memory pressure (PSI `some`/`full` stalls).

### How Kirinki Minimizes `lmkd` Kill Risk

1. **Read-only `MAP_SHARED` `mmap` weights (`useMmap = true`)**:
   - Weight pages (`138.55 MB` for Global, `82.32 MB` for 110M+Edit) reside in Linux's **clean file-backed page cache**, NOT anonymous dirty heap (`AnonRSS`).
   - Under memory pressure, the kernel reclaims clean weight pages instantaneously without invoking `lmkd` to kill your keyboard process, and transparently faults them back on the next utterance.
   - `kirinki-global-v1.kbin` aliases tied `embed_tokens` and `proj_out` weights to the exact same file offset — zero duplicate RAM and zero install-time file rebuild.
2. **Resident 5-second activation envelope (`DeploymentProfile.KEYBOARD_RESIDENT_5S`)**:
   - Allocates only 5-second (`501`-mel / `63`-encoder-frame) activation scratchpads instead of 15-second buffers, keeping anonymous dirty memory compact and flat across repeated dictations.
   - Inspect live clean vs. dirty bytes at runtime using `transcriber.memoryStats()` and ISA telemetry via `KirinkiNativeBridge.isaDetails()`:
     ```kotlin
     val stats = keyboardAsr.memoryStats()
     val isa = KirinkiNativeBridge.isaDetails()
     Log.d(
         "Kirinki",
         "isa=${isa.isaName} (${isa.cpuCoresPerf}/${isa.cpuCoresTotal} perf cores), " +
             "cleanMmap=${stats.mappedWeightBytes / 1024} KiB, " +
             "dirty=${stats.scratchHeapBytes / 1024} KiB (peak=${stats.peakScratchBytes / 1024} KiB)",
     )
     ```
3. **Keep one resident instance per `InputMethodService` lifecycle**:
   - Initialize `KirinkiGlobalTranscriber` (or `Kirinki110MTranscriber`) lazily on a background worker thread (`Dispatchers.IO` / dedicated single-thread `ExecutorService`) when the user first taps the microphone, and keep it resident while the keyboard stays active.
   - Release it cleanly (`close()`) in `InputMethodService.onDestroy()`, or proactively on `onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL)` / `TRIM_MEMORY_UI_HIDDEN` if your IME is idle for several minutes.

### Recommended `InputMethodService` Pattern

```kotlin
class KirinkiKeyboardService : InputMethodService() {
    private val asrLock = Any()
    @Volatile private var transcriber: KirinkiGlobalTranscriber? = null

    private fun getOrLoadTranscriber(kbinFile: File): KirinkiGlobalTranscriber {
        transcriber?.let { return it }
        synchronized(asrLock) {
            transcriber?.let { return it }
            val cfg = KirinkiRuntimeConfig.keyboardResident5s(numThreads = 4)
            return KirinkiGlobalTranscriber(
                modelPath = kbinFile,
                config = cfg,
                languageIdentifier = Core12LanguageIdentifier(),
            ).also { transcriber = it }
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= TRIM_MEMORY_COMPLETE) {
            synchronized(asrLock) {
                transcriber?.close()
                transcriber = null
            }
        }
    }

    override fun onDestroy() {
        synchronized(asrLock) {
            transcriber?.close()
            transcriber = null
        }
        super.onDestroy()
    }
}
```

### Direct `AudioRecord` Capture (`ENCODING_PCM_16BIT`)

Capture 16 kHz mono 16-bit PCM directly from `AudioRecord` and pass the `ShortArray` straight to `transcribe(pcm16 = ...)`. `libkirinki.so` converts int16 -> float32 in native memory without allocating an extra JVM `FloatArray`:

```kotlin
val sampleRate = 16_000
val minBuf = AudioRecord.getMinBufferSize(
    sampleRate,
    AudioFormat.CHANNEL_IN_MONO,
    AudioFormat.ENCODING_PCM_16BIT,
)
val recorder = AudioRecord(
    MediaRecorder.AudioSource.VOICE_RECOGNITION,
    sampleRate,
    AudioFormat.CHANNEL_IN_MONO,
    AudioFormat.ENCODING_PCM_16BIT,
    maxOf(minBuf, sampleRate * 2),
)
```

---

## 5. Chunk-1 Language Identification (`> 5 s` Keyboard Utterances)

In `KEYBOARD_RESIDENT_5S` mode, utterances longer than 5 seconds are split into `5.0 s` windows with `1.0 s` overlap (`4.0 s` stride). When `language == null` (`auto`), Chunk 1 runs in auto-LID mode and its transcript is passed to a `KirinkiLanguageIdentifier` to lock the session language for Chunks 2..N before script-aware `OverlapStitcher` merging.

### Default: Zero-Dependency `Core12LanguageIdentifier`

Built into `kirinki-android` with zero external dependencies and `< 0.1 ms` runtime:
- **Deterministic Unicode script/diacritic detection** for Arabic (`ar`), Korean (`ko`), Japanese (`ja`), Chinese (`zh`), and Vietnamese (`vi`).
- **IDF-weighted diacritic, contraction/elision, function-word, and character n-gram classifier** across English (`en`), Spanish (`es`), French (`fr`), German (`de`), Italian (`it`), Portuguese (`pt`), and Polish (`pl`).

### Optional: Google ML Kit Adapter (`Bcp47LanguageIdentifier`)

If your app already includes `com.google.mlkit:language-id`, plug it in without adding Play Services to Kirinki's AAR:

```kotlin
// build.gradle.kts (optional in your app module):
// implementation("com.google.mlkit:language-id:17.0.6")

import ai.feanorlabs.kirinki.Bcp47LanguageIdentifier
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.nl.languageid.LanguageIdentification
import com.google.mlkit.nl.languageid.LanguageIdentificationOptions

val mlKitClient = LanguageIdentification.getClient(
    LanguageIdentificationOptions.Builder()
        .setConfidenceThreshold(0.35f)
        .build(),
)

val mlKitIdentifier = Bcp47LanguageIdentifier { chunk1Text ->
    try {
        Tasks.await(mlKitClient.identifyLanguage(chunk1Text))
    } catch (_: Exception) {
        null
    }
}

val asr = KirinkiGlobalTranscriber(
    modelPath = globalKbinFile,
    config = KirinkiRuntimeConfig.keyboardResident5s(),
    languageIdentifier = mlKitIdentifier,
)
```

---

## 6. Threading & Heterogeneous ARM64 Core Affinity

Modern Android SoCs (Snapdragon 8 Gen 3/Elite, Google Tensor G4/G5/G6, Dimensity 9300/9400) combine Prime/Performance cores with slower Efficiency/Mid cores. Leaving the calling thread unpinned on Linux EAS / `sched_pixel` lets single-threaded mel extraction and barrier syncs stall on low-frequency cores, while oversubscribing spinning workers onto fewer performance cores degrades tail latency under UI/system preemption.

When `numThreads = 0` (recommended default) and `bigCoreAffinity = true`, `libkirinki` inspects `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` once at init, selects performance cores (`>= 75%` of max clock, sorted descending), applies RAII perf-core affinity to the calling thread during inference (intersected with any OS/cgroup cpuset and restored verbatim on exit), disables perf pinning if an explicit `numThreads > perfCores` is requested, and sizes default thread counts per workload on heterogeneous Android SoCs:
- **Kirinki-Global (`15s` / `5s`)**: `perfCores - 1` when `perfCores >= 4` (e.g., `4` threads on 5-perf Tensor G6 — leaves 1 spare perf core for Android UI/AudioRecord threads; pass explicit `numThreads = 5` for max quiet-device peak).
- **Kirinki-110M + Edit-14M**: `min(perfCores, 3)` (`3` threads — peaks at `81×–96×` clean and stays `87×` under 50 ms background preemption).
- **Standalone Kirinki-Edit-14M**: `1` thread on the Prime/top-clock cluster (zero thread wake overhead).

`KirinkiRuntimeConfig` lets you tune thread placement per workload:

| Target Context | Model | Recommended Config | Notes |
|---|---|---|---|
| **Android Keyboard (`InputMethodService`, 12-lang + Clean)** | `Kirinki-Global` | `KirinkiRuntimeConfig.keyboardResident5s(numThreads = 0)` | Resident 5 s scratchpad (`30.9–31.3 MiB` dirty `RssAnon`), clean `mmap` weights, auto `4T` big-core pool + Chunk-1 auto-LID |
| **Android Keyboard (Ultra-fast English + Self-Correction)** | `Kirinki-110M + Edit-14M` | `KirinkiRuntimeConfig.mainApp(numThreads = 0)` | `75.77 MB` download, auto `3T` perf-core pool (`81×–92×` on Pixel 11), `43.9 MiB` dirty `RssAnon` + deterministic ITN v2 |
| **Main App (Long-form 15 s+ Dictation / Notes)** | `Kirinki-Global` or `Kirinki-110M` | `KirinkiRuntimeConfig.mainApp(numThreads = 0)` | 15 s windows (2 s overlap), RAII perf-core affinity + auto big-core thread count (`bigCoreAffinity = true`) |
| **Low-end 4 GB / Background Batch Processing** | `Kirinki-110M` | `KirinkiRuntimeConfig(profile = MAIN_APP_15S, numThreads = 2, bigCoreAffinity = false)` | Reduced thermal draw and peak scratchpad pressure |

Always run `transcribe(...)` and `edit(...)` off Android's main UI thread (e.g., `Dispatchers.Default` or a single-threaded audio/ASR `ExecutorService`). Individual transcriber instances serialize inference safely; do not invoke `close()` concurrently while an active `transcribe()` call is executing.

---

## 7. Verified Real-Device Android (Pixel 11), Build & ARM64 Telemetry

All measurements below are verified on real hardware (**Google Pixel 11**, Google Tensor G6 `1+4+2` 7-core ARM64 `arm64-v8a`, Android 17 / SDK 37, Linux `6.12.81`, `Thermal Status: 0`, default flags `--threads 0` with zero external `taskset`) plus our host CI harness (Android NDK r30 cross-compile, live OpenJDK 21 `-Xcheck:jni`, and Apple M3 Pro ARM64 pure-CPU reference). Raw logs live in [`benchmarks/results/pixel11_portable_bench.json`](../benchmarks/results/pixel11_portable_bench.json) and the container specification in [`docs/portable-kbin-spec.md`](portable-kbin-spec.md).

### Android NDK r30 Cross-Compilation & JNI Verification
- **Stripped `libkirinki_jni.so` size (statically linking `libkirinki.a`, API 24, `c++_shared`, `-O3`):** **`525 KB`** (`537,416 B` via `llvm-strip --strip-all`, `5.30 MiB` default unstripped; `arm64-v8a`, `20/20` JNI exports) / **`516 KB`** (`528,672 B` stripped, `4.57 MiB` default unstripped; `x86_64`, `20/20` JNI exports).
- **ARMv8.0 safety audit:** `llvm-objdump` confirms `0` ARMv8.2+ instructions outside the 9 runtime-dispatched kernels: 7 FP16 (`getauxval` / `HWCAP_ASIMDHP` gated) and 2 DotProd (`getauxval` / `HWCAP_ASIMDDP` gated).
- **Live Kotlin → JNI → C++20/NEON → `.kbin` verification:** Passed 100% under OpenJDK 21 `-Xcheck:jni` (0 warnings) on real `.kbin` files and real WAV clips, including live JNI→JVM→JNI Chunk-1 `Core12LanguageIdentifier` callback locking `zh` on 25 s Mandarin audio.
- **Weight fidelity & cross-platform determinism:** `0.0` max weight error across all `785/785` Kirinki-Global tensors and `818/818` Kirinki-110M + Edit-14M tensors vs. Core ML / Safetensors, and **`64/64` bit-exact text & token parity** (`52/52` ASR runs + `12/12` Edit-14M pre/post-ITN) between Pixel 11 (Android NDK r30) and Apple M3 Pro C++.

### Real-Device Android Hardware — Google Pixel 11 (Tensor G6, Android 17, Default Flags)

Runtime ISA detected on device: `arm64-neon-fp16-dotprod` (`cores=7`, `perf=5` `{6,2,3,4,5}`; `test_kernels` + `test_models` **0 failures**; `--verify-sha256` **PASS** on both `.kbin` files).

| Model & Profile | Default Threads | Real-Device Parity (64 Runs) | Warm Median RTFx (Max) | `RssAnon` Dirty (Med / Max) | `RssFile` Clean `mmap` | `VmRSS` / `VmHWM` |
|---|---:|---|---:|---:|---:|---:|
| **Kirinki-110M + Edit-14M + ITN (`MAIN_APP_15S`)** | `3T` (auto) | `6/7` vs. Core ML · `6/6` Edit · `7/7` bit-exact vs. M3 Pro | **`81.17×`** (max `91.82×`; `95.57×` sweep; `86.89×` under 50 ms preemption) | **`43.92 MiB`** / `44.23 MiB` | `80.86 MiB` | `125.3 / 126.5 MiB` |
| **Kirinki-Global (`MAIN_APP_15S`)** | `4T` (auto) | `33/35` vs. Core ML (`10/10` FLEURS `en..vi`) · `35/35` bit-exact vs. M3 Pro | **`25.88×`** (max `30.67×`; `32.81×` med / `35.88×` max at `5T`; `28.77×` preempted) | **`76.69 MiB`** / `77.07 MiB` | `135.64 MiB` | `212.6 / 214.0 MiB` |
| **Kirinki-Global (`KEYBOARD_RESIDENT_5S`)** | `4T` (auto) | `8/10` vs. Core ML 5 s · `10/10` bit-exact vs. M3 Pro | **`22.57×`** (1-ch `29.10×` / max `30.30×`; `25.63×` med / `36.19×` max at `5T`) | **`31.28 MiB`** (`30.86` 1-ch) / `31.42 MiB` | `135.63 MiB` | `167.2 / 167.5 MiB` |
| **Standalone Kirinki-Edit-14M (on combined `.kbin`)** | `1T` (Prime) | `6/6` exact pre- & post-ITN | **`17.08 ms`** cold (`10.3–24.1 ms`; `1.46–4.07 ms` warm in 110M) | Demand-paged (`edit.*` only) | — | — |

- **10× consecutive warm `KEYBOARD_RESIDENT_5S` stability (Pixel 11, default `4T`):** **`0.000 MiB`** `RssAnon` growth across runs 2–10 (`30.85 → 30.85 MiB` on `en_short_stutter_4s` at `27.67×` med / `30.08×` max; `31.27 → 31.27 MiB` on `fleurs_en_10s` at `21.57×` med), confirming zero memory leak and compact `lmkd`-safe dirty RSS.
- **NEON vs. scalar speedup on Pixel 11 (`fleurs_en_10s`):** **`27.3×`** on Kirinki-Global (`7,487 ms` scalar) and **`38.5×`** on Kirinki-110M+Edit (`4,260 ms` scalar).

### Desktop ARM64 CPU Reference (Apple M3 Pro ARM64 CPU, 5 P-Cores)

| Model & Profile | Core ML Parity (Real Clips) | Warm Median ARM64 CPU RTFx | Clean `mmap` Weights | Scratch Heap | OS Dirty RSS (Med / Max) |
|---|---|---:|---:|---:|---:|
| **Kirinki-Global (`MAIN_APP_15S`)** | `33/35` exact (`10/10` multilingual FLEURS `en..vi` token-identical) | **`42.64×`** (max `48.03×`, `52.0×–59.9×` vs. scalar) | `132.1 MiB` | `73.3 MiB` | **`82.0 MiB`** / `86.1 MiB` |
| **Kirinki-Global (`KEYBOARD_RESIDENT_5S`)** | `8/10` exact vs. Core ML 5 s (6× warm repeats flat: `31.77 -> 32.52 MiB`) | **`35.13×`** (max `47.45×`) | `132.1 MiB` | **`28.6 MiB`** | **`33.5 MiB`** / `34.8 MiB` |
| **Kirinki-110M + Edit-14M + ITN (`MAIN_APP_15S`)** | `6/7` exact raw/final ASR · `6/6` standalone Edit-14M · `288/288` ITN v2 | **`158.30×`** (max `181.74×`, `53.8×` vs. scalar) | `78.5 MiB` | **`40.9 MiB`** | **`48.1 MiB`** / `50.5 MiB` |
| **Standalone Kirinki-Edit-14M (on combined `.kbin`)** | `6/6` exact pre- and post-ITN | **`1.88 ms`** / clip (`1.12–3.15 ms`) | Demand-paged (`edit.*` only) | **`2.0 MiB`** | — |

> **Distribution status:** Deterministic `.kbin` v1 archives (`portable/kirinki-global-v1.zip` and `portable/kirinki-110m-v2-719d142a0191ac46.zip`, plus legacy `portable/kirinki-110m-v1.zip` for `0.1.0`/`v0.2.0` compatibility) are generated by `scripts/export_portable_kbin.py` for single-repo-per-model hosting under `FeanorLabs/Kirinki-Global` and `FeanorLabs/Kirinki-110M`.
