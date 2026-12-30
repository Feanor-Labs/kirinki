![Kirinki: On-device speech recognition and dictation cleanup SDK by Feanor Labs](assets/kirinki_banner.png)

# Kirinki

**Kirinki** is an open-source SDK and family of compact on-device speech-to-text and dictation cleanup models for iPhone, iOS keyboard extensions, Android (`arm64-v8a` / `x86_64`), macOS, Linux, Python, ONNX, and WebAssembly, built by [Feanor Labs](https://huggingface.co/FeanorLabs) for [Auri](https://auri.ai). Choose between **`Kirinki-Global` (`135 MB` Core ML / `133 MB` `.kbin`, 12 languages, Apache-2.0)** for multilingual accuracy with single-pass filler removal, or **`Kirinki-110M v2 + Edit-14M` (`77 MB` Core ML / `76 MB` `.kbin`, English)** for `500×` speed, deterministic self-correction, and cross-platform deployment.

[![Kirinki-Global HF](https://img.shields.io/badge/Kirinki--Global-135%20MB%20%C2%B7%2012%20Languages-0D9488?style=flat-square)](https://huggingface.co/FeanorLabs/Kirinki-Global)
[![Kirinki-110M HF](https://img.shields.io/badge/Kirinki--110M%20v2-77%20MB%20%C2%B7%20English-0F766E?style=flat-square)](https://huggingface.co/FeanorLabs/Kirinki-110M)
[![SwiftPM](https://img.shields.io/badge/SwiftPM-iOS%2017%2B%20%7C%20macOS%2014%2B-F05138?style=flat-square)](#1-swift-package-ios-ios-keyboard-extensions--macos)
[![Android C++20/NEON](https://img.shields.io/badge/Android-C%2B%2B20%20NEON%20%7C%20Kotlin-3DDC84?style=flat-square)](#3-android-sdk--portable-c20--arm64-neon-runtime)

## Choose Your Model

Model weights live in separate Hugging Face repositories and download on demand. Adopting one model never pulls the other.

| Spec | [Kirinki-Global](https://huggingface.co/FeanorLabs/Kirinki-Global) | [Kirinki-110M + Edit-14M](https://huggingface.co/FeanorLabs/Kirinki-110M) |
| :--- | :--- | :--- |
| **Best for** | Multilingual apps (12 languages), pure Apache-2.0, single-pass filler removal | Ultra-small `500×` English dictation, deterministic self-correction, ONNX & browser WASM |
| **Core ML / Portable `.kbin` download** | **135 MB** Core ML · **133 MB** `.kbin` ZIP (`139 MB` `.kbin`) | **77.5 MB** (`73.9 MiB`) Core ML · **75.8 MB** `.kbin` ZIP (`82.3 MB` `.kbin`) |
| **Languages** | 12: English, Spanish, French, German, Italian, Portuguese, Polish, Chinese, Japanese, Korean, Arabic, Vietnamese (auto-detect) | English |
| **Formats** | Core ML, Portable `.kbin` v1 (Android/C++20 NEON), Hugging Face Safetensors (`transformers >= 5.27.0`) | Core ML, Portable `.kbin` v1 (Android/C++20 NEON), INT8 ONNX Runtime, NVIDIA NeMo (`Kirinki-110M.nemo`), Safetensors, WebAssembly |
| **Open ASR English (with LibriSpeech)** | **4.96%** (matches `2.51 GB` Parakeet v3 at `4.94%`, beats `3.09 GB` Whisper large-v3 at `6.04%`) | **6.72%** *(v1 Core ML ANE; beats `3.09 GB` Whisper large-v3 on SPGISpeech, AMI, and VoxPopuli)* |
| **Open ASR v1.18 / v1.19 English** | **6.27%** (beats Parakeet v3 `6.38%`, Qwen3-ASR `6.60%`, Whisper large-v3 `7.84%`) | **7.84%** *(v2 official HF Jobs H200, `5,530×` RTFx; v1 H200: `8.17%`, v1 Core ML ANE: `8.68%`)* |
| **12-language FLEURS avg** | **5.39%** (`0` empty transcripts across `8,897` clips) | — |
| **Dictation cleanup (DisfluencySpeech)** | **9.10%** (`93%` of fillers removed in one pass) | **10.08%** (zero-hallucination word tagger + self-corrections in `1.1 ms`) |
| **VoiceArena Dictation / Entity ASR** | **8.50%** / **14.56%** (`-25.8%` vs. 110M across 7 accents) | **8.69%** / 19.62% |
| **Speed (Mac / iPhone 15 Pro / 11 Pro)** | `128×` / `104×` app (`34×` keyboard) / `17×` | **`514×`** / **`507×`** / **`72×`** |
| **Peak RAM** | `56 MB` iOS keyboard · `53 MB` Mac app (`267 MB` total) · `77 MB` iPhone 11 Pro | **`27 MB`** Mac app (`121 MB` total) · `39 MB` CPU |
| **License (commercial OK)** | **Apache-2.0** | **CC BY 4.0** (ASR) + **Apache-2.0** (Edit-14M, ITN & SDK) |
| **Deep dive** | [Kirinki-Global Architecture](docs/kirinki-global-architecture.md) · [HF Card](https://huggingface.co/FeanorLabs/Kirinki-Global) | [Kirinki-110M Architecture](docs/kirinki-110m-architecture.md) · [HF Card](https://huggingface.co/FeanorLabs/Kirinki-110M) |

![Size vs English Accuracy — Kirinki Family vs Open-Weight Peers](assets/pareto_size_vs_accuracy.png)

## Quickstart

### 1. Swift Package (iOS, iOS Keyboard Extensions & macOS)

Add `https://github.com/Feanor-Labs/kirinki` in Xcode or `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/Feanor-Labs/kirinki.git", from: "0.3.0")
]
```

```swift
import Kirinki

// Kirinki-Global — Main app (uses Neural Engine on A14+/M-series, auto-routes A13 to CPU)
let globalASR = try await KirinkiGlobalTranscriber.load(
    bundleURL: globalBundleURL,
    profile: .mainAppAutomatic
)
let globalResult = try globalASR.transcribe(wavURL: audioURL, language: nil, mode: .clean) // or .verbatim to keep fillers

// Kirinki-Global — iOS keyboard extension (resident 5-second CPU profile, 56 MB peak RAM)
let keyboardASR = try KirinkiGlobalTranscriber(
    bundleURL: globalBundleURL,
    profile: .keyboardResident5s
)
let kbResult = try keyboardASR.transcribe(samples: pcm16kSamples, language: nil, mode: .clean)

// Kirinki-110M v2 + Kirinki-Edit-14M (77.5 MB English stack, 507x on iPhone 15 Pro)
let enASR = try Kirinki110MTranscriber(bundleURL: en110MBundleURL)
let enResult = try enASR.transcribe(wavURL: audioURL, mode: .clean) // or .verbatim (enResult.rawText always keeps raw output)
```

### 2. Python CLI & Core ML SDK (macOS Apple Silicon)

Install the lightweight Core ML package (no PyTorch or NeMo required):

```bash
pip install "kirinki[coreml] @ git+https://github.com/Feanor-Labs/kirinki.git"
```

```bash
# List available models, sizes, checksums, and licenses
kirinki models

# Kirinki-Global: 12 languages, auto-detect, single-pass Clean filler removal
kirinki transcribe sample.wav --model global --language auto --mode clean

# Keep spoken fillers verbatim ("um", "uh", false starts) in either model
kirinki transcribe sample.wav --model global --language auto --mode verbatim

# Kirinki-Global in 5-second CPU keyboard profile
kirinki transcribe sample.wav --model global --keyboard-mode --mode clean

# Kirinki-110M: English ASR + Kirinki-Edit-14M self-correction + English number formatter
kirinki transcribe sample.wav --model 110m --mode clean

# Standalone Kirinki-Edit-14M + deterministic English number formatter
kirinki edit "Um, meet me at seven, actually eight thirty on v four point two."
```

Python API (both models):

```python
from pathlib import Path
from kirinki import download_coreml_bundle
from kirinki.en_110m import Kirinki110MTranscriber
from kirinki.global_coreml import KirinkiGlobalCoreMLTranscriber

# Kirinki-Global (135 MB, 12 languages + Clean / Verbatim)
with KirinkiGlobalCoreMLTranscriber(download_coreml_bundle("global")) as asr_global:
    res = asr_global.transcribe_file(Path("sample.wav"), language=None, mode="clean")  # or mode="verbatim"
    print(res.text, f"({res.rtfx:.1f}x)")

# Kirinki-110M v2 + Kirinki-Edit-14M + number formatter (77.5 MB English)
asr_110m = Kirinki110MTranscriber(download_coreml_bundle("110m"))
res_en = asr_110m.transcribe_file(Path("sample.wav"), clean=True, itn=True)  # clean=False keeps fillers
print(res_en.text, f"({res_en.rtfx:.1f}x)")
```

### 3. Android SDK & Portable C++20 / ARM64 NEON Runtime

Both models run on Android (`arm64-v8a`, `x86_64`), Linux, and macOS through a **single zero-dependency C++20 / ARM64 NEON runtime (`cpp/`)** and a unified **Android Kotlin/JNI AAR (`android/`, `ai.feanorlabs:kirinki-android`)** with `0.0` weight difference vs. Core ML:

- **Single shared `.kbin` v1 binary format:** Read-only `MAP_SHARED` `mmap` weights with pre-split ARM64 NEON LUTs (`vqtbl1q_u8`/`vqtbl4q_u8`) and runtime-dispatched FP16/DotProd kernels, built-in tied `embed`/`lm_head` offset aliasing, embedded vocabularies, and zero external runtime dependencies (`525 KB` stripped `arm64-v8a` / `516 KB` stripped `x86_64` `libkirinki_jni.so` with Android NDK r30, `c++_shared`).
- **Single-repo-per-model distribution plan:** Portable archives live alongside Core ML under `portable/` in each model's existing Hugging Face repository—`portable/kirinki-global-v1.zip` (`133.23 MB` ZIP / `138.55 MB` `.kbin`) in `FeanorLabs/Kirinki-Global` and `portable/kirinki-110m-v2-719d142a0191ac46.zip` (`75.77 MB` ZIP / `82.32 MB` `kirinki-110m-v2.kbin`) in `FeanorLabs/Kirinki-110M`—downloaded on demand with SHA-256 verification. Legacy v1 archives (`kirinki-110m-coreml.zip` and `portable/kirinki-110m-v1.zip`) remain on Hub `main` untouched for `0.1.0`/`v0.2.0` SDK compatibility.
- **Native CLI & C ABI (`cpp/include/kirinki.h`):**
  ```bash
  cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build cpp/build -j
  ctest --test-dir cpp/build --output-on-failure
  ./cpp/build/kirinki_cli --model global --kbin kirinki-global-v1.kbin --wav sample.wav --mode clean  # or --mode verbatim
  ```
- See [`docs/android-deployment.md`](docs/android-deployment.md) for Kotlin/Gradle integration, `InputMethodService` keyboard `lmkd` guidance, `Core12LanguageIdentifier` / ML Kit hooks, and verified ARM64 CPU telemetry, and [`docs/portable-kbin-spec.md`](docs/portable-kbin-spec.md) for the `.kbin` v1 binary format and C ABI specification.

### 4. Other Cross-Platform Backends (CUDA, ONNX, WebAssembly)

- **Kirinki-Global** requires Python 3.11 or later for the optional Transformers backend (`transformers >= 5.27.0`). The base SDK supports Python 3.10. [FeanorLabs/Kirinki-Global](https://huggingface.co/FeanorLabs/Kirinki-Global) provides the exact FP16 quantized centroids in `model.safetensors` (`887 MB`).
  ```bash
  pip install "kirinki[transformers] @ git+https://github.com/Feanor-Labs/kirinki.git"
  kirinki transcribe sample.wav --model global --backend transformers --language auto --mode clean
  ```
- **Kirinki-110M v2 (ONNX, NeMo, Safetensors):** Ships INT8 ONNX Runtime (`onnx/`), root FP16 STE-QAT NVIDIA NeMo (`Kirinki-110M.nemo`, `229.90 MB` / `219.25 MiB`), and Hugging Face Safetensors (`pytorch_edit/`) on [`FeanorLabs/Kirinki-110M`](https://huggingface.co/FeanorLabs/Kirinki-110M).

See [`examples/swift_quickstart.swift`](examples/swift_quickstart.swift) and [`examples/python_quickstart.py`](examples/python_quickstart.py) for runnable scripts.

## Benchmarks

### 12-Language Accuracy — Kirinki-Global (FLEURS)

![12-Language Speech Recognition Accuracy on FLEURS test](assets/fleurs_12_languages_grid.png)

Across all `8,897` FLEURS test clips (`0` empty transcripts), Kirinki-Global averages **`5.39%`** error at `135 MB`, outperforming `1.88 GB` Qwen3-ASR-0.6B (`8.61%`), `1.02 GB` Rumble-2-Flash (`6.18%`), and every single-language Moonshine model across all 7 overlapping languages, while matching or beating `2.51 GB` Parakeet v3 across shared European languages and adding Chinese, Japanese, Korean, Arabic, and Vietnamese.

| Language | Kirinki-Global (135 MB) | Cohere Nano, base (887 MB) | Granite 5.0 (946 MB) | Rumble-2-Flash (1.02 GB) | Qwen3-ASR-0.6B (1.88 GB) | Parakeet v3 (2.51 GB) | Whisper large-v3 (3.09 GB) | Moonshine (1 lang)² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| English | 4.80% | **3.95%** | 4.60% | 4.67% | 4.11% | 4.84% | **3.95%** | — |
| Spanish | 3.15% | 2.68% | 3.99% | 3.22% | 4.35% | 3.43% | **2.53%** | 4.89% |
| French | 5.93% | **4.31%** | 6.01% | 5.88% | 6.97% | 4.81% | 5.01% | — |
| German | 4.92% | **3.68%** | 4.98% | 5.29% | 6.43% | 5.01% | 3.77% | 7.19% |
| Italian | 2.44% | **1.73%** | 3.33% | 2.72% | 4.98% | 2.75% | 2.09% | — |
| Portuguese | 4.36% | 3.55% | 6.42% | 4.13% | 5.91% | 4.60% | **3.37%** | — |
| Polish | 7.85% | 5.44% | — | 7.04% | 24.44% | 7.14% | **4.49%** | — |
| Chinese (CER) | 10.40% | 8.83% | — | 9.02% | 7.73% | — | **7.61%** | 12.50% |
| Japanese (CER) | 5.01% | **4.17%** | 5.00% | 7.65% | 8.50% | — | 4.61% | 7.99% |
| Korean (CER) | 2.70% | **2.67%** | — | 3.47% | 3.28% | — | 2.69% | 8.90% |
| Arabic | 6.07% | **4.35%** | — | 14.20% | 17.99% | — | 9.50% | 12.56% |
| Vietnamese | 7.05% | **5.54%** | — | 6.89% | 8.68% | — | 8.17% | 10.98% |
| **12-Language Avg¹** | 5.39% | **4.24%** | — | 6.18% | 8.61% | — | 4.82% | — |

¹ Error rate in %, lower is better (WER; CER for Chinese, Japanese, and Korean). Bold marks the lowest error in each row. We scored Kirinki-Global across all 8,897 FLEURS test clips with automatic language detection (`5.38%` with explicit language tags; `6.12%` under strict diacritic-preserving scoring). Peer scores come from Cohere's and Moonshine's model cards; re-scoring Cohere Nano through our evaluator gives `4.42%` vs. `4.24%` on its card, so our scorer is slightly stricter.
² Moonshine ships separate single-language models (`122 MB` for Spanish, German, and Japanese; `72 MB` for Korean; `32 MB` for Arabic, Vietnamese, and Chinese).

### English Accuracy — Open ASR Leaderboard

![English Accuracy on the Open ASR Leaderboard v1.18](assets/english_open_asr.png)

On the **Open ASR Leaderboard (`v1.18` / `v1.19.1`, `69,884` clips across 7 public English benchmarks)**, `Kirinki-Global` averages **`6.27%` WER**, beating `Parakeet TDT 0.6B v3`, `Qwen3-ASR-0.6B`, `Granite 5.0 470M`, `Whisper large-v3`, and `Whisper large-v3-turbo`, while **`Kirinki-110M v2`** reaches **`7.84%` WER** at **`5,530×` pooled H200 RTFx** (official HF Jobs H200 verified on the FP16 STE-QAT `mixed-lut4-lut6`-exact encoder—`0.16 pp` below the `8.00%` Open ASR Pareto bar, `-0.33 pp` vs. v1 H200 `8.17%` and `-0.84 pp` vs. v1 Core ML ANE `8.68%`, matching `Whisper large-v3` and beating `Whisper large-v3-turbo`; plus `URGENT24-Clean` `6.40%` and `VoiceCodeBench` `7.77%` WER). On the **Open ASR suite with LibriSpeech**, `Kirinki-Global` reaches **`4.96%`** (matching `2.51 GB` Parakeet v3 at `4.94%`) and `Kirinki-110M v1` Core ML ANE reaches **`6.72%`** (beating `3.09 GB` Whisper large-v3 on SPGISpeech `2.61%` vs. `2.71%`, AMI `12.97%` vs. `13.63%`, and VoxPopuli `3.89%` vs. `4.53%`). Raw per-dataset JSON logs and scripts live in [`benchmarks/`](benchmarks/), and official Open ASR Leaderboard submissions are open in [PR #371](https://github.com/huggingface/open_asr_leaderboard/pull/371) (`Kirinki-Global`) and [PR #357](https://github.com/huggingface/open_asr_leaderboard/pull/357) (`Kirinki-110M`).

| Model | Size | Languages | License | Open ASR v1.18 / v1.19 WER |
| :--- | :---: | :---: | :---: | :---: |
| Cohere Transcribe 2.0 Nano (base) | 887 MB | 14 | Apache-2.0 | **5.22%**³ |
| Rumble-2-Flash | 1.02 GB | Multilingual | Apache-2.0 | 6.08% |
| **Kirinki-Global** | **135 MB** | **12** | **Apache-2.0** | 6.27% |
| Parakeet TDT 0.6B v3 | 2.51 GB | 25 European | CC BY 4.0 | 6.38% |
| Qwen3-ASR-0.6B | 1.88 GB | 52 | Apache-2.0 | 6.60% |
| Granite 5.0 470M | 946 MB | 7 | Apache-2.0 | 6.84% |
| Whisper large-v3 | 3.09 GB | 99 | MIT | 7.84% |
| **Kirinki-110M v2 + Edit-14M** | **77.5 MB** | **1 (English)** | **CC BY 4.0 / Apache-2.0** | **7.84%**⁴ |
| Whisper large-v3-turbo | 1.62 GB | 99 | MIT | 8.39% |

³ `5.57%` when evaluated under the same uniform verbatim settings as Kirinki-Global (`5.22%` on Cohere's model card).
⁴ `Kirinki-110M v2` official HF Jobs H200 `v1.19.1` 7-set WER (`7.84%`, `5,530×` pooled H200 RTFx: `AMI 10.28%`, `E22 8.90%`, `GigaSpeech 8.56%`, `SPGISpeech 3.05%`, `URGENT24 14.52%`, `Monsoon 5.52%`, `VoxPopuli 4.03%`; plus `URGENT24-Clean 6.40%` and `VoiceCodeBench 7.77%` WER) is verified on the root FP16 STE-QAT `Kirinki-110M.nemo` checkpoint whose `101` `lut4` + `72` `lut6` encoder weights are bit-exact (`0.0` max diff) with the Core ML `Preprocessor.mlmodelc` export (`Kirinki-110M v1` scored `8.17%` on H200 NeMo and `8.68%` on Core ML ANE).

<details>
<summary>Open ASR suite with LibriSpeech (4.96% Kirinki-Global · 6.72% Kirinki-110M v1 Core ML)</summary>

| Model | Size | Languages | License | Avg WER |
| :--- | :---: | :---: | :---: | :---: |
| Cohere Transcribe 2.0 Nano (base) | 887 MB | 14 | Apache-2.0 | **4.54%** |
| Fluid Speech Mini | 253 MB | 1 (English) | Apache-2.0 | 4.62% |
| Bark 3.0 | 163 MB | 1 (English) | CC-BY-NC-4.0 | 4.94% |
| Parakeet TDT 0.6B v3 | 2.51 GB | 25 European | CC BY 4.0 | 4.94% |
| **Kirinki-Global** | **135 MB** | **12** | **Apache-2.0** | 4.96% |
| Whisper large-v3 | 3.09 GB | 99 | MIT | 6.04% |
| Whisper large-v3-turbo | 1.62 GB | 99 | MIT | 6.58% |
| **Kirinki-110M v1 + Edit-14M** | **74.2 MiB** | **1 (English)** | **CC BY 4.0 / Apache-2.0** | 6.72% |
| Moonshine v2 Medium⁵ | 269 MB | 1 (English) | MIT | 7.18% |
| Moonshine v2 Small⁵ | 143 MB | 1 (English) | MIT | 8.42% |
| Moonshine v2 Tiny⁵ | 45 MB | 1 (English) | MIT | 12.85% |

⁵ Moonshine v2 scores come from its official model cards on older uncleaned transcripts and are not directly comparable to the cleaned splits above.

</details>

### Dictation Cleanup & Self-Correction

![Removing Fillers While Transcribing on DisfluencySpeech](assets/clean_mode_disfluencyspeech.png)

Both models clean spoken disfluencies offline on-device without calling an LLM:

- **`Kirinki-Global` (Clean / Verbatim modes):** Clean mode strips **`93%` of spoken fillers** ("um", "uh", "you know", "I mean") and single-word stutters in a single decoding pass for **`9.10%` strict WER** on `DisfluencySpeech` (`250` conversational clips, where leftover fillers count as errors). To keep spoken fillers verbatim (`2.82%` WER, `0.945` filler F1), pass `mode: .verbatim` (Swift), `TranscriptMode.VERBATIM` (Android/Kotlin), `mode="verbatim"` / `--mode verbatim` (Python & CLI), or `KIRINKI_MODE_VERBATIM` (C/C++). Clean mode does not rewrite multi-word self-corrections (*"Let's meet Thursday, sorry, Friday"*); for English multi-word revisions, use `Kirinki-110M + Edit-14M` or chain the standalone `KirinkiEditTagger` (`6.8 MB`, `1.1 ms`) onto `Kirinki-Global`'s English output.
- **`Kirinki-110M + Kirinki-Edit-14M`:** Chains `Kirinki-110M` into a `6.8 MB` 4-bit word-edit tagger (`1.1 ms` on Neural Engine) plus our deterministic English number formatter (`OfflineITNFormatter`, `0 MB`). Because `Kirinki-Edit-14M` only assigns word-level delete/keep/casing/punctuation tags, it removes multi-word self-corrections (`"build 4.2, wait, no, 4.3"` -> `"build 4.3"`) with **zero hallucination** and reaches **`10.08%` strict WER** on `DisfluencySpeech` (cutting `2.78 pp` vs. `12.86%` raw ASR). Pass `mode: .verbatim` (Swift), `TranscriptMode.VERBATIM` (Android/Kotlin), `clean=False` / `--mode verbatim` (Python & CLI), or `KIRINKI_MODE_VERBATIM` (C/C++) to skip the edit pass and keep fillers verbatim.

![Kirinki-110M Three-Stage Zero-Hallucination Pipeline](assets/kirinki_pipeline_architecture.png)

On **VoiceArena Dictation** (`151` real dictated messages), `Kirinki-Global` Clean mode + number formatter scores **`8.50%` WER** and `Kirinki-110M + Edit-14M` + number formatter scores **`8.69%` WER**. On **VoiceArena Entity ASR** (`931` clips with names, numbers, and codes across 7 English accents), `Kirinki-Global` scores **`14.56%` WER** vs. `19.62%` for `Kirinki-110M` (`-25.8%` relative error across all 7 accents).

| Spoken | Cleaned output | Model |
| :--- | :--- | :--- |
| "uh uh uh, well, not that much. Just, uh, I mean, I wasn't a great asset to them or anything." | "well, not that much. Just, I wasn't a great asset to them or anything." | Kirinki-Global (Clean) |
| "Hi, I'm, I'm returning the modem, the router, and the power cords for account eight, eight two oh one four. Can I just drop them at the Elm Street store?" | "Hi, I'm returning the modem, the router, and the power cords for account eight, 82014. Can I just drop them at the Elm Street store?" | Kirinki-Global (Clean + ITN) |
| "This started in build four point two wait, no, four point three. when we added the prefetching." | "This started in build 4.3. when we added the prefetching." | Kirinki-110M + Edit-14M + ITN |

### Apple Silicon Speed & Core ML Memory

![Apple Silicon Speed and Core ML Memory for Kirinki-110M and Kirinki-Global](assets/apple_silicon_speed_and_ram.png)

| Model | Device | Runs on | Speed | Peak RAM |
| :--- | :--- | :--- | :---: | :---: |
| **Kirinki-110M + Edit-14M** | Mac M3 Pro | Neural Engine | 514× real time | 27 MB app (121 MB total) |
| **Kirinki-110M + Edit-14M** | iPhone 15 Pro | Neural Engine | 507× real time | 27–39 MB |
| **Kirinki-110M + Edit-14M** | iPhone 11 Pro (4 GB A13) | CPU | 72× real time | 39 MB |
| **Kirinki-Global** | Mac M3 Pro | Neural Engine | 128× real time | 53 MB app (267 MB total) |
| **Kirinki-Global** | iPhone 15 Pro, main app | Neural Engine | 104× real time | 312 MB |
| **Kirinki-Global** | iPhone 15 Pro, keyboard extension | CPU, 5-second chunks | 34× real time | 56 MB |
| **Kirinki-Global** | iPhone 11 Pro (4 GB A13) | CPU (auto-selected) | 17× real time | 77 MB |

The Swift SDK selects Neural Engine or CPU automatically (routing A13 devices to CPU so `Kirinki-Global` stays at `77 MB` instead of hitting a `1.18 GB` fallback). In iOS keyboard extensions, use `.keyboardResident5s`: Apple does not publish a fixed keyboard RAM limit, and keeping the 5-second CPU profile loaded holds `Kirinki-Global` flat at `56 MB` across repeated dictations. See [`docs/ios-keyboard-deployment.md`](docs/ios-keyboard-deployment.md) for the full iOS deployment guide.

### Portable C++20 / ARM64 NEON Speed & Memory (`.kbin` v1)

Verified directly on **Google Pixel 11** (Google Tensor G6 `1+4+2` 7-core ARM64, Android 17 / SDK 37, default flags `--threads 0`, `Thermal Status: 0`, **`64/64` bit-exact text & token parity** vs. Apple M3 Pro C++) and on Apple M3 Pro pure-CPU ARM64 (`5` P-cores, `-O3`) running the identical `libkirinki.a` kernels (`525 KB` stripped `arm64-v8a` / `516 KB` stripped `x86_64` `libkirinki_jni.so` with Android NDK r30, verified under OpenJDK 21 `-Xcheck:jni` with `0` warnings).

#### Google Pixel 11 (Tensor G6, Android 17 — Real Device, Default Flags)

| Model & Profile | Parity (64 Runs) | Warm Median Speed (Max) | `RssAnon` Dirty (Med / Max) | `RssFile` Clean `mmap` | `VmRSS` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Kirinki-110M + Edit-14M + ITN (`MAIN_APP_15S`, auto `3T`)** | `6/7` Core ML · `6/6` Edit · `7/7` M3 Pro | **`81.17×`** (max `91.82×`; `86.89×` preempted) | **`43.92 MiB`** / `44.23 MiB` | `80.86 MiB` | `125.3 MiB` |
| **Kirinki-Global (`MAIN_APP_15S`, auto `4T`)** | `33/35` Core ML (`10/10` FLEURS `en..vi`) · `35/35` M3 Pro | **`25.88×`** (max `30.67×`; `32.81×` / `35.88×` at `5T`) | **`76.69 MiB`** / `77.07 MiB` | `135.64 MiB` | `212.6 MiB` |
| **Kirinki-Global (`KEYBOARD_RESIDENT_5S`, auto `4T`)** | `8/10` Core ML 5 s · `10/10` M3 Pro (`0.00 MiB` 10× drift) | **`22.57×`** (1-ch `29.10×` / max `30.30×`; `36.19×` at `5T`) | **`31.28 MiB`** (`30.86` 1-ch) / `31.42 MiB` | `135.63 MiB` | `167.2 MiB` |
| **Standalone Kirinki-Edit-14M (auto `1T` Prime)** | `6/6` exact pre- & post-ITN | **`17.08 ms`** cold (`1.46–4.07 ms` warm in 110M) | Demand-paged | — | — |

#### Desktop ARM64 CPU Reference (Apple M3 Pro, 5 P-Cores)

| Model & Profile | Core ML Parity | Warm Median ARM64 CPU Speed | Clean `mmap` Weights | Scratch Heap | OS Dirty RSS (Med / Max) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Kirinki-110M + Edit-14M + ITN (`MAIN_APP_15S`)** | `6/7` exact ASR · `6/6` Edit · `288/288` ITN | **`158.30×`** (max `181.74×`) | `78.5 MiB` | `40.9 MiB` | `48.1 MiB` / `50.5 MiB` |
| **Kirinki-Global (`MAIN_APP_15S`)** | `33/35` exact (`10/10` FLEURS `en..vi`) | **`42.64×`** (max `48.03×`) | `132.1 MiB` | `73.3 MiB` | `82.0 MiB` / `86.1 MiB` |
| **Kirinki-Global (`KEYBOARD_RESIDENT_5S`)** | `8/10` exact vs. Core ML 5 s | **`35.13×`** (max `47.45×`) | `132.1 MiB` | `28.6 MiB` | `33.5 MiB` / `34.8 MiB` |
| **Standalone Kirinki-Edit-14M** | `6/6` exact pre- & post-ITN | **`1.88 ms`** / clip (`1.12–3.15 ms`) | Demand-paged | `2.0 MiB` | — |

See [`docs/android-deployment.md`](docs/android-deployment.md) for the full Pixel 11 telemetry, NDK r30 size breakdown, ARMv8.0 safety audit, and `InputMethodService` memory guidance.

## Enterprise & Custom Deployments

Both **`Kirinki-Global` (`Apache-2.0`)** and **`Kirinki-110M + Edit-14M` (`CC BY 4.0` + `Apache-2.0`)** allow commercial use with zero non-commercial clauses and zero cloud dependencies. Feanor Labs partners with product teams and enterprises on:

- **Offline and regulated voice workflows:** Air-gapped on-device transcription for healthcare, legal, financial, and mobile apps where audio never leaves the device.
- **Domain and accent adaptation:** Custom distillation, terminology tuning, and mixed-bit quantization for clinical notes, financial terms, regional accents, or noisy environments.
- **Edge targets and SDK integration:** Custom Core ML, Android, ONNX Runtime, and embedded deployments under strict RAM and download budgets.
- **Commercial support:** Integration engineering, regression test suites, and custom model releases.

Open a GitHub discussion or reach out via [Feanor Labs](https://huggingface.co/FeanorLabs).

## Repository Layout

```text
.
├── Package.swift                  # Swift Package (`Kirinki`) for iOS 17+ / macOS 14+
├── Sources/Kirinki/               # Swift Core ML SDK for Kirinki-110M and Kirinki-Global
├── Tests/KirinkiTests/            # Swift unit tests (`swift test`)
├── cpp/                           # Portable C++20 / ARM64 NEON `.kbin` v1 engine, C ABI (`kirinki.h`), CLI & tests
├── android/                       # Unified Android Kotlin/JNI AAR (`ai.feanorlabs:kirinki-android`) for both models
├── pyproject.toml                 # Python SDK & `kirinki` CLI
├── python/kirinki/                # Core ML runners, Transformers runner, OfflineITNFormatter, CLI & registry
├── python/tests/                  # Python pytest suite (`pytest`)
├── benchmarks/                    # Standalone Swift RAM harnesses and verified JSON results
├── docs/                          # Architecture deep-dives, iOS keyboard guide, and Android deployment guide
├── examples/                      # Runnable Python and Swift quickstart scripts
└── assets/                        # Benchmark and architecture visuals for both models
```

## Licensing & Attribution

- **SDK & Runtime Code (`Sources/`, `cpp/`, `android/`, `python/`, `benchmarks/`, `examples/`):** [Apache License 2.0](LICENSE).
- **`Kirinki-Global` weights:** [Apache License 2.0](https://huggingface.co/FeanorLabs/Kirinki-Global), derived from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).
- **`Kirinki-110M` ASR weights:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), derived from [`nvidia/parakeet-tdt_ctc-110m`](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m).
- **`Kirinki-Edit-14M` weights & `OfflineITNFormatter`:** [Apache License 2.0](LICENSE), derived from [`google/electra-small-discriminator`](https://huggingface.co/google/electra-small-discriminator).

See [`NOTICE`](NOTICE) for full third-party attributions.

## Citation

```bibtex
@misc{feanorlabs2026kirinkiglobal,
  title        = {Kirinki-Global: A 135 MB On-Device 12-Language Speech Recognition and Dictation Model for Apple Silicon},
  author       = {Feanor Labs},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/FeanorLabs/Kirinki-Global}},
  note         = {Apache-2.0 quantized derivative of CohereLabs/cohere-transcribe-2.0-nano}
}

@misc{feanorlabs2026kirinki110m,
  title        = {Kirinki-110M + Kirinki-Edit-14M: A 74 MB On-Device English Dictation Stack for Apple Silicon and iOS Keyboard Extensions},
  author       = {Feanor Labs},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/FeanorLabs/Kirinki-110M}}
}
```
