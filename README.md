![Kirinki — On-Device Speech & Disfluency Models + SDK by Feanor Labs](assets/kirinki_banner.png)

# Kirinki

**Sub-140 MB on-device speech recognition and disfluency-cleaning models with native Apple Silicon (Core ML / SwiftPM) and cross-platform Python runtimes — built by [Feanor Labs](https://huggingface.co/FeanorLabs).**

[![Kirinki-110M HF](https://img.shields.io/badge/Hugging%20Face-Kirinki--110M%20(74.2%20MB)-0D9488?style=flat-square)](https://huggingface.co/FeanorLabs/Kirinki-110M)
[![Kirinki-Global HF](https://img.shields.io/badge/Hugging%20Face-Kirinki--Global%20(135.1%20MB)-0F766E?style=flat-square)](https://huggingface.co/FeanorLabs/Kirinki-Global)
[![Live WASM Demo](https://img.shields.io/badge/Live%20Demo-In--Browser%20WASM-4F46E5?style=flat-square)](https://huggingface.co/spaces/FeanorLabs/Kirinki-110M-Demo)
[![SwiftPM](https://img.shields.io/badge/SwiftPM-iOS%2017%2B%20%7C%20macOS%2014%2B-F05138?style=flat-square)](#3-swift-package-ios-keyboard-extensions--macos)
[![License](https://img.shields.io/badge/SDK%20%26%20Global-Apache--2.0-475569?style=flat-square)](#licensing--attribution)

Kirinki is a commercially permissive, 100% offline speech stack engineered for environments where cloud latency, privacy boundaries, or OS memory ceilings disqualify standard ASR models — from **iOS keyboard extensions (`~120 MiB` Jetsam limit)** and **4 GB legacy phones** to **Apple Silicon desktops**, **cross-platform ONNX/WebAssembly**, and **air-gapped enterprise deployments**.

**Jump to:** [Model Comparison](#model-family) · [Quickstart](#quickstart) · [Kirinki-110M + Edit-14M](#kirinki-110m--kirinki-edit-14m-742-mb-english-stack) · [Kirinki-Global](#kirinki-global-1351-mb-12-language-stack) · [Enterprise](#enterprise--custom-deployments) · [Benchmarks](benchmarks/README.md)

---

## Model Family

Weights live in separate Hugging Face repositories and are downloaded on demand — adopting one model never pulls the other.

| Model | Best For | Languages | Core ML ZIP / Disk | Formats | License (Commercial OK) | Open ASR Classic 7-Set ↓ | Open ASR v1.18.0 7-Set ↓ | DisfluencySpeech Clean ↓ | Peak RAM (`phys_footprint`) | Throughput (Mac ANE / iPhone 15 Pro) | Deep Dive & HF |
|---|---|---|---:|---|---|---:|---:|---:|---:|---|---|
| **[Kirinki-110M + Edit-14M](#kirinki-110m--kirinki-edit-14m-742-mb-english-stack)** | Ultra-fast, smallest English dictation + deterministic self-correction & ITN + ONNX/WASM | **English (`en`)** | **74.15 MB** / 79.87 MB | Core ML, ONNX INT8, NeMo, Safetensors, WASM | **CC BY 4.0** *(ASR)* + **Apache-2.0** *(Edit + ITN)* | **6.72%** *(beats Whisper large-v3 on 3/7)* | 8.68% | **8.93%** OASR / **10.08%** strict *(zero-hallucination tagger)* | **27.3 MB** *(Mac ANE)* / **39.3 MB** *(CPU)* | **514.2×** Mac / **506.5×** iPhone ANE / **72.0×** iPhone 11 Pro | [Architecture](docs/kirinki-110m-architecture.md) · [`HF`](https://huggingface.co/FeanorLabs/Kirinki-110M) |
| **[Kirinki-Global](#kirinki-global-1351-mb-12-language-stack)** | Highest accuracy, 12 languages + `auto_lid`, pure Apache-2.0, single-pass `<\|clean\|>` | **12 languages (`core12`)**¹ | **135.11 MB** / 141.78 MB | Core ML (`KEBD v1`), HF Safetensors (`transformers`) | **Apache-2.0** | **4.96%** | **6.27%** *(beats Parakeet-0.6B v3)* | **9.10%** *(single-pass `<\|clean\|>`, 93.3% fillers removed)* | **56.28 MiB** *(iPhone 15 Pro resident `5 s` KB)* / **53.44 MiB** *(Mac ANE)* | **128.1×** Mac / **103.9×** iPhone ANE / **34.3×** KB CPU | [Architecture](docs/kirinki-global-architecture.md) · [`HF`](https://huggingface.co/FeanorLabs/Kirinki-Global) |

> ¹ `core12`: `en, es, fr, de, it, pt, pl, zh, ja, ko, ar, vi`.

---

## Quickstart

### 1. Python CLI & Zero-PyTorch Core ML SDK (macOS Apple Silicon)

Install the Python package with Apple Core ML support (zero PyTorch or NeMo required):

```bash
pip install "kirinki[coreml] @ git+https://github.com/Feanor-Labs/kirinki.git"
```

```bash
# Inspect available models, sizes, checksums, and licenses
kirinki models

# Kirinki-110M: English ASR + Kirinki-Edit-14M self-correction + Offline ITN v2
kirinki transcribe sample.wav --model 110m --mode clean

# Standalone Kirinki-Edit-14M self-correction + deterministic Offline ITN v2
kirinki edit "Um, meet me at seven, actually eight thirty on v four point two."

# Kirinki-Global: 12-language ASR with auto language ID + native <|clean|> filler removal
kirinki transcribe sample.wav --model global --language auto --mode clean

# Kirinki-Global in resident 5 s .cpuOnly keyboard-envelope mode
kirinki transcribe sample.wav --model global --keyboard-mode --mode clean
```

Python API (both models):

```python
from pathlib import Path
from kirinki import download_coreml_bundle
from kirinki.en_110m import Kirinki110MTranscriber
from kirinki.global_coreml import KirinkiGlobalCoreMLTranscriber

# Option A: Kirinki-110M + Kirinki-Edit-14M + Offline ITN v2 (74.2 MB English)
asr_110m = Kirinki110MTranscriber(download_coreml_bundle("110m"))
res_en = asr_110m.transcribe_file(Path("sample.wav"), clean=True, itn=True)
print(res_en.text, f"({res_en.rtfx:.1f}x RTFx)")

# Option B: Kirinki-Global (135.1 MB, 12 languages + <|verbatim|>/<|clean|>)
with KirinkiGlobalCoreMLTranscriber(download_coreml_bundle("global")) as asr_global:
    res_gl = asr_global.transcribe_file(Path("sample.wav"), language=None, mode="clean")
    print(res_gl.text, f"({res_gl.rtfx:.1f}x RTFx)")
```

### 2. Cross-Platform Backends (Linux, Windows, CUDA, Android, WebAssembly)

- **Kirinki-110M:** Ships **INT8 ONNX Runtime** (`onnx/`), **NVIDIA NeMo** (`nemo/kirinki-110m.nemo`), and **Hugging Face Safetensors** (`pytorch_edit/`) on [`FeanorLabs/Kirinki-110M`](https://huggingface.co/FeanorLabs/Kirinki-110M), plus an in-browser WebAssembly demo at [`FeanorLabs/Kirinki-110M-Demo`](https://huggingface.co/spaces/FeanorLabs/Kirinki-110M-Demo).
- **Kirinki-Global:** Ships FP16 LUT-centroid-exact `model.safetensors` (`0.0` max abs diff vs. Core ML quantized tensors) for standard `transformers >= 5.27.0`:
  ```bash
  pip install "kirinki[transformers] @ git+https://github.com/Feanor-Labs/kirinki.git"
  kirinki transcribe sample.wav --model global --backend transformers --language auto --mode clean
  ```

### 3. Swift Package (iOS, Keyboard Extensions & macOS)

Add `Kirinki` in Xcode or `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/Feanor-Labs/kirinki.git", from: "0.1.0")
]
```

```swift
import Kirinki

// Kirinki-110M + Kirinki-Edit-14M (74.2 MB English stack, ~507x RTFx on iPhone 15 Pro ANE)
let enASR = try Kirinki110MTranscriber(bundleURL: en110MBundleURL)
let enResult = try enASR.transcribe(wavURL: audioURL, mode: .clean)

// Kirinki-Global — Main App (inspects MLComputePlan; ANE on A14+/M-series, auto .cpuOnly on A13)
let globalASR = try await KirinkiGlobalTranscriber.load(
    bundleURL: globalBundleURL,
    profile: .mainAppAutomatic
)
let globalResult = try globalASR.transcribe(wavURL: audioURL, language: nil, mode: .clean)

// Kirinki-Global — iOS Keyboard Extension (resident 5 s .cpuOnly, 56.28 MiB peak phys_footprint)
let keyboardASR = try KirinkiGlobalTranscriber(
    bundleURL: globalBundleURL,
    profile: .keyboardResident5s
)
let kbResult = try keyboardASR.transcribe(samples: pcm16kSamples, language: nil, mode: .clean)
```

See [`examples/swift_quickstart.swift`](examples/swift_quickstart.swift) and [`examples/python_quickstart.py`](examples/python_quickstart.py) for complete runnable examples.

---

## Kirinki-110M + Kirinki-Edit-14M (74.2 MB English Stack)

**Kirinki-110M** combines three specialized stages into a single **`74.15 MB`** compressed Core ML archive (**`79.87 MB`** unpacked on disk):

1. **`Kirinki-110M`** (`72.82 MB` Core ML): Mixed `lut4-pgc16` (60.9% encoder params) / `lut6-pgc16` (39.1%) FastConformer-TDT-CTC English ASR derived from `nvidia/parakeet-tdt_ctc-110m`, adapted via 1,024-token knowledge distillation from `nvidia/parakeet-tdt-0.6b-v2` and 40% WiSE-FT weight interpolation.
2. **`Kirinki-Edit-14M`** (`6.84 MB` Core ML + `0.22 MB` vocab): 4-bit STE-QAT non-autoregressive 16-class word-edit tagger derived from `google/electra-small-discriminator` (`96.37%` val deletion F1, `0.047%` clean false-delete rate) that strips fillers, stutters, and mid-sentence self-corrections in **`1.13 ms`** on ANE. Because it can only assign word-level `DELETE` / `KEEP` / casing / punctuation tags, **it cannot hallucinate words outside stage-1 ASR**.
3. **`OfflineITNFormatter`** (`0 MB`, `< 0.2 ms`): Deterministic English Inverse Text Normalization (`python/kirinki/itn.py`) covering numbers, currencies, percentages, times, dates, software versions, phone numbers, invoice IDs, and domains.

![Kirinki Three-Stage Core ML Pipeline](assets/kirinki_pipeline_architecture.png)

### Open ASR Leaderboard (English) & Sub-100 MB Pareto Frontier

Evaluated on Apple Silicon ANE across **11 public Open ASR English splits (`169.89 h`, `77,598` clips, `0` crashes)** using the exact vendored `huggingface/open_asr_leaderboard` `EnglishTextNormalizer`:

![Kirinki-110M Size vs Accuracy Pareto Frontier](assets/pareto_size_vs_accuracy.png)

| Model | Download Size | License | Runtime | Classic 7-Set Avg ↓ | LS Clean | LS Other | AMI-C | E22-AA | Giga-C | SPGI | VoxPop-AA |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kirinki-110M + Edit-14M** | **74.2 MB** | **CC BY 4.0 / Apache-2.0** | **Core ML (ANE)** | **6.72%** | **2.54%** | **5.41%** | **12.97%** | **10.13%** | **9.49%** | **2.61%** | **3.89%** |
| Whisper large-v3-turbo (`v1.13.2`) | 1.62 GB | MIT | GPU BF16 | 6.58% | 2.13% | 3.71% | 13.88% | 8.09% | 8.47% | 2.79% | 7.02% |
| Whisper large-v3 (`v1.13.2`) | 9.26 GB | MIT | GPU BF16 | 6.04% | 1.56% | 3.52% | 13.63% | 7.99% | 8.35% | 2.71% | 4.53% |
| Parakeet TDT 0.6B v3 (`v1.13.2`) | 2.51 GB | CC BY 4.0 | NeMo | 4.94% | 1.52% | 3.13% | 9.42% | 5.85% | 7.99% | 3.63% | 3.05% |
| Fluid Speech Mini *(no edit)* | 253 MB | Apache-2.0 | Core ML | 4.62% | 1.45% | 3.25% | 8.34% | 6.29% | 7.67% | 3.56% | 1.76% |

- **Beats `9.26 GB` `Whisper large-v3` (`125×` larger) on 3 of 7 sets:** **SPGISpeech** (`2.61%` vs `2.71%`), **AMI-Cleaned** (`12.97%` vs `13.63%`), and **VoxPopuli-AA-Cleaned** (`3.89%` vs `4.53%`).
- **Compact & Edge peers:** Across the unchanged splits (`LS Clean`, `LS Other`, `SPGISpeech`), `74.2 MB` Kirinki (`2.54%` / `5.41%` / `2.61%`) cuts errors by **55%–65%** vs. `Whisper tiny.en` (`5.66%` / `15.45%` / `5.93%`) and beats `Moonshine v2 Small` (`2.49%` / `6.78%` / `3.19%`) and `Niagara-84M` (`3.05%` / `7.62%` / `2.62%`). Scores **`6.38%`** on Classic 8-Set (+TED-LIUM v3 `3.97%`), **`7.13%`** on `v1.5.0`, and **`8.68%`** on the Dec 2026 `v1.19.1` 7-set suite.

![Open ASR Leaderboard Breakdown and ANE Scorecard](assets/open_asr_leaderboard_breakdown.png)

### Disfluency Cleanup, Self-Correction & Accented Entities

![DisfluencySpeech and VoiceArena Dictation Cleanup](assets/disfluency_and_dictation_cleanup.png)

- **`amaai-lab/DisfluencySpeech` (`250` clips, `27.22 min`):** **`8.93%`** Open-ASR WER / **`10.08%`** strict filler-preserving WER at **`173 ms/min`** (`347×` RTFx on Mac ANE), outperforming `Whisper large-v3-turbo` (`10.21%`, `1,339 ms/min` on H200) and `Parakeet TDT 0.6B v3` (`16.57%`). Adding `Kirinki-Edit-14M` costs **`1.08 ms`/clip** and cuts strict cleaned WER by **`-2.78 pp`** (`12.86%` → `10.08%`).
- **`VoiceArena/Dictation_Dataset` (`151` clips):** Cuts intended-text Basic WER by **41.6% relative** vs. prior int8 110M (`15.25%` → **`8.91%`**; **`7.88%`** Open-ASR norm; **`8.69%`** ITN-norm) at **`514.2×` RTFx** (`36.1 ms` median total).
- **`VoiceArena/Entity_ASR_Dataset` (`931` clips across 7 English accents, `5.92 h`):** `OfflineITNFormatter` cuts Basic Entity WER by **`-13.04 pp`** (`35.44%` → **`22.40%`**; **`19.62%`** Open-ASR norm) at **`496.1×` RTFx**.

| Stage-1 Raw ASR (`Kirinki-110M`) | Final `.clean` Output (`+ Kirinki-Edit-14M + ITN v2`) | Behavior |
|---|---|---|
| *"This started in build four point two wait, no, four point three. when we added the prefetching."* | *"This started in build **4.3.** when we added the prefetching."* | Deletes retracted version and formats `4.3`. |
| *"Q four budget review. Marketing is at sixty two percent... fourteen thousand two hundred... under budget slash twenty twenty six"* | *"**Q4** budget review. Marketing is at **62%**... **14,200**... under **budget/2026**"* | Formats quarter, percent, number, and path deterministically. |
| *"But I also think we've I think I've let it go on too long."* | *"But I also think I've let it go on too long."* | Resolves false-start self-repair with zero hallucination. |

### Apple Silicon Telemetry & 10-Model Darwin `phys_footprint` RAM Comparison

![Kirinki-110M Apple Silicon Speed and Core ML Runtime RAM](assets/apple_silicon_on_device_speed.png)

Measured apples-to-apples with [`benchmarks/measure_coreml_ram.swift`](benchmarks/measure_coreml_ram.swift) (`1.64 MB` empty baseline, Mach `TASK_VM_INFO` every 10 ms; full JSON in [`benchmarks/results/giant_ram_benchmark.json`](benchmarks/results/giant_ram_benchmark.json)):

| Model (Core ML, Apple Silicon ANE) | Core ML Disk | Peak Jetsam `phys_footprint` ↓ | ANE Offload (`neural_nofootprint`) | Peak Total Memory ↓ | CPU-Only Peak `phys_footprint` ↓ | License |
|---|---:|---:|---:|---:|---:|---|
| **Kirinki-110M + Edit-14M** | **79.6 MB** *(74.2 MB ZIP)* | **27.3 MB** | **94.1 MB** | **121.4 MB** | **39.3 MB** | CC BY 4.0 / Apache-2.0 |
| `nvidia/parakeet-tdt_ctc-110m` *(stock FP16)* | 216.9 MB | 21.8 MB | 224.6 MB | 246.4 MB | 70.4 MB | CC BY 4.0 |
| Fluid Speech Mini *(no edit)* | 240.9 MB | 51.1 MB | 259.5 MB | 310.6 MB | 74.1 MB | Apache-2.0 |
| Bark 3.0 *(encoder only, non-commercial)* | 182.2 MB | 48.9 MB | 364.1 MB | 413.0 MB | 982.9 MB | CC-BY-NC-4.0 |
| NVIDIA Parakeet TDT `0.6B v3` *(FP16)* | 460.6 MB | 91.7 MB *(125.5 MB cold)* | 467.8 MB | 559.4 MB | 81.4 MB | CC BY 4.0 |
| Cohere Transcribe 2 Nano *(8-bit)* | 505.7 MB | 122.4 MB | 649.2 MB | 771.6 MB | 286.3 MB | Apache-2.0 |
| OpenAI Whisper `large-v3` *(FP16)* | 2,947.2 MB | 156.2 MB | 0.1 MB *(CPU fallback)* | 2,687 MB | 121.3 MB | MIT |
| OpenAI Whisper `large-v3-turbo` *(FP16)* | 1,550.8 MB | 212.2 MB | 335.6 MB | 2,719 MB | 203.8 MB | MIT |

**Physical iPhone verification:** **`506.5×` median RTFx** (`45.0 ms` ASR p50, `1.29 ms` Edit p50, `1.93 s` install) on **iPhone 15 Pro (A17 Pro ANE)**, **`232.8×`** on iPhone 15 Pro `.cpuOnly`, and **`72.0×` median RTFx** (`3.98 s` install) on a **2019 4 GB iPhone 11 Pro (A13)**.

👉 Full 11-split Open ASR table, compact model comparison, 7-accent Entity ASR breakdown, bundle inventory, and QAT recipe: **[`docs/kirinki-110m-architecture.md`](docs/kirinki-110m-architecture.md)**.

---

## Kirinki-Global (135.1 MB 12-Language Stack)

**Kirinki-Global** is an **Apache-2.0** mixed-precision (`lut2` / `lut3` / `lut4`, `pgc16`) quantization-aware fine-tune (`3,800.82` audio-hours across `906/906` speaker-diversified shards) of `CohereLabs/cohere-transcribe-2.0-nano` (`0.44B` untied / `459M` tied parameters). By pairing structural sensitivity-guided palettization with unused `TimingHeads` removal and **`KEBD v1` install-time tied-embedding deduplication** (reconstructing `embed_lut3.bin` directly from `CohereDecoderStep.mlmodelc/weights/weight.bin` in `27.8 ms` and mapping it read-only via `MAP_SHARED` `mmap` for `0` dirty Jetsam bytes), Kirinki-Global shrinks the `886.56 MB` FP16 checkpoint **6.56×** into a **`135.11 MB` Core ML archive** (`99.80%` Core ML vs. PyTorch token parity).

### Sealed Single-Shot `A3` Multilingual Benchmark (`google/fleurs` `test`, `8,897` Clips)

![Sealed FLEURS test core12 & all14 Diagnostic](assets/fleurs_core12_multilingual.png)

Across all `8,897` clips of the `core12` shipping languages, `Kirinki-Global` produces **`0/8,897` empty decodes** and tracks unquantized FP16 `Cohere Transcribe 2.0 Nano` within **`+0.99 pp`** (`6.12%` vs `5.12%`, 95% CI `[+0.88, +1.12]`) in `auto_lid` (`<|unklang|>`) and **`+0.97 pp`** (`6.09%` vs `5.12%`, 95% CI `[+0.89, +1.05]`) in `explicit_lang`:

| Language | `en` | `es` | `fr` | `de` | `it` | `pt` | `pl`\* | `zh` (CER) | `ja` (CER) | `ko` (CER) | `ar` | `vi` | **`core12` Macro** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 Nano (`auto_lid`)** | 3.94% | 2.94% | 4.74% | 4.08% | 1.91% | 3.77% | 5.84% | 8.85% | 4.19% | 4.70% | 10.37% | 6.14% | **5.12%** |
| **Kirinki-Global (`auto_lid`)** | **4.80%** | **3.28%** | **5.98%** | **5.00%** | **2.47%** | **4.49%** | **8.02%** | **10.40%** | **5.12%** | **5.01%** | **11.24%** | **7.60%** | **6.12%** (`+0.99 pp`) |

*\*Transparent disclosures:* Polish (`pl`, `+2.18 pp`) is the only `core12` language exceeding `+2.00 pp` due to Slavic inflectional sensitivity under 2-bit encoder FFNs. Upstream untrained languages `nl` (`6.64%`, `+1.60 pp`) and `el` (`14.35%`, `+6.60 pp`) were excluded from `core12` QAT supervision and are reported separately in [`docs/kirinki-global-architecture.md`](docs/kirinki-global-architecture.md).

### Official Open ASR v1.18.0 7-Set (`69,884` Clips) & Single-Pass Disfluency Control

![Kirinki-Global Official Open ASR v1.18.0 & Pareto Frontier](assets/open_asr_and_pareto.png)

- **Official Open ASR v1.18.0 7-Set:** **`6.27%` macro WER** (`+0.70 pp` vs. matched uniform-`<|verbatim|>` FP16 Nano `5.57%`, 95% CI `[+0.61, +0.80]`), outperforming `NVIDIA Parakeet-TDT 0.6B v3` (`6.38%` / `6.51%` live) at `< 1/3` the Core ML footprint. On 6 of 7 splits the gap vs. FP16 Nano is `+0.15` to `+0.85 pp`; the single outlier is `URGENT 2024 (Noisy)` (`11.65%` vs `9.09%`, `+2.57 pp`).
- **Supplementary Classic 7-Set / 8-Set:** **`4.96%`** Classic 7-Set (`+0.42 pp` vs. `4.54%` FP16 Nano, matching `Bark 3.0` `4.94%`) and **`4.67%`** Classic 8-Set (`LibriSpeech test-clean` `1.96%`, `test-other` `4.03%`, `TED-LIUM v3` `2.62%`).

![DisfluencySpeech Verbatim vs Clean Modes](assets/disfluency_verbatim_vs_clean.png)

- **Single-Pass `<|verbatim|>` vs. `<|clean|>` (`amaai-lab/DisfluencySpeech`, `FillerPreservingEnglishNormalizer`):**
  - `<|verbatim|>` vs. `transcript_a`: **`2.82%` WER** vs. `2.57%` FP16 Nano (`p = 0.169`, statistically indistinguishable) with **`0.945` filler F1** (vs. `0.915` Nano).
  - `<|clean|>` vs. `transcript_c`: **`9.10%` WER** (`-6.81 pp` vs. uncleaned `15.91%`), stripping **`93.3%`** of spoken fillers (`94.6%` of clips completely filler-free) and outperforming our two-model `Kirinki-110M + Edit-14M` cascade (`10.08%`) in one pass.

### Physical Apple Silicon & iOS Hardware Matrix (+ 3 Kernel Findings Built Into This SDK)

![Apple Silicon & iPhone Hardware Matrix](assets/apple_silicon_hardware_matrix.png)

| Device & OS | Execution Mode | Warm Load | Peak `phys_footprint` ↓ | `neural_nofootprint` | Total Peak RAM ↓ | Latency / End-to-End RTFx |
|---|---|---:|---:|---:|---:|---|
| **Mac M3 Pro** (`macOS 27.3`) | `.cpuAndNE` (`15 s`) | `139.4 ms` | `53.44 MiB` | `213.81 MiB` | `267.25 MiB` | `19.01 ms` enc / `1.305 ms`/tok (**`128.1×`**) |
| **iPhone 15 Pro** (`A17 Pro, iOS 27.4`) | **Main App `.cpuAndNE` (`15 s`)** | `184.2 ms` | `312.06 MiB` | `0.00 MiB` | `312.06 MiB` | `41.8 ms` (`2–5 s`, **`92.7×`**) / `96.5 ms` (`8–15 s`, **`103.9×`**) |
| **iPhone 15 Pro** (`A17 Pro, iOS 27.4`) | **Keyboard Resident `5 s` `.cpuOnly`** | **`30.7 ms`** | **`56.28 MiB`** | `0.00 MiB` | **`56.28 MiB`** | **`113.5 ms` P50 (`34.27×` RTFx, `-0.86 MiB` drift)** |
| **iPhone 15 Pro** (`A17 Pro, iOS 27.4`) | *Anti-Pattern:* Sequential reload `.cpuOnly` | `6.7 ms`/clip | `129.50 MiB` | `0.00 MiB` | `129.50 MiB` | `157.5 ms` P50 (`+44.94 MiB` `BNNSGraph` leak) |
| **iPhone 11 Pro** (`A13, 4 GB`) | **Auto-Routed `.cpuOnly` (`0%` ANE gate)** | `168.1 ms` | **`77.14 MiB`** | `0.00 MiB` | **`77.14 MiB`** | `260.9 ms` (**`14.8×`**) / `592.8 ms` (**`16.9×`**) |
| **iPhone 11 Pro** (`A13, 4 GB`) | *Trap:* `.cpuAndNE` (`0%` ANE) | — | `1,177.50 MiB` | `0.00 MiB` | `1,177.50 MiB` | `5.27–6.21×` (`15.3×` higher RAM) |

All three mitigations (iOS 27.4 XNU `IOSurface -> phys_footprint` separation, resident `5 s` `.cpuOnly` avoiding the `BNNSGraph` reload leak, and automatic A13 `MLComputePlan` routing) are built directly into `Sources/Kirinki/` and documented in [`docs/ios-keyboard-deployment.md`](docs/ios-keyboard-deployment.md) and [`docs/kirinki-global-architecture.md`](docs/kirinki-global-architecture.md).

---

## Enterprise & Custom Deployments

Both **Kirinki-Global (`Apache-2.0`)** and **Kirinki-110M + Edit-14M (`CC BY 4.0` + `Apache-2.0`)** are permissively licensed for commercial use with **zero non-commercial (`NC`) clauses** and **zero cloud dependencies**. Kirinki runs in production today inside [Auri](https://auri.ai) across iOS keyboard extensions and macOS, and Feanor Labs partners with product teams and enterprises on:

- **Privacy-first & regulated voice workflows:** 100% air-gapped on-device transcription for healthcare (HIPAA), legal, financial, defense, and enterprise mobile apps — audio never leaves the device.
- **Domain, terminology & accent adaptation:** Custom distillation, vocabulary/entity adaptation, and mixed-bit QAT for specialized domains (clinical notes, financial tickers, technical dictation, regional accents, noisy industrial environments).
- **Hardware-targeted compression & SDK integration:** Custom Core ML / ANE, Android / Qualcomm Hexagon, ONNX Runtime, and embedded edge deployments under strict RAM, thermal, and binary-size budgets.
- **Commercial support & SLAs:** Dedicated integration engineering, sealed regression certification suites, and custom model releases.

For enterprise licensing, custom models, or OEM partnerships, open a discussion on GitHub or reach out via [Feanor Labs](https://huggingface.co/FeanorLabs).

---

## Repository Layout

```text
.
├── Package.swift                             # Native SwiftPM library (`Kirinki`) for iOS 17+ / macOS 14+
├── Sources/Kirinki/                          # Swift Core ML SDK (110M + Edit-14M + Global + KEBD mmap + MLComputePlan)
├── Tests/KirinkiTests/                       # Swift unit tests (`swift test`)
├── pyproject.toml                            # Installable Python SDK & `kirinki` CLI
├── python/kirinki/                           # Zero-PyTorch Core ML runners, Transformers runner, Offline ITN v2, CLI
├── python/tests/                             # Python pytest suite (`pytest`)
├── benchmarks/                               # Standalone Swift Darwin RAM harnesses & 9 sanitized JSON receipts
├── docs/                                     # Kirinki-110M & Kirinki-Global architecture write-ups + iOS keyboard guide
├── examples/                                 # Runnable Python & Swift quickstart scripts
└── assets/                                   # All 9 benchmark & architecture charts for both Kirinki-110M and Kirinki-Global
```

---

## Licensing & Attribution

- **SDK Code (`Sources/`, `python/`, `benchmarks/`, `examples/`):** [Apache License 2.0](LICENSE).
- **`Kirinki-Global` weights:** [Apache License 2.0](https://huggingface.co/FeanorLabs/Kirinki-Global), derived from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).
- **`Kirinki-110M` ASR weights:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), derived from [`nvidia/parakeet-tdt_ctc-110m`](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m).
- **`Kirinki-Edit-14M` weights & `Offline ITN v2`:** [Apache License 2.0](LICENSE), derived from [`google/electra-small-discriminator`](https://huggingface.co/google/electra-small-discriminator).

See [`NOTICE`](NOTICE) for full third-party attributions.

---

## Citation

```bibtex
@misc{feanorlabs2026kirinki110m,
  title        = {Kirinki-110M + Kirinki-Edit-14M: A 74 MB On-Device English Dictation Stack for Apple Silicon and iOS Keyboard Extensions},
  author       = {Feanor Labs},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/FeanorLabs/Kirinki-110M}}
}

@misc{feanorlabs2026kirinkiglobal,
  title        = {Kirinki-Global: 6.56x Mixed-Precision Palettized 12-Language and Disfluency-Aware Speech Recognition for Apple Silicon and iOS Keyboard Extensions},
  author       = {Feanor Labs},
  year         = {2026},
  howpublished = {\url{https://github.com/Feanor-Labs/kirinki}},
  note         = {Apache-2.0 quantized derivative of CohereLabs/cohere-transcribe-2.0-nano}
}
```
