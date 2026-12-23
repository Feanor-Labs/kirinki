![Kirinki — On-Device Speech & Disfluency Models + SDK by Feanor Labs](assets/kirinki_banner.png)

# Kirinki

**Sub-140 MB on-device speech recognition and disfluency-cleaning models with native Apple Silicon (Core ML / SwiftPM) and cross-platform Python runtimes — built by [Feanor Labs](https://huggingface.co/FeanorLabs).**

[![Kirinki-Global HF](https://img.shields.io/badge/Hugging%20Face-Kirinki--Global%20(135.1%20MB)-0F766E?style=flat-square)](https://huggingface.co/FeanorLabs/Kirinki-Global)
[![Kirinki-110M HF](https://img.shields.io/badge/Hugging%20Face-Kirinki--110M%20(74.2%20MB)-0D9488?style=flat-square)](https://huggingface.co/FeanorLabs/Kirinki-110M)
[![Live WASM Demo](https://img.shields.io/badge/Live%20Demo-In--Browser%20WASM-4F46E5?style=flat-square)](https://huggingface.co/spaces/FeanorLabs/Kirinki-110M-Demo)
[![SwiftPM](https://img.shields.io/badge/SwiftPM-iOS%2017%2B%20%7C%20macOS%2014%2B-F05138?style=flat-square)](#swift-package-ios-keyboard-extensions--macos)
[![License](https://img.shields.io/badge/SDK%20%26%20Global-Apache--2.0-475569?style=flat-square)](#licensing--attribution)

Kirinki is a commercially permissive, 100% offline speech stack engineered for environments where cloud latency, privacy boundaries, or OS memory ceilings disqualify standard ASR models — from **iOS keyboard extensions (`~120 MiB` Jetsam limit)** and **4 GB legacy phones** to **Apple Silicon desktops**, **cross-platform ONNX/WebAssembly**, and **air-gapped enterprise deployments**.

---

## Model Family

| Model | Languages | Core ML ZIP / Disk | License (Commercial OK) | Open ASR v1.18.0 7-Set ↓ | Classic 7-Set ↓ | DisfluencySpeech Clean ↓ | Peak iPhone Keyboard RAM (`phys_footprint`) | Throughput (Mac ANE / iPhone 15 Pro) | Hugging Face |
|---|---|---:|---|---:|---:|---:|---:|---|---|
| **[Kirinki-Global](docs/kirinki-global-architecture.md)** | **12 languages (`core12`)**¹ + `auto_lid` | **135.11 MB** / 141.78 MB | **Apache-2.0** | **6.27%** *(beats Parakeet-0.6B v3)* | **4.96%** | **9.10%** *(single-pass `<\|clean\|>`, 93.3% fillers removed)* | **56.28 MiB** *(resident `5 s` `.cpuOnly`)* | **128.1×** Mac / **103.9×** iPhone ANE / **34.3×** KB CPU | [`FeanorLabs/Kirinki-Global`](https://huggingface.co/FeanorLabs/Kirinki-Global) |
| **Kirinki-110M + Edit-14M** | **English (`en`)** | **74.15 MB** / 79.87 MB | **CC BY 4.0** *(ASR)* + **Apache-2.0** *(Edit + ITN)* | 8.68% | **6.72%** | **8.93%** OASR / **10.08%** strict *(non-autoregressive tagger)* | **27.3 MB** *(Mac ANE `phys`)* / **39.3 MB** *(CPU)* | **514.2×** Mac / **506.5×** iPhone ANE / **72.0×** iPhone 11 Pro | [`FeanorLabs/Kirinki-110M`](https://huggingface.co/FeanorLabs/Kirinki-110M) |

> ¹ `core12`: `en, es, fr, de, it, pt, pl, zh, ja, ko, ar, vi` (`6.12%` macro WER/CER on sealed `FLEURS test` `auto_lid`, `6.09%` `explicit_lang`, `0/8,897` empty decodes). Full per-language breakdown, confidence intervals, and transparent disclosures (`pl`, `URGENT 2024 Noisy`, untrained `nl`/`el`) are in [`docs/kirinki-global-architecture.md`](docs/kirinki-global-architecture.md).

![Kirinki-Global Official Open ASR v1.18.0 & Pareto Frontier](assets/open_asr_and_pareto.png)

---

## Quickstart

### 1. Python CLI & Zero-PyTorch Core ML SDK (macOS Apple Silicon)

Install the Python package with Apple Core ML support (no PyTorch or NeMo required):

```bash
pip install "kirinki[coreml] @ git+https://github.com/Feanor-Labs/kirinki.git"
```

List models, download & SHA-256 verify bundles from Hugging Face, and transcribe:

```bash
# Inspect available models, sizes, and licenses
kirinki models

# Transcribe in 12 languages with automatic language detection + native <|clean|> filler removal
kirinki transcribe sample.wav --model global --language auto --mode clean

# Transcribe in resident 5s .cpuOnly keyboard-envelope mode
kirinki transcribe sample.wav --model global --keyboard-mode --mode clean

# Transcribe English with Kirinki-110M + Kirinki-Edit-14M + Offline ITN v2
kirinki transcribe sample.wav --model 110m --mode clean

# Standalone text self-correction + deterministic ITN v2
kirinki edit "Um, meet me at seven, actually eight thirty on v four point two."
```

Or use the Python API directly:

```python
from pathlib import Path
from kirinki import download_coreml_bundle
from kirinki.global_coreml import KirinkiGlobalCoreMLTranscriber

bundle_dir = download_coreml_bundle("global")
with KirinkiGlobalCoreMLTranscriber(bundle_dir) as asr:
    result = asr.transcribe_file(Path("sample.wav"), language=None, mode="clean")
    print(result.text, f"({result.rtfx:.1f}x RTFx)")
```

### 2. Cross-Platform PyTorch / `transformers` (Linux, Windows, CUDA, MPS)

`Kirinki-Global` publishes standard FP16 LUT-centroid-exact `model.safetensors` weights (`0.0` max absolute difference vs. Core ML quantized weights) compatible with `transformers >= 5.27.0`:

```bash
pip install "kirinki[transformers] @ git+https://github.com/Feanor-Labs/kirinki.git"
kirinki transcribe sample.wav --model global --backend transformers --language auto --mode clean
```

`Kirinki-110M` also ships INT8 ONNX Runtime (`onnx/`), NVIDIA NeMo (`nemo/`), and Hugging Face `Safetensors` (`pytorch_edit/`) checkpoints on [`FeanorLabs/Kirinki-110M`](https://huggingface.co/FeanorLabs/Kirinki-110M), plus an in-browser WebAssembly Space at [`FeanorLabs/Kirinki-110M-Demo`](https://huggingface.co/spaces/FeanorLabs/Kirinki-110M-Demo).

### 3. Swift Package (iOS, Keyboard Extensions & macOS)

Add `Kirinki` directly in Xcode or `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/Feanor-Labs/kirinki.git", from: "0.1.0")
]
```

Run **Kirinki-Global** in a main app (with automatic A13 `0%`-ANE `MLComputePlan` routing) or inside an iOS keyboard extension (`56.28 MiB` peak Jetsam `phys_footprint`):

```swift
import Kirinki

// Main iOS / macOS app: inspects MLComputePlan, uses ANE on A14+/M-series, .cpuOnly on A13
let mainAppASR = try await KirinkiGlobalTranscriber.load(
    bundleURL: globalBundleURL,
    profile: .mainAppAutomatic
)
let result = try mainAppASR.transcribe(wavURL: audioURL, language: nil, mode: .clean)
print(result.text)

// iOS keyboard extension: resident 5 s .cpuOnly models (~56.3 MiB peak phys_footprint, zero BNNS leak)
let keyboardASR = try KirinkiGlobalTranscriber(
    bundleURL: globalBundleURL,
    profile: .keyboardResident5s
)
let kbResult = try keyboardASR.transcribe(samples: pcm16kSamples, language: nil, mode: .clean)
```

Or run **Kirinki-110M + Kirinki-Edit-14M** for ultra-fast English dictation (`507×` RTFx on iPhone 15 Pro):

```swift
let enASR = try Kirinki110MTranscriber(bundleURL: en110MBundleURL)
let enResult = try enASR.transcribe(wavURL: audioURL, mode: .clean)
```

See [`examples/swift_quickstart.swift`](examples/swift_quickstart.swift) and [`examples/python_quickstart.py`](examples/python_quickstart.py) for complete runnable examples.

---

## Core Engineering Highlights

### 1. Sub-140 MB Mixed-Precision Palettization + `KEBD v1` Zero-Footprint `mmap` Embeddings
- **Kirinki-Global** compresses `Cohere Transcribe 2.0 Nano` (`886.56 MB` FP16) **6.56×** into a `135.11 MB` Core ML archive via sensitivity-guided `lut2` / `lut3` / `lut4` (`pgc16`) quantization-aware training across `3,800.82` audio-hours (`906/906` speaker-diversified shards) and unused `TimingHeads` removal.
- Because the decoder's input token embedding and output LM head are tied, **KEBD v1** (`Sources/Kirinki/KEBDEmbedding.swift`) omits the duplicate `6.31 MB` embedding table from the download archive, reconstructs `embed_lut3.bin` directly from `CohereDecoderStep.mlmodelc/weights/weight.bin` in **27.8 ms** on first install with SHA-256 verification, and maps it read-only (`MAP_SHARED`) so it contributes **0 dirty bytes** to Darwin's Jetsam `phys_footprint`.

### 2. Three Production Apple Silicon & iOS Kernel Findings (Built Into This SDK)
Profiling on physical **Mac M3 Pro**, **iPhone 15 Pro (A17 Pro)**, and **iPhone 11 Pro (A13, 4 GB)** uncovered three Core ML / XNU behaviors that `Kirinki` handles out of the box (full technical guide in [`docs/ios-keyboard-deployment.md`](docs/ios-keyboard-deployment.md)):
1. **iOS 27.4 XNU charges ANE `IOSurface` buffers to `phys_footprint`** (`312.06 MiB` warm on iPhone 15 Pro, `0 MiB` `neural_nofootprint`) — great for main apps (`103.85×` RTFx), fatal inside `~120 MiB` keyboard extensions.
2. **iOS 27.4 `BNNSGraph` leaks `+2–3 MiB` per `.cpuOnly` reload** (`+44.94 MiB` drift across 24 clips, peaking at `129.50 MiB`). Keeping all three `5 s`-specialized `.cpuOnly` subgraphs **permanently resident** eliminates the leak (`-0.86 MiB` drift), cuts peak `phys_footprint` to **`56.28 MiB`**, and speeds up P50 latency to **`113.46 ms` (`34.27×` RTFx)**.
3. **A13 Bionic `0%`-ANE memory trap:** Blindly requesting `.cpuAndNeuralEngine` on A13 balloons `phys_footprint` to **`1,177.50 MiB`** at `5.27–6.21×` RTFx. Querying `MLComputePlan` (`ComputePlanRouter`) and auto-routing `0%`-ANE devices to `.cpuOnly` cuts RAM **15.3×** to **`77.14 MiB`** and accelerates throughput **2.7×** (`14.82–16.90×` RTFx).

### 3. Verified Physical Hardware Matrix

![Apple Silicon & iPhone Hardware Matrix](assets/apple_silicon_hardware_matrix.png)

| Device & OS | Model & Mode | Warm Load | Peak `phys_footprint` ↓ | `neural_nofootprint` | Total Peak RAM ↓ | Median Latency / RTFx |
|---|---|---:|---:|---:|---:|---|
| **Mac M3 Pro** (`macOS 27.3`) | `Kirinki-Global` `.cpuAndNE` (`15 s`) | `139.4 ms` | `53.44 MiB` | `213.81 MiB` | `267.25 MiB` | `19.01 ms` enc / `1.305 ms`/tok (**`128.1×`**) |
| **iPhone 15 Pro** (`A17 Pro`) | `Kirinki-Global` Main App `.cpuAndNE` | `184.2 ms` | `312.06 MiB` | `0.00 MiB` | `312.06 MiB` | `41.8 ms` (`2–5 s`, **`92.7×`**) / `96.5 ms` (`8–15 s`, **`103.9×`**) |
| **iPhone 15 Pro** (`A17 Pro`) | `Kirinki-Global` **Keyboard Resident `5 s` `.cpuOnly`** | **`30.7 ms`** | **`56.28 MiB`** | `0.00 MiB` | **`56.28 MiB`** | **`113.5 ms` P50 (`34.27×` RTFx, `-0.86 MiB` drift)** |
| **iPhone 11 Pro** (`A13, 4 GB`) | `Kirinki-Global` Auto-Routed `.cpuOnly` | `168.1 ms` | **`77.14 MiB`** | `0.00 MiB` | **`77.14 MiB`** | `260.9 ms` (**`14.8×`**) / `592.8 ms` (**`16.9×`**) |
| **Mac / iPhone 15 Pro** | `Kirinki-110M + Edit-14M` `.cpuAndNE` | `96.0 ms` | **`27.30 MB`** *(Mac)* | `94.06 MB` | **`121.36 MB`** | `35–45 ms` ASR + `1.1–1.3 ms` Edit (**`507–514×`**) |
| **iPhone 11 Pro** (`A13, 4 GB`) | `Kirinki-110M + Edit-14M` `.cpuOnly` | `10.1 ms` *(warm)* | — | `0.00 MB` | — | `288.5 ms` ASR + `8.1 ms` Edit (**`72.0×`**) |

All raw Darwin `TASK_VM_INFO` harnesses and sanitized JSON receipts are included in [`benchmarks/`](benchmarks/README.md).

---

## Enterprise & Custom Deployments

Both **Kirinki-Global (`Apache-2.0`)** and **Kirinki-110M + Edit-14M (`CC BY 4.0` + `Apache-2.0`)** are permissively licensed for commercial use with **zero non-commercial (`NC`) clauses** and **zero cloud dependencies**. Kirinki runs in production today inside [Auri](https://auri.ai) across iOS keyboard extensions and macOS, and Feanor Labs works with product teams and enterprises on:

- **Privacy-first & regulated voice workflows:** 100% air-gapped on-device transcription for healthcare (HIPAA), legal, financial, defense, and enterprise mobile apps — audio never leaves the device.
- **Domain, terminology & accent adaptation:** Custom distillation, vocabulary/entity adaptation, and mixed-bit QAT for specialized domains (clinical notes, financial tickers, technical dictation, regional accents, noisy industrial environments).
- **Hardware-targeted compression & SDK integration:** Custom Core ML / ANE, Android / Qualcomm Hexagon, ONNX Runtime, and embedded edge deployments with strict RAM, thermal, and binary-size budgets.
- **Commercial support & SLAs:** Dedicated integration engineering, regression certification suites, and custom model releases.

For enterprise licensing, custom models, or OEM partnerships, open a discussion on GitHub or reach out via [Feanor Labs](https://huggingface.co/FeanorLabs).

---

## Repository Layout

```text
.
├── Package.swift                             # Native SwiftPM library (`Kirinki`) for iOS 17+ / macOS 14+
├── Sources/Kirinki/                          # Swift Core ML SDK (Global + 110M + Edit-14M + KEBD mmap + MLComputePlan)
├── Tests/KirinkiTests/                       # Swift unit tests (`swift test`)
├── pyproject.toml                            # Installable Python SDK & `kirinki` CLI
├── python/kirinki/                           # Zero-PyTorch Core ML runners, Transformers runner, Offline ITN v2, CLI
├── python/tests/                             # Python pytest suite (`pytest`)
├── benchmarks/                               # Standalone Swift Darwin RAM harnesses & verified JSON receipts
├── docs/                                     # Kirinki-Global architecture write-up & iOS keyboard deployment guide
├── examples/                                 # Runnable Python & Swift quickstart scripts
└── assets/                                   # Architecture diagrams, Pareto & multilingual benchmark charts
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
@misc{feanorlabs2026kirinkiglobal,
  title        = {Kirinki-Global: 6.56x Mixed-Precision Palettized 12-Language and Disfluency-Aware Speech Recognition for Apple Silicon and iOS Keyboard Extensions},
  author       = {Feanor Labs},
  year         = {2026},
  howpublished = {\url{https://github.com/Feanor-Labs/kirinki}},
  note         = {Apache-2.0 quantized derivative of CohereLabs/cohere-transcribe-2.0-nano}
}

@misc{feanorlabs2026kirinki110m,
  title        = {Kirinki-110M + Kirinki-Edit-14M: A 74 MB On-Device English Dictation Stack for Apple Silicon and iOS Keyboard Extensions},
  author       = {Feanor Labs},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/FeanorLabs/Kirinki-110M}}
}
```
