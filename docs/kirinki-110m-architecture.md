# Kirinki-110M + Kirinki-Edit-14M: A 74.2 MB On-Device English Dictation Stack for Apple Silicon & Cross-Platform ONNX

**Kirinki-110M** ([`FeanorLabs/Kirinki-110M`](https://huggingface.co/FeanorLabs/Kirinki-110M)) is a complete offline English dictation stack built by **Feanor Labs** combining three specialized components into a single **`74.15 MB`** compressed Core ML archive (**`79.87 MB`** unpacked on disk):

1. **`Kirinki-110M`** (`72.82 MB` Core ML): Mixed 4-bit/6-bit per-grouped-channel (`lut4-pgc16` / `lut6-pgc16`) FastConformer-TDT-CTC English ASR derived from `nvidia/parakeet-tdt_ctc-110m`, adapted via 1,024-token knowledge distillation from `nvidia/parakeet-tdt-0.6b-v2` and 40% WiSE-FT weight interpolation.
2. **`Kirinki-Edit-14M`** (`6.84 MB` Core ML + `0.22 MB` vocab): 4-bit STE-QAT non-autoregressive 16-class word-edit tagger derived from `google/electra-small-discriminator` that removes fillers (`um`, `uh`, `you know`), stutters, and mid-sentence self-corrections (`"build four point two, wait no, four point three"` -> `"build 4.3"`) in **`1.13 ms`** on Apple Neural Engine. Because it only predicts word-level `DELETE` / `KEEP` / casing / punctuation labels, **it cannot invent words outside stage-1 ASR**.
3. **`OfflineITNFormatter`** (`0 MB`, `< 0.2 ms`): Deterministic English Inverse Text Normalization (`python/kirinki/itn.py`) covering numbers, currencies, percentages, times, dates, versions, phone numbers, invoice IDs, and domains.

![Kirinki Three-Stage Core ML Pipeline](../assets/kirinki_pipeline_architecture.png)

---

## 1. Bundle Inventory & Distribution Formats

### Core ML Bundle (`74.15 MB` ZIP / `79.87 MB` Unpacked)

| Component | Unpacked Size | Precision / Quantization | Role |
|---|---:|---|---|
| `coreml/Preprocessor.mlmodelc` | `67.67 MB` | Mixed `lut4-pgc16` (60.9% params) + `lut6-pgc16` (39.1% params) | Mel spectrogram + fused FastConformer-110M encoder (15 s windows) |
| `coreml/Decoder.mlmodelc` | `3.78 MB` | `lut6-pgc16` | 1-layer 640-hidden TDT prediction network |
| `coreml/JointDecision.mlmodelc` | `1.35 MB` | `lut6-pgc16` | Lean TDT joint network (1,024 tokens + blank + 5 duration outputs) |
| `coreml/parakeet_vocab.json` | `0.01 MB` | JSON | 1,024-token SentencePiece vocabulary |
| `coreml/KirinkiEdit.mlmodelc` | `6.84 MB` | `lut4-pgc16` (vectorized STE 4-bit QAT) | 16-class word-edit tagger (`seq_len = 192`, `96.37%` val deletion F1, `0.047%` clean false-delete rate) |
| `coreml/kirinki_edit_vocab.txt` | `0.22 MB` | Text | Uncased BERT/ELECTRA WordPiece vocabulary (30,522 entries) |
| `coreml/kirinki_edit_config.json` | `<0.01 MB` | JSON | `seq_len = 192`, `default_delete_threshold = 0.65`, retention guard metadata |

- **Core ML Archive SHA-256 (`kirinki-110m-coreml.zip`):** `4e2fbc0dd3acbc2b71c68f467099b5b3ab5d5f74ab2acbb04663eacf9e818ea1`

### All Published Formats on [`FeanorLabs/Kirinki-110M`](https://huggingface.co/FeanorLabs/Kirinki-110M)

| Path | Format & Size | Target Platforms |
|---|---|---|
| `coreml/` & `kirinki-110m-coreml.zip` | Mixed `lut4-pgc16`/`lut6-pgc16` Core ML (`74.15 MB` ZIP / `79.87 MB` disk) | iOS 17+, iOS Keyboard Extensions, macOS 14+ (Apple Silicon ANE & CPU) |
| `onnx/` | INT8 ONNX Runtime (`encoder.int8.onnx`, `decoder.onnx`, `joint_decision.onnx`, `kirinki_edit.int8.onnx`, `mel_frontend.npz`) | Linux, Windows, Android, and WebAssembly (`onnxruntime-web`) |
| `nemo/kirinki-110m.nemo` | Full-precision NVIDIA NeMo checkpoint (`438 MB`) | PyTorch / CUDA training, fine-tuning, and Open ASR evaluation |
| `pytorch_edit/` | Hugging Face `Safetensors` (`ElectraForTokenClassification`, `51.5 MB`) + tokenizer | Standard `transformers` inference & fine-tuning |

---

## 2. Open ASR Leaderboard Benchmarks (11 Public Splits, 169.89 Hours)

All Kirinki-110M numbers were run on Apple Silicon macOS (`MLComputeUnits.cpuAndNeuralEngine`) across the full public test splits with zero subsampling, scored using the official `huggingface/open_asr_leaderboard` `EnglishTextNormalizer` (full JSON in [`../benchmarks/results/public_benchmarks_results.json`](../benchmarks/results/public_benchmarks_results.json); official Open ASR Leaderboard submission in [PR #357](https://github.com/huggingface/open_asr_leaderboard/pull/357)).

![Kirinki Size vs Accuracy Pareto Frontier](../assets/pareto_size_vs_accuracy.png)

### 2.1 Same-Suite Comparison: Open ASR Cleaned 7-Set (`v1.13.2`)

| Model | Download Size | License | Runtime | 7-Set Avg ↓ | LS Clean | LS Other | AMI-C | E22-AA | Giga-C | SPGI | VoxPop-AA |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kirinki-110M + Edit-14M** | **74.2 MB** | **CC BY 4.0 / Apache-2.0** | **Core ML (ANE)** | **6.72%** | **2.54%** | **5.41%** | **12.97%** | **10.13%** | **9.49%** | **2.61%** | **3.89%** |
| Whisper large-v3-turbo (`v1.13.2`) | 1.62 GB | MIT | GPU BF16 | 6.58% | 2.13% | 3.71% | 13.88% | 8.09% | 8.47% | 2.79% | 7.02% |
| Whisper large-v3 (`v1.13.2`) | 3.09 GB | MIT | GPU BF16 | 6.04% | 1.56% | 3.52% | 13.63% | 7.99% | 8.35% | 2.71% | 4.53% |
| Parakeet TDT 0.6B v3 (`v1.13.2`) | 2.51 GB | CC BY 4.0 | NeMo | 4.94% | 1.52% | 3.13% | 9.42% | 5.85% | 7.99% | 3.63% | 3.05% |
| Bark 3.0 *(no commercial use)* | 163 MB | CC-BY-NC-4.0 | MLX | 4.94% | 1.89% | 4.08% | 7.82% | 7.05% | 7.95% | 3.72% | 2.05% |
| Fluid Speech Mini *(no edit)* | 253 MB | Apache-2.0 | Core ML | 4.62% | 1.45% | 3.25% | 8.34% | 6.29% | 7.67% | 3.56% | 1.76% |
| Bark 3.0 Pro *(no commercial use)* | 1.25 GB | CC-BY-NC-4.0 | Core ML / MLX | 4.29% | 1.38% | 3.11% | 7.16% | 5.65% | 7.46% | 3.54% | 1.70% |

### 2.2 Compact & Edge English ASR Comparison

| Model | Params | Size on Disk / Download | Suite | 7-Set Avg ↓ | 8-Set (+TED) ↓ | LS Clean | LS Other | AMI | E22 | Giga | SPGI | VoxPop | TED-3 | Self-Correction + ITN | Commercial Open License |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **Kirinki-110M + Edit-14M** | **114M + 14M** | **74.2 MB ZIP** (`72.8 MB` ASR) | **`v1.5.0`** | **7.13%** | **6.73%** | **2.54%** | **5.41%** | **12.97%** | **12.99%** | **9.49%** | **2.61%** | **3.89%** | **3.97%** | **Yes** | **Yes (`CC BY 4.0 / Apache-2.0`)** |
| `nvidia/parakeet-tdt_ctc-110m` *(stock)* | 114M | 435 MB FP32 / 217 MB Core ML | `v1.5.0` | 6.61% | — | 2.01% | 4.71% | 12.69% | 12.02% | 8.84% | 2.26% | 3.72% | — | No | Yes (`CC BY 4.0`) |
| `usefulsensors/moonshine-base` *(v1)* | 61.5M | ~120 MB ONNX / 237 MB PT | `v1.5.0` | 8.60% | — | 2.90% | 7.62% | 13.68% | 16.08% | 10.58% | 4.96% | 4.41% | — | No | Yes (`MIT`) |
| `moonshine-ai/moonshine-streaming-medium` *(v2)* | 245M | ~360 MB INT8 ONNX | Legacy | 7.18% | 6.65% | 2.08% | 5.00% | 10.68% | 11.90% | 9.46% | 2.58% | 8.54% | 2.99% | No | Yes (`MIT`) |
| `abr-ai/niagara-84m-batch.en` | 84M | 832 MB `.pt2` | Legacy | 8.24% | — | 3.05% | 7.62% | 13.87% | 11.15% | 11.57% | 2.62% | 7.78% | — | No | No *(ABR custom)* |
| `moonshine-ai/moonshine-streaming-small` *(v2)* | 123M | ~123 MB INT8 ONNX | Legacy | 8.42% | 7.84% | 2.49% | 6.78% | 12.54% | 13.53% | 10.41% | 3.19% | 9.98% | 3.77% | No | Yes (`MIT`) |
| `openai/whisper-small.en` | 244M | 466 MB | `v1.1.0` | 9.24% | — | 3.05% | 7.25% | 17.93% | 12.97% | 11.35% | 3.60% | 8.50% | — | No | Yes (`MIT`) |
| `openai/whisper-base.en` | 74M | 142 MB | `v1.1.0` | 11.10% | — | 4.25% | 10.35% | 21.13% | 15.09% | 12.83% | 4.26% | 9.76% | — | No | Yes (`MIT`) |
| `moonshine-ai/moonshine-streaming-tiny` *(v2)* | 34M | ~64 MB INT8 ONNX | Legacy | 12.85% | 12.01% | 4.49% | 12.09% | 19.03% | 20.27% | 13.90% | 6.16% | 14.02% | 6.12% | No | Yes (`MIT`) |
| `openai/whisper-tiny.en` | 39M | 75 MB | `v1.1.0` | 13.78% | — | 5.66% | 15.45% | 24.24% | 19.12% | 14.08% | 5.93% | 12.00% | — | No | Yes (`MIT`) |

### 2.3 Full 11-Split Per-Dataset Breakdown (Mac Apple Silicon ANE)

![Open ASR Leaderboard v1.18 Comparison](../assets/english_open_asr.png)

| Benchmark Split | Suite | Scored Clips | Audio Hours | Kirinki-110M WER ↓ | Throughput (RTFx) ↑ | ms / min Audio ↓ | Median Clip Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| LibriSpeech `test-clean` | `v1.13.2` | 2,620 | 5.40 h | **2.54%** | 377.6× | 158.9 ms | 16 ms |
| LibriSpeech `test-other` | `v1.13.2` | 2,939 | 5.34 h | **5.41%** | 356.7× | 168.2 ms | 16 ms |
| SPGISpeech `test` | `v1.19.1` + `v1.13.2` | 39,341 | 100.00 h | **2.61%** | 428.3× | 140.1 ms | 19 ms |
| VoxPopuli (`AA-Cleaned`) | `v1.19.1` + `v1.13.2` | 628 | 1.98 h | **3.89%** | 456.7× | 131.4 ms | 20 ms |
| TED-LIUM v3 `test` | Classic-8 | 1,155 | 2.62 h | **3.97%** | 377.6× | 158.9 ms | 19 ms |
| Voice Arena Monsoon (`en-IN`) | `v1.19.1` | 2,102 | 5.62 h | **5.97%** | 480.6× | 124.9 ms | 20 ms |
| URGENT 2024 (`Clean`) | Optional | 1,000 | 1.93 h | **7.07%** | 334.7× | 179.3 ms | 19 ms |
| GigaSpeech (`Cleaned`) | `v1.19.1` + `v1.13.2` | 18,757 | 35.15 h | **9.49%** | 311.5× | 192.6 ms | 18 ms |
| Earnings22 (`Cleaned-AA-chunked`) | `v1.19.1` + `v1.13.2` | 341 chunks (6 calls) | 1.92 h | **10.13%** | 398.9× | 150.4 ms | 53 ms |
| AMI Meeting Corpus (`Cleaned`) | `v1.19.1` + `v1.13.2` | 7,715 | 8.02 h | **12.97%** | 228.6× | 262.4 ms | 15 ms |
| URGENT 2024 (`Noisy`) | `v1.19.1` | 1,000 | 1.93 h | **15.70%** | 337.3× | 177.9 ms | 19 ms |
| **Open ASR `v1.19.1` 7-Set Macro Avg** | **7 sets** | **69,884** | **154.61 h** | **8.68%** | **377.4×** | **168.5 ms** | — |
| **Open ASR Cleaned 7-Set Macro Avg (`v1.13.2`)** | **7 sets** | **72,341** | **157.81 h** | **6.72%** | **365.5×** | **172.0 ms** | — |
| **Open ASR Cleaned 8-Set Macro Avg (+TED-3)** | **8 sets** | **73,496** | **160.42 h** | **6.38%** | **367.0×** | **170.4 ms** | — |

---

## 3. Disfluencies, Self-Corrections & Accented Entities

![Removing Fillers on DisfluencySpeech](../assets/clean_mode_disfluencyspeech.png)

### 3.1 `amaai-lab/DisfluencySpeech` (250 Clips, 27.22 Min)

| Pipeline | Bundle Size | Hardware | Cleaned `transcript_c` WER (Open-ASR norm) ↓ | Cleaned `transcript_c` WER (Strict Fillers) ↓ | Verbatim `transcript_a` WER (Strict) ↓ | Speed (ms / min) ↓ |
|---|---:|---|---:|---:|---:|---:|
| **Kirinki-110M + Kirinki-Edit-14M** (`tau = 0.65`) | **74.2 MB** | **Mac ANE** | **8.93%** | **10.08%** | **7.27%** *(raw)* | **173 ms/min** (`347×`) |
| Kirinki-110M (raw ASR only) | 72.8 MB | Mac ANE | 11.35% | 12.86% | 7.27% | 163 ms/min (`368×`) |
| Whisper large-v3 | 3.09 GB | H200 BF16 | — | 10.02% | — | 3,573 ms/min |
| Whisper large-v3-turbo | 1.62 GB | H200 BF16 | — | 10.21% | — | 1,339 ms/min |
| Distil-Whisper large-v3.5 | 1.51 GB | H200 BF16 | — | 11.29% | — | 813 ms/min |
| Parakeet TDT 0.6B v3 | 2.51 GB | H200 FP32 | — | 16.57% | — | 443 ms/min |

### 3.2 `VoiceArena/Dictation_Dataset` (151 Clips)

| Pipeline Mode | Unpacked Disk | Median Latency (Mac ANE) | Throughput | Spoken ITN WER ↓ | Intended ITN WER ↓ | Intended Basic WER ↓ | Intended Open-ASR WER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior `int8` 110M (raw) | 114.52 MB | 48.0 ms | 370.6× | 5.24% | 11.71% | 15.25% | 9.51% |
| Kirinki-110M (raw ASR only) | 72.82 MB | 35.0 ms | 514.2× | 4.94% | 11.58% | 15.24% | — |
| Kirinki-110M + ITN v2 | 72.82 MB | 35.0 ms | 514.2× | 4.94% | 9.95% | 10.25% | 9.12% |
| **Kirinki Full Stack (110M + Edit-14M + ITN v2)** | **79.87 MB** | **36.1 ms** | **514.2×** | **4.94%** | **8.69%** | **8.91%** | **7.88%** |

### 3.3 `VoiceArena/Entity_ASR_Dataset` (931 Clips, 7 English Accents, 5.92 Hours)

Evaluated on Apple Silicon ANE (`496.1×` RTFx, `120.9 ms/min`, `0` errors). `OfflineITNFormatter` cuts Basic Entity WER by **`-13.04 pp`** (`35.44%` -> `22.40%`):

| Accent Subset | Clips | Kirinki + ITN v2 (Basic WER) ↓ | Kirinki + ITN v2 (Open-ASR WER) ↓ |
|---|---:|---:|---:|
| US English | 133 | 19.61% | 16.41% |
| Filipino English | 133 | 20.90% | 18.69% |
| Portuguese-Accented English | 133 | 21.63% | 18.90% |
| Indian English | 133 | 22.63% | 19.70% |
| East African English | 133 | 23.57% | 20.21% |
| Mexican-Accented English | 133 | 23.34% | 20.66% |
| Nigerian English | 133 | 25.10% | 22.73% |
| **Overall (All 7 Accents)** | **931** | **22.40%** *(raw: 35.44%)* | **19.62%** |

---

## 4. Apple Silicon Hardware Telemetry & Runtime RAM

![Apple Silicon Speed and Core ML Memory](../assets/apple_silicon_speed_and_ram.png)

| Device | Compute Units | ASR Throughput (RTFx) | ASR p50 | Edit-14M p50 | ITN v2 p50 | Memory / Install Notes |
|---|---|---:|---:|---:|---:|---|
| **Apple Silicon Mac** (macOS) | `cpuAndNeuralEngine` | **514.2×** (dictation) / **377.6×** (LibriSpeech) | 35.0 ms | 1.13 ms | 0.15 ms | **27.3 MB** peak `phys_footprint` (`94.1 MB` ANE offload, `121.4 MB` total, `96 ms` warm load) |
| **iPhone 15 Pro** (A17 Pro, 8 GB) | `cpuAndNeuralEngine` | **506.5× median** (`386.5×`–`541.5×`) | 45.0 ms | 1.29 ms | 0.74 ms | **1.93 s** download + SHA-256 + unzip (`74.2 MB` ZIP) |
| **iPhone 15 Pro** (A17 Pro, background) | `cpuOnly` | **232.8× median** (`205.1×`–`243.7×`) | 89.3 ms | 2.93 ms | 0.44 ms | Zero Neural Engine contention in background |
| **iPhone 11 Pro** (2019, A13, 4 GB) | `cpuOnly` | **72.0× median** (`66.5×`–`79.4×`) | 288.5 ms | 8.14 ms | 0.65 ms | **3.98 s** install; warm ASR reload `10.1 ms` |

---

## 5. Limitations

- **English only:** For 12-language multilingual ASR, use [`Kirinki-Global`](kirinki-global-architecture.md).
- **No generative word correction:** By design, `Kirinki-Edit-14M` only deletes, keeps, recapitalizes, or re-punctuates words emitted by `Kirinki-110M`; it cannot rewrite an upstream ASR proper-noun or homophone substitution into a new word.
- **Heavy background noise:** Under severe synthetic acoustic degradation (`URGENT 2024 Noisy`: `15.70%` WER), larger encoders such as `Kirinki-Global` (`11.65%`) maintain a clear advantage.
- **15-second Core ML windowing:** `Preprocessor.mlmodelc` uses a fixed 15-second (`240,000`-sample) window for ANE compilation speed; longer audio is automatically segmented with 2-second overlap stitching by `Kirinki110MTranscriber`.
