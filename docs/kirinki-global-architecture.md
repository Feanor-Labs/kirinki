# Kirinki-Global: Fitting a 442M 12-Language Speech-to-Text & Disfluency Model into 135.1 MB and a 56.3 MiB iOS Keyboard Footprint

Shipping a high-accuracy multilingual speech-to-text and disfluency-cleaning model inside an iOS third-party keyboard extension hits an immediate operating-system wall: Darwin's Jetsam killer terminates keyboard extensions whose dirty `phys_footprint` exceeds roughly `~120 MiB`. Standard multilingual encoder-decoder models—capable of handling European languages alongside CJK (`zh`, `ja`, `ko`), Arabic (`ar`), and Vietnamese (`vi`)—routinely require `450–900 MB` on disk and `300–1,200 MiB` of runtime memory. Worse, pairing a standalone ASR model with a second text-editing model for filler removal (`um`, `uh`, `er`, `ah`, `hmm`, `mm`, `uh-huh`) compounds both memory pressure and latency.

Today we are releasing **Kirinki-Global** ([`FeanorLabs/Kirinki-Global`](https://huggingface.co/FeanorLabs/Kirinki-Global)) under the **Apache-2.0** license. Built by compressing and distilling `CohereLabs/cohere-transcribe-2.0-nano` (`0.44B` untied parameters: `442,536,984` safetensors parameters / `442,536,960` non-buffer untied parameters in `fast_gpu_asr`, or `459,314,200` with the tied LM head), Kirinki-Global unifies 12-language transcription (`core12`: `en, es, fr, de, it, pt, pl, zh, ja, ko, ar, vi`) and single-pass prompt-steered disfluency removal (`<|verbatim|>` vs. `<|clean|>`, with automatic `<|unklang|>` or explicit language tags) into a **`135.11 MB` (`128.85 MiB`) Core ML distribution archive**—a **`6.56x` reduction** against the `886.56 MB` (`845.49 MiB`) FP16 `model.safetensors` checkpoint.

On an iPhone 15 Pro (`A17 Pro`, 8 GB RAM, iOS 27.4), Kirinki-Global runs all three `5 s`-specialized `.cpuOnly` Core ML subgraphs **permanently resident in memory** at a **`56.28 MiB` peak Jetsam `phys_footprint`** (`53.71 MiB` on a fresh launch, `-0.86 MiB` memory drift across 24 consecutive clips) and **`113.46 ms` P50 end-to-end latency (`34.27x` P50 RTFx)**. In main-app contexts where the Apple Neural Engine (ANE) can be used freely, it reaches **`128.1x` median E2E RTFx** on Mac M3 Pro (`53.44 MiB` `phys_footprint` + `213.81 MiB` `neural_nofootprint`) and **`92.66–103.85x` E2E RTFx** on iPhone 15 Pro (`312.06 MiB` `phys_footprint`).

---

## 1. Release Artifacts & Exact Checksums

Kirinki-Global consists of a 24-layer FastConformer encoder (`768d`, `8x` convolutional subsampling) and a 4-layer Transformer cross-attention decoder (`1024d`, GQA `8Q/4KV`, `16,384` SentencePiece vocabulary, tied token embedding and LM head). During export, unused `TimingHeads` parameters are dropped cleanly (`904` tensors in `model.safetensors`), and every quantized weight is stored at its exact FP16 palettized lookup-table centroid (`0.0` max absolute difference between the Hugging Face `model.safetensors` weights and the Core ML palettized tensors across all `337/337` quantized weight matrices).

| Artifact | Format / Precision | Exact Size (Decimal / Binary / Bytes) | SHA-256 Checksum |
| :--- | :--- | :--- | :--- |
| `model.safetensors` | FP16 LUT-centroid-exact (`904` tensors) | `886.563 MB` / `845.493 MiB` (`886,563,280` B) | `860991cce152a07c9b6b925957a45f31b2e6bc3740d09160217818a7850fce7c` |
| Core ML Bundle (Uncompressed) | `.mlmodelc` (`lut2`/`lut3`/`lut4` + FP16) | `141.778 MB` / `135.210 MiB` (`141,777,785` B) | — |
| `kirinki-global-v1-badcb260076e723a.zip` | Core ML Release ZIP (DEFLATE-1) | `135.108 MB` / `128.849 MiB` (`135,108,008` B) | `badcb260076e723a58c4e72f22c154459ff66406c8f55ce33a70bf4373e16b75` |
| Core ML Archive (DEFLATE-6) | Core ML Compact ZIP (DEFLATE-6) | `134.758 MB` / `128.515 MiB` (`134,757,592` B) | `0c25d1232605ceb9ebda2ea1576f1dc4ed46cf91de7e609f4c041f0c92690ea1` |
| `embed_lut3.bin` (Reconstructed) | KEBD v1 3-bit `pgc16` `mmap` table | `6.308 MB` / `6.016 MiB` (`6,307,872` B) | `a55245808bbc1026bc9dd0c78bc776e072a82a412c5d3320b9067c746a3634cc` |

Across a 28-clip multilingual verification suite, the compiled Core ML bundle matches PyTorch eager execution at **`99.80%` token agreement (`26/28` exact clip matches)** in `auto_lid` mode and **`99.45%` token agreement (`25/28` exact clip matches)** in `explicit_lang` mode.

---

## 2. Mixed-Precision `lut2/lut3/lut4` QAT & KEBD v1 Tied-Embedding Deduplication

Uniform 2-bit palettization collapses multilingual recognition on tonal and morphologically dense languages, whereas uniform 4-bit palettization blows past a `~135 MB` download budget. Our production recipe, **`Ch2` (`A-R2-embed3 + ffn_only_2.65MB`)**, partitions the `337` palettized weight tensors using per-grouped-channel (`pgc16`, group size 16) Lloyd-Max lookup tables:

* **`lut2` (`pgc16`, `133` tensors, `235,339,776` params):** Assigned to `133` of the `144` encoder Macaron SwiGLU FFN linear projections (`53.18%` of untied parameters).
* **`lut3` (`pgc16`, `201` tensors, `203,227,136` params):** Assigned to the **`11` highest-sensitivity encoder FFN projections (`+2.65 MB` slice)**, all encoder self-attention and convolution pointwise projections, the cross-attention bridge, all 4 decoder layers (self-attention, cross-attention, and MLPs), and the tied `16,384 x 1,024` token embedding / LM head.
* **`lut4` (`pgc16`, `3` tensors, `3,276,800` params):** Preserves the front-end `8x` subsampler pointwise convolutions (`pw1`, `pw2`) and linear projection.
* **Unquantized FP16:** Retains the `24` encoder depthwise convolutions (`kernel=9`), `3` subsampler convolutions (`c0`, `dw1`, `dw2`), RMSNorms, Frozen BatchNorms (`0.0` BatchNorm drift), and 1D biases.

### QAT Curriculum & Speaker-Diversified Stage-B Ablation

We trained `Ch2` with quantization-aware training (QAT) over **`3,800.82` audio hours (`10,608` steps)** across **`906/906` shards (`100.0%` shard coverage, `644.47` unique hours across `47,026` speaker/recording groups, `0` train-dev group overlap, `0.12 pp` max language-share drift)**, freezing cluster assignments at **`3,680.54` audio hours** so fine-grained centroid and FP16 scale updates could settle without index oscillation. Training combined ground-truth cross-entropy with online temperature-scaled KL distillation from the unquantized `Cohere Transcribe 2.0 Nano` teacher across `core12` permissive speech corpora, dynamic noise/room simulation, and dual `<|verbatim|>` / `<|clean|>` conditioning.

A critical finding during Stage-B QAT was that 2-bit encoder FFNs overfit rapidly to dominant speakers in public multilingual corpora. In a matched `+400` audio-hour controlled ablation (`benchmarks/kirinki_global_stageb_matched_data_exp.json`), expanding from `527` shards to a speaker-diversified `906`-shard manifest (`6.82x` effective speaker groups, diluting the top Polish MLS speaker `pl:spk:6892` from **`46.79%` to `17.10%`**) reduced `FLEURS val` `core12` `auto_lid` macro error by **`-0.16 pp`** (**`5.91%` vs. `6.08%`**, 95% bootstrap CI **`[-0.27, -0.06] pp`**).

### KEBD v1 Tied-Embedding Deduplication

In the decoder, the input token embedding (`embed_tokens`) and output LM projection (`proj_out`) are tied and share identical 3-bit `pgc16` centroids and indices (`6,307,872` bytes). Shipping both inside the Core ML bundle wastes `6.17 MB` of compressed archive size and duplicates pages in RAM. Instead, Kirinki-Global ships only `CohereDecoderStep.mlmodelc` alongside a `503`-byte `embed_lut3_recipe.json`. On first install, the client extracts the 3-bit LUT and index planes directly from `CohereDecoderStep.mlmodelc` in **`27.81 ms` on iPhone 15 Pro (`86 ms` on iPhone 11 Pro)**, verifies the SHA-256 digest (`a55245808bbc1026bc9dd0c78bc776e072a82a412c5d3320b9067c746a3634cc`), writes `embed_lut3.bin`, and maps it read-only via `mmap(..., MAP_SHARED)`. Because clean read-only file-backed pages are evictable, `embed_lut3.bin` contributes **`0` dirty bytes** to Darwin's Jetsam `phys_footprint`.

---

## 3. Three iOS Kernel & Core ML Hardware Findings

Profiling across macOS 27.3 (`Mac M3 Pro`), iOS 27.4 (`iPhone 15 Pro`, `A17 Pro`, 8 GB), and iOS 27.3.1 (`iPhone 11 Pro`, `A13 Bionic`, 4 GB) exposed three OS-level memory and scheduling behaviors that directly dictate how on-device speech models must be deployed on Apple Silicon.

### Finding 1: iOS 27.4 XNU Charges ANE `IOSurface` Buffers to `phys_footprint`

On **macOS 27.3 (`Mac M3 Pro`)**, loading Kirinki-Global with `.cpuAndNeuralEngine` takes `139.4 ms` (warm) and achieves **`128.1x` median E2E RTFx** (`132.4x` model RTFx; `19.01 ms` for a `15 s` encoder pass and `1.305 ms` median per decoder step). Crucially, macOS bills the `213.81 MiB` of ANE program/weight allocations to `ledger_tag_neural_nofootprint`, leaving the process's Jetsam-billed `phys_footprint` at just **`53.44 MiB`** (`267.25 MiB` total memory). By comparison, an 8-bit Core ML export of `Cohere 2.0 Nano` (`505.73 MiB` on disk) consumes `122.44 MiB` `phys_footprint` + `649.16 MiB` `neural_nofootprint` on ANE (`286.27 MiB` under `.cpuOnly`), and `Parakeet-TDT 0.6B v3` FP16 (`460.58 MiB` on disk) consumes `91.66 MiB` `phys_footprint` + `467.77 MiB` `neural_nofootprint`.

On **iOS 27.4 (`iPhone 15 Pro`)**, however, the XNU kernel accounts for ANE buffers differently: **`neural_nofootprint` is `0 MiB`**, and ANE `IOSurface` / program allocations are billed directly to the app's Jetsam-tracked **`phys_footprint` (`312.06 MiB` warm / `281.83 MiB` cold)**. For a **main iOS app** (`>3.06 GiB` available memory headroom), `.cpuAndNeuralEngine` is the clear winner—delivering **`41.84 ms` median latency (`92.66x` E2E RTFx)** on short `2–5 s` clips and **`96.49 ms` (`103.85x` E2E RTFx)** on medium `8–15 s` clips (`99.83%` token agreement with Mac ANE). For an **iOS keyboard extension**, `312.06 MiB` causes an immediate Jetsam kill.

### Finding 2: iOS 27.4 `BNNSGraph` Sequential-Reload Leak vs. Resident `5 s` `.cpuOnly`

To stay inside the keyboard extension's `~120 MiB` ceiling, the keyboard must use `.cpuOnly` execution (`BNNSGraph`) across the three Core ML models in the archive (`CohereEncoder1.mlmodelc`, `CohereEncoder2.mlmodelc` [which fuses encoder layers 12–23 and the cross-attention K/V projections], and `CohereDecoderStep.mlmodelc`, shipped alongside `embed_lut3_recipe.json` and `tokenizer.json`), where the encoders compile dual `5 s` (`501`-frame) and `15 s` (`1,501`-frame) `EnumeratedShapes` and keyboard mode strictly invokes only the `5 s` (`501`-frame) shape. A common pattern for memory-constrained extensions is sequential stage-by-stage loading—instantiating and releasing `MLModel(contentsOf:)` per clip so only one subgraph sits in RAM at a time.

On iOS 27.4, we discovered that repeatedly instantiating and deallocating `.cpuOnly` `MLModel` instances leaks **`+2–3 MiB` per cycle inside `BNNSGraph`**, accumulating **`+44.94 MiB` of upward drift across 24 clips** (`77.42 MiB -> 122.36 MiB`, peaking at **`129.50 MiB` `phys_footprint`**) while slowing warm P50 latency to **`157.50 ms` (`201.78 ms` P95, `24.30x` P50 RTFx)**.

Because Kirinki-Global's `lut2/lut3/lut4` weights are already `135.21 MiB` uncompressed and backed by read-only `mmap` pages, **keeping all three `5 s` `.cpuOnly` models permanently resident in memory** is both faster and smaller:

* **Resident Load-Once Overhead:** **`30.69 ms`** warm (`31.61 ms` on a fresh process launch), occupying just **`22.31 MiB`** `phys_footprint` after load.
* **Peak Keyboard `phys_footprint`:** **`56.28 MiB`** across the 24-clip stress suite (**`53.71 MiB`** on fresh launch; **`56.75 MiB`** during long multi-chunk overlap stitching)—less than half of the `~120 MiB` Jetsam limit.
* **Zero Leak Drift:** **`-0.86 MiB`** across 24 clips (`24/24` nominal thermal state).
* **Latency & Throughput:** **`113.46 ms` P50** / **`171.36 ms` P95** / **`199.02 ms` max** across 24 clips (**`34.27x` P50 RTFx**, range `22.36x–40.54x`).

For utterances exceeding `5 s` in keyboard mode, Kirinki-Global uses `5 s` windows with a `4 s` stride (`1 s` overlap). Because `5 s` acoustic chunks can trigger language-ID flips on mid-sentence continuations, we lock the session language after chunk 1 using Apple's `NLLanguageRecognizer` (`16/16` chunk-1 LID accuracy) and merge boundaries with a script-aware CJK character/word overlap stitcher. On native `10 s` clips across 6 languages (`en, es, de, zh, ja, fr`), chunk-1 LID locking + overlap merging reduces error from `29.63%` (naive space-join) and `9.14%` (per-chunk auto-LID) to **`7.22%`** (`+1.39 pp` vs. `5.83%` unchunked `15 s` explicit baseline, with **`0.00 pp` degradation on 5 of the 6 languages**: `en, es, de, zh, ja`). Across all 15 scored long clips (`10–36 s`), it drops error from `35.81%` (naive join) and `17.12%` (per-chunk auto-LID) to **`15.87%`** (`+7.46 pp` vs. `8.41%` `15 s` baseline). On a `51.7 s` (`13`-chunk) English dictation stress test, resident `5 s` stitching completes in **`1,745.0 ms` total (`29.63x` E2E RTFx)** at **`39.14 MiB` post-chunk peak `phys_footprint`**.

### Finding 3: A13 Bionic `0%` ANE `MLComputePlan` Gate

On older Apple Silicon such as **iPhone 11 Pro (`A13 Bionic`, 4 GB RAM, iOS 27.3.1)**, inspecting `MLComputePlan` reveals **`0%` ANE operator support** (`0/1,521` ops in `Encoder1`, `0/1,571` in `Encoder2`, `0/493` in `DecoderStep`) because A13's H12 ANE lacks native support for grouped-channel palettized lut decompression in this graph topology. Yet if an app requests `.cpuAndNeuralEngine` on A13, Core ML still materializes intermediate decompression buffers that balloon `phys_footprint` to **`1,177.50 MiB` warm (`1,203.71 MiB` cold)** while crawling at **`5.27–6.21x` RTFx**.

Querying `MLComputePlan` prior to model instantiation and automatically routing `0%`-ANE devices to `.cpuOnly` cuts peak `phys_footprint` by **`15.3x` to `77.14 MiB`** (`79.14 MiB` sustained across 10 clips, `-0.92 MiB` drift) and accelerates inference **`2.7x` to `14.82x` RTFx (`260.90 ms` median on `2–5 s` clips) and `16.90x` RTFx (`592.84 ms` median on `8–15 s` clips)**.

### Apple Silicon Hardware Matrix

| Device & OS | Runtime Mode | Warm Load (`ms`) | Peak `phys_footprint` (`MiB`) | `neural_nofootprint` (`MiB`) | Total Peak RAM (`MiB`) | Latency / Throughput |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Mac M3 Pro** (macOS 27.3) | `.cpuAndNE` (`15 s` window) | `139.40` | `53.44` | `213.81` | `267.25` | `19.01 ms` enc / `1.305 ms` dec (`128.1x` E2E RTFx) |
| **Mac M3 Pro** (macOS 27.3) | `.cpuOnly` (`15 s` window) | — | `95.97` | `0.00` | `95.97` | Desktop CPU fallback reference |
| **iPhone 15 Pro** (`A17 Pro`, iOS 27.4) | **Main App `.cpuAndNE` (`15 s`)** | `184.21` | `312.06` | `0.00` | `312.06` | `41.84 ms` (`2–5 s`, `92.66x`) / `96.49 ms` (`8–15 s`, `103.85x`) |
| **iPhone 15 Pro** (`A17 Pro`, iOS 27.4) | **Keyboard Resident `5 s` `.cpuOnly`** | `30.69` | **`56.28`** | `0.00` | **`56.28`** | **`113.46 ms` P50 / `171.36 ms` P95 (`34.27x` P50 RTFx, `-0.86 MiB` drift)** |
| **iPhone 15 Pro** (`A17 Pro`, iOS 27.4) | *Diagnostic:* Sequential `5 s` `.cpuOnly` | `6.74` / clip | `129.50` | `0.00` | `129.50` | `157.50 ms` P50 / `201.78 ms` P95 (`24.30x` RTFx, `+44.94 MiB` leak) |
| **iPhone 11 Pro** (`A13`, iOS 27.3.1) | **Auto-Routed `.cpuOnly` (`15 s`)** | `168.09` | **`77.14`** | `0.00` | **`77.14`** | `260.90 ms` (`2–5 s`, `14.82x`) / `592.84 ms` (`8–15 s`, `16.90x`) |
| **iPhone 11 Pro** (`A13`, iOS 27.3.1) | *Diagnostic Trap:* `.cpuAndNE` (`0%` ANE) | — | `1,177.50` | `0.00` | `1,177.50` | `5.27–6.21x` RTFx (`15.3x` higher RAM than `.cpuOnly`) |

---

## 4. Single-Shot Sealed `A3` Benchmark Certification (`86,860` Clips / Model)

To prevent test-set hill-climbing, Kirinki-Global (`Ch2`) was evaluated **exactly once** under our pre-registered sealed `A3` evaluation protocol (`protocol_sha256: c1df3fe006ab7bb6f45a53987a40d81fe8a3b483d8e81c8a3a64608f5d26e817`, `2,000` paired bootstrap replicates, `86,860` total test clips per model) against the unquantized FP16 `Cohere Transcribe 2.0 Nano` teacher in the identical evaluation harness.

### 4.1 Multilingual `FLEURS test` (`core12` Primary & `all14` Diagnostic)

Across the `8,897` clips of the primary `core12` `FLEURS test` suite, Kirinki-Global produces **`0/8,897` empty decodes** and tracks the `886.56 MB` FP16 teacher within **`+0.99 pp` (`+0.9946 pp`, 95% CI `[+0.88, +1.12]`)** under `auto_lid` (`language=None -> <|unklang|>`) and **`+0.97 pp` (`+0.9713 pp`, 95% CI `[+0.89, +1.05]`)** under `explicit_lang`.

| Language (`FLEURS test`) | Metric | Clips (`N`) | FP16 Nano (`auto_lid`) | Kirinki-Global (`auto_lid`) | $\Delta$ (`auto_lid`) | FP16 Nano (`explicit`) | Kirinki-Global (`explicit`) | $\Delta$ (`explicit`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **English (`en`)** | WER | `647` | `3.94%` | `4.80%` | `+0.86 pp` | `3.97%` | `4.79%` | `+0.82 pp` |
| **Spanish (`es`)** | WER | `908` | `2.94%` | `3.28%` | `+0.33 pp` | `2.92%` | `3.26%` | `+0.33 pp` |
| **French (`fr`)** | WER | `676` | `4.74%` | `5.98%` | `+1.24 pp` | `4.70%` | `5.95%` | `+1.26 pp` |
| **German (`de`)** | WER | `862` | `4.08%` | `5.00%` | `+0.92 pp` | `4.08%` | `4.98%` | `+0.90 pp` |
| **Italian (`it`)** | WER | `865` | `1.91%` | `2.47%` | `+0.56 pp` | `1.91%` | `2.45%` | `+0.55 pp` |
| **Portuguese (`pt`)** | WER | `919` | `3.77%` | `4.49%` | `+0.72 pp` | `3.73%` | `4.48%` | `+0.74 pp` |
| **Polish (`pl`)** | WER | `758` | `5.84%` | `8.02%` | `+2.18 pp` | `5.78%` | `7.95%` | `+2.18 pp` |
| **Mandarin (`zh`)** | CER | `945` | `8.85%` | `10.40%` | `+1.55 pp` | `8.85%` | `10.36%` | `+1.51 pp` |
| **Japanese (`ja`)** | CER | `650` | `4.19%` | `5.12%` | `+0.93 pp` | `4.22%` | `5.15%` | `+0.93 pp` |
| **Korean (`ko`)** | CER | `382` | `4.70%` | `5.01%` | `+0.31 pp` | `4.67%` | `4.93%` | `+0.27 pp` |
| **Arabic (`ar`)** | WER | `428` | `10.37%` | `11.24%` | `+0.87 pp` | `10.37%` | `11.28%` | `+0.91 pp` |
| **Vietnamese (`vi`)** | WER | `857` | `6.14%` | `7.60%` | `+1.46 pp` | `6.28%` | `7.55%` | `+1.27 pp` |
| **`core12` Macro Average** | **WER/CER** | **`8,897`** | **`5.12%`** | **`6.12%`** | **`+0.99 pp`** | **`5.12%`** | **`6.09%`** | **`+0.97 pp`** |
| *Untrained Diagnostic: Dutch (`nl`)* | *WER* | *`364`* | *`5.05%`* | *`6.64%`* | *`+1.60 pp`* | *`5.07%`* | *`6.56%`* | *`+1.49 pp`* |
| *Untrained Diagnostic: Greek (`el`)* | *WER* | *`650`* | *`7.76%`* | *`14.35%`* | *`+6.60 pp`* | *`7.74%`* | *`13.32%`* | *`+5.57 pp`* |
| *`all14` Diagnostic Macro Average* | *WER/CER* | *`9,911`* | *`5.30%`* | *`6.74%`* | *`+1.44 pp`* | *`5.31%`* | *`6.64%`* | *`+1.34 pp`* |

**Transparent Disclosures (`pl`, `nl`, `el`):**
1. **Polish (`pl`) inflectional sensitivity:** Within `core12`, Polish is the single language whose degradation vs. FP16 Nano exceeds `+2.00 pp` (**`8.02%` vs. `5.84%` `auto_lid`, `+2.18 pp`; `7.95%` vs. `5.78%` `explicit_lang`, `+2.18 pp`**; `1.37x–1.38x` relative ratio). Even after diluting `pl:spk:6892` in Stage-B QAT, rich Slavic inflectional suffixes remain sensitive to `lut2` encoder FFN quantization.
2. **Untrained diagnostic languages (`nl`, `el`):** `Cohere Transcribe 2.0 Nano` originally included Dutch (`nl`) and Greek (`el`), which were excluded from our `core12` QAT supervision mix. We report them separately in the `all14` diagnostic (`6.74%` `auto_lid` / `6.64%` `explicit_lang` across `9,911` clips). While untrained Dutch degrades gracefully via cross-lingual Germanic transfer (**`6.64%` `auto_lid` [`+1.60 pp`] / `6.56%` `explicit` [`+1.49 pp`]**), untrained Greek (`el`) uses a distinct alphabet and suffers severe degradation without QAT supervision (**`14.35%` `auto_lid` [`+6.60 pp`] / `13.32%` `explicit` [`+5.57 pp`]**). We do not recommend shipping `el` without adding Greek QAT shards.

### 4.2 Official Open ASR Leaderboard v1.18.0 7-Set & Supplementary Classic Benchmarks

We strictly separate the **Official Hugging Face Open ASR v1.18.0 7-Set** (`69,884` clips) from the **Supplementary Classic 7-Set and 8-Set** (`LibriSpeech`, `TED-LIUM v3`).

On the Official Open ASR v1.18.0 7-Set, our sealed `A3` harness runs uniform `<|verbatim|>` conditioning across all 7 datasets, yielding **`5.57%`** macro WER for unquantized FP16 Nano (`3.43%` on `SPGISpeech`), whereas Cohere's published leaderboard card (`5.22%`) switches `SPGISpeech` to `<|clean|>` (`2.18%`) under FP8 TensorRT (`cohere/config.sh`). Kirinki-Global achieves **`6.27%` macro WER**—within **`+0.70 pp` (`+0.705 pp`, 95% CI `[+0.61, +0.80]`)** of matched in-harness FP16 Nano (`+1.05 pp` vs. Nano's mixed-prompt published card), outperforming **`NVIDIA Parakeet-TDT 0.6B v3`** (**`6.38%`** historical / **`6.51%`** live Dec 22, 2026 leaderboard) and **`Kirinki-110M-en`** (**`8.68%`** v1 Core ML ANE / **`7.84%`** v2 official HF Jobs H200 NeMo at `5,530×` RTFx) at less than a third of Parakeet's Core ML footprint.

| Benchmark Suite & Dataset | Scored Clips (`N`) | FP16 Nano (In-Harness `<\|verbatim\|>`) | FP16 Nano (Published Card) | Kirinki-Global (`135.1 MB`) | $\Delta$ vs. In-Harness Nano (95% CI) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Official v1.18.0: AMI Meeting (Cleaned)** | `7,715` | `8.20%` | `7.70%` | `8.61%` | `+0.41 pp` (`[+0.20, +0.62]`) |
| **Official v1.18.0: Earnings-22 (AA-chunked)** | `6` | `5.38%` | `5.05%` | `6.23%` | `+0.85 pp` (`[+0.58, +1.14]`) |
| **Official v1.18.0: GigaSpeech (Cleaned)** | `18,757` | `7.97%` | `7.33%` | `8.28%` | `+0.31 pp` (`[+0.26, +0.36]`) |
| **Official v1.18.0: SPGISpeech (`test`)** | `39,341` | `3.43%` | `2.18%` | `3.59%` | `+0.16 pp` (`[+0.14, +0.18]`) |
| **Official v1.18.0: URGENT 2024 (Noisy)** | `1,000` | `9.09%` | `9.82%` | `11.65%` | `+2.57 pp` (`[+2.07, +3.11]`) |
| **Official v1.18.0: Voice Arena Monsoon (`en-IN`)** | `2,102` | `3.04%` | `2.85%` | `3.52%` | `+0.48 pp` (`[+0.37, +0.60]`) |
| **Official v1.18.0: VoxPopuli (AA-Cleaned)** | `628` | `1.86%` | `1.60%` | `2.01%` | `+0.15 pp` (`[+0.02, +0.28]`) |
| **Official Open ASR v1.18.0 7-Set Macro WER** | **`69,884`** | **`5.57%`** | **`5.22%`** | **`6.27%`** | **`+0.70 pp` (`[+0.61, +0.80]`)** |
| *Supplementary: LibriSpeech (`test-clean`)* | *`2,620`* | *`1.63%`* | — | *`1.96%`* | *`+0.33 pp`* |
| *Supplementary: LibriSpeech (`test-other`)* | *`2,939`* | *`3.30%`* | — | *`4.03%`* | *`+0.72 pp`* |
| *Supplementary: TED-LIUM v3 (`test`)* | *`1,155`* | *`2.35%`* | — | *`2.62%`* | *`+0.27 pp`* |
| **Supplementary Classic 7-Set Macro WER** | — | **`4.54%`** | — | **`4.96%`** | **`+0.42 pp` (`[+0.36, +0.48]`)** |
| **Supplementary Classic 8-Set Macro WER** | — | **`4.26%`** | — | **`4.67%`** | **`+0.40 pp` (`[+0.35, +0.45]`)** |

**Transparent Disclosure (`URGENT 2024 Noisy`):** On the 6 clean/standard splits of the Official Open ASR v1.18.0 suite, Kirinki-Global trails in-harness FP16 Nano by just `+0.15 pp` to `+0.85 pp`. The single outlier is **`URGENT 2024 (Noisy)`** (**`11.65%` vs. `9.09%` in-harness FP16 Nano, `+2.57 pp`, 95% CI `[+2.07, +3.11]`; `9.82%` on Nano's published card**), where extreme multi-condition additive noise and heavy reverberation stress the `lut2` encoder FFNs. On the separate **Supplementary Classic 7-Set**, Kirinki-Global scores **`4.96%`** (`+0.42 pp` vs. `4.54%` FP16 Nano), matching `Bark 3.0` (`4.94%`), and reaches **`4.67%`** (`+0.40 pp` vs. `4.26%` FP16 Nano) on the **Supplementary Classic 8-Set**.

### 4.3 Dual-Mode Disfluency Cleaning (`DisfluencySpeech test`)

Unlike standard Whisper normalizers that strip spoken hesitations before scoring—hiding whether a model actually removes or preserves fillers—we evaluate `amaai-lab/DisfluencySpeech` (`test`, `250` clips) using `FillerPreservingEnglishNormalizer`, which explicitly retains `um, uh, er, ah, hmm, mm, uh-huh`:

* **Verbatim Mode (`<|verbatim|>` vs. `transcript_a`):** Kirinki-Global achieves **`2.82%` WER** vs. **`2.57%`** for FP16 Nano—a statistically indistinguishable **`+0.24 pp` difference (`95% CI [-0.09, +0.58] pp`, `p = 0.169`)**—while achieving a **`0.945` filler F1** (`0.935` precision, `0.956` recall), outperforming FP16 Nano's **`0.915` filler F1**.
* **Clean Dictation Mode (`<|clean|>` vs. disfluency-stripped `transcript_c`):** Whereas uncleaned verbatim transcripts yield `15.91%` WER against `transcript_c` and our previous two-model cascade (`Kirinki-110M + Edit-14M`) scored **`10.08%` WER**, single-model Kirinki-Global in `<|clean|>` mode achieves **`9.10%` WER** (`+0.41 pp` vs. `8.69%` FP16 Nano, 95% CI `[+0.12, +0.73]`), removing **`93.3%` (`93.33%`) of spoken fillers** and leaving **`94.6%` of clips with zero residual fillers**.

---

## 5. Summary of Deployment Recommendations

1. **iOS Keyboard Extensions (`~120 MiB` Jetsam limit):** Deploy the **`5 s`-specialized `.cpuOnly` models permanently resident** in RAM (`56.28 MiB` peak `phys_footprint`, `30.69 ms` warm load-once, `113.46 ms` P50 latency, `34.27x` P50 RTFx). Never reload `.cpuOnly` `MLModel` instances per utterance on iOS 27.4 (`+44.94 MiB` `BNNSGraph` leak over 24 clips), and never enable `.cpuAndNeuralEngine` inside a keyboard extension (`312.06 MiB` XNU `IOSurface -> phys_footprint` charge). For utterances `>5 s`, lock chunk-1 language via `NLLanguageRecognizer` and stitch with `1 s` script-aware overlap.
2. **Main iOS Apps (`A14+` / `A17 Pro`) & macOS Apps (`M1–M4`):** Use the **`15 s` `.cpuAndNeuralEngine` pipeline** (`128.1x` E2E RTFx on Mac M3 Pro at `53.44 MiB` `phys_footprint`; `92.66–103.85x` E2E RTFx on iPhone 15 Pro at `312.06 MiB` `phys_footprint`).
3. **Legacy Apple Silicon (`A13 Bionic` and older):** Query `MLComputePlan` before loading. If ANE operator coverage is `0%`, force `.cpuOnly` to avoid the `1,177.50 MiB` `.cpuAndNeuralEngine` memory trap and run at `77.14 MiB` `phys_footprint` (`14.82–16.90x` RTFx).
