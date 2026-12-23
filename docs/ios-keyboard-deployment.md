# iOS Keyboard Extension & Apple Silicon Deployment Guide

Shipping accurate speech-to-text inside an iOS third-party keyboard extension hits an immediate operating-system wall: **Darwin's Jetsam killer terminates keyboard extensions whose dirty `phys_footprint` exceeds `~120 MiB`** (leaving `~85–95 MiB` after keyboard UI overhead).

During physical-device profiling of **Kirinki-Global** (`135.11 MB` Core ML archive) and **Kirinki-110M + Edit-14M** (`74.15 MB` archive) across **Mac M3 Pro (macOS 27.3)**, **iPhone 15 Pro (A17 Pro, iOS 27.4)**, and **iPhone 11 Pro (A13 Bionic, 4 GB, iOS 27.3.1)**, we uncovered three OS-level Core ML and XNU kernel behaviors that directly determine whether an on-device speech model survives in production.

All three mitigations are implemented directly in the `Kirinki` Swift Package (`Sources/Kirinki/`).

---

## 1. iOS 27.4 XNU Charges ANE `IOSurface` Buffers to `phys_footprint`

On **macOS**, Core ML bills compiled Neural Engine program and weight buffers (`213.81 MiB` for `Kirinki-Global`) to `ledger_tag_neural_nofootprint`, keeping the process's Jetsam-billed `phys_footprint` at **`53.44 MiB`**.

On **iOS 27.4 (iPhone 15 Pro)**, however, XNU reports `neural_nofootprint = 0 MiB` and bills ANE `IOSurface` / program allocations directly to **`phys_footprint` (`312.06 MiB` warm / `281.83 MiB` cold)**.

- **Main iOS app (`>3 GiB` headroom):** `.cpuAndNeuralEngine` (`DeploymentProfile.mainAppAutomatic`) is optimal — **`41.84 ms`** median on `2–5 s` clips (`92.66×` RTFx) and **`96.49 ms`** on `8–15 s` clips (`103.85×` RTFx).
- **iOS keyboard extension (`~120 MiB` ceiling):** `312.06 MiB` causes an immediate Jetsam kill. Keyboard extensions running `Kirinki-Global` must use `.cpuOnly` (`DeploymentProfile.keyboardResident5s`).

---

## 2. Never Reload `.cpuOnly` `MLModel` Per Utterance on iOS 27.4 (`BNNSGraph` Leak)

A common pattern for memory-constrained extensions is sequential stage-by-stage loading: instantiating `MLModel(contentsOf:)` per utterance and releasing it immediately afterward.

On iOS 27.4, repeatedly instantiating and deallocating `.cpuOnly` `MLModel` graphs leaks **`+2–3 MiB` per cycle inside `BNNSGraph`**, accumulating **`+44.94 MiB` of unrecovered `phys_footprint` across 24 clips** (`77.42 MiB -> 122.36 MiB`, peaking at **`129.50 MiB`**) while degrading P50 latency to `157.50 ms` (`201.78 ms` P95).

**Production pattern (`DeploymentProfile.keyboardResident5s`):**
1. Keep all three `5 s`-specialized `.cpuOnly` subgraphs (`CohereEncoder1`, `CohereEncoder2`, `CohereDecoderStep`) **permanently resident** for the lifetime of the keyboard process.
2. Strictly invoke only the `5 s` (`501`-frame) `EnumeratedShapes` branch so Core ML never materializes `15 s` activation workspaces.
3. Map the deduplicated `embed_lut3.bin` read-only via `MAP_SHARED` `mmap` (`MmapPalettizedEmbedding`) — clean file-backed pages contribute **`0` dirty bytes** to `phys_footprint`.

**Measured result on iPhone 15 Pro (24-clip stress suite):**
- Warm load-once time: **`30.69 ms`** (`22.31 MiB` idle `phys_footprint`)
- Peak `phys_footprint`: **`56.28 MiB`** (`53.71 MiB` fresh launch; `56.75 MiB` during long-form overlap stitching)
- Memory drift across 24 clips: **`-0.86 MiB`** (`24/24` nominal thermal state)
- Latency & throughput: **`113.46 ms` P50** / **`171.36 ms` P95** / **`34.27×` P50 RTFx**

For utterances exceeding `5 s`, `KirinkiGlobalTranscriber` automatically segments audio into `5.0 s` windows with `4.0 s` stride (`1.0 s` overlap), locks the session language on Chunk 1 via `NLLanguageRecognizer` (`16/16` verified accuracy), and stitches boundaries with `OverlapStitcher` (character-level fuzzy matching for CJK `zh`/`ja`, word-level anchor matching with Romance elision handling for alphabetic scripts).

---

## 3. Legacy Apple Silicon (`A13 Bionic` and Older): Always Gate with `MLComputePlan`

On **iPhone 11 Pro (`A13 Bionic`, 4 GB RAM, iOS 27.3.1)**, querying `MLComputePlan` shows **`0%` ANE operator support** (`0/1,521` ops in `CohereEncoder1`, `0/1,571` in `CohereEncoder2`, `0/493` in `CohereDecoderStep`) for grouped-channel LUT graphs.

If an app blindly passes `.cpuAndNeuralEngine` on A13, Core ML allocates massive CPU/ANE staging buffers that balloon `phys_footprint` to **`1,177.50 MiB` warm (`1,203.71 MiB` cold)** while crawling at **`5.27–6.21×` RTFx**.

Calling `ComputePlanRouter.recommendedComputeUnits(bundleURL:profile:)` (done automatically by `KirinkiGlobalTranscriber.load(bundleURL:profile: .mainAppAutomatic)`) detects `0%` ANE placement before instantiating any `MLModel` and routes to `.cpuOnly`:
- Peak `phys_footprint`: **`77.14 MiB`** (**15.3× reduction** vs. `1,177.50 MiB`; `-0.92 MiB` drift across 10 clips)
- Throughput: **`14.82×` RTFx (`260.90 ms`)** on `2–5 s` clips and **`16.90×` RTFx (`592.84 ms`)** on `8–15 s` clips (**2.7× faster**)

---

## Recommended Configuration Matrix

| Target Context | Recommended Model | Swift Configuration | Peak `phys_footprint` |
|---|---|---|---:|
| **iOS Keyboard Extension (Multilingual 12-lang + Clean)** | `Kirinki-Global` | `KirinkiGlobalTranscriber(bundleURL: url, profile: .keyboardResident5s)` | `56.28 MiB` |
| **iOS Keyboard Extension (Ultra-fast English-only)** | `Kirinki-110M + Edit-14M` | `Kirinki110MTranscriber(bundleURL: url, computeUnits: .cpuAndNeuralEngine)` (6 GB+ iPhone) or `.cpuOnly` (4 GB A13) | `27.3–39.3 MB` |
| **iOS / macOS Main App (All Apple Silicon)** | `Kirinki-Global` | `try await KirinkiGlobalTranscriber.load(bundleURL: url, profile: .mainAppAutomatic)` | `53.4 MiB` Mac / `312.1 MiB` A17 / `77.1 MiB` A13 |
