# Reproducible Benchmarks & Darwin RAM Harnesses

This directory contains the standalone native Swift memory profiling harnesses and sanitized JSON benchmark receipts backing every hardware and accuracy metric reported for **Kirinki-110M** and **Kirinki-Global**.

## 1. Standalone Core ML RAM Measurement (`Darwin TASK_VM_INFO`)

Both Swift harnesses launch as fresh native macOS processes (`~1.64 MB` empty baseline, zero Python/UI overhead) and sample Mach `TASK_VM_INFO` every 10 ms to report:
- `physFootprintMB` — Darwin Jetsam-billed dirty memory (`phys_footprint`)
- `neuralNoFootprintMB` — macOS Apple Neural Engine buffer ledger (`ledger_tag_neural_nofootprint`)
- `residentMB` — resident set size (`resident_size`)

### Compile & Run (`Kirinki-110M` or any `.mlmodelc` directory)

```bash
swiftc -O benchmarks/measure_coreml_ram.swift -framework CoreML -framework Foundation -o /tmp/measure_coreml_ram

/tmp/measure_coreml_ram \
  --label "Kirinki-110M + Edit-14M" \
  --compute-units cpuAndNeuralEngine \
  ~/.cache/kirinki/110m/bundle/coreml
```

### Compile & Run (`Kirinki-Global` with `KEBD v1` `mmap` embedding + 67-step decode loop)

```bash
swiftc -O benchmarks/measure_cohere_keyboard_ram.swift -framework CoreML -framework Foundation -o /tmp/measure_cohere_ram

/tmp/measure_cohere_ram \
  --label "Kirinki-Global" \
  --compute-units cpuAndNeuralEngine \
  --embed-bin ~/.cache/kirinki/global/bundle/embed_lut3.bin \
  --decode-steps 67 \
  ~/.cache/kirinki/global/bundle
```

## 2. Included Sanitized JSON Receipts (`benchmarks/results/`)

| File | Description |
|---|---|
| `giant_ram_benchmark.json` | Apples-to-apples Apple Silicon Core ML RAM comparison across 10 ASR models (`Kirinki-110M`, `Whisper tiny/large-v3/turbo`, `Fluid Speech Mini`, `Bark 3.0`, `Parakeet 0.6B v3`, `Cohere 2.0 Nano 8-bit`). |
| `public_benchmarks_results.json` | `Kirinki-110M` Open ASR public splits (11 splits, 169.9 h), `DisfluencySpeech`, `VoiceArena Dictation`, and `VoiceArena Entity ASR`. |
| `iphone15pro_kirinki_110m_bench.json` | Physical iPhone 15 Pro (`A17 Pro`) telemetry for `Kirinki-110M + Edit-14M` (ANE & CPU-only). |
| `iphone11pro_kirinki_110m_bench.json` | Physical 4 GB iPhone 11 Pro (`A13`) telemetry for `Kirinki-110M + Edit-14M`. |
| `kirinki_global_a3_cert_protocol.json` | Pre-registered sealed Protocol A3 evaluation manifest (`protocol_sha256`). |
| `kirinki_global_a3_certification.json` | Full single-shot sealed A3 evaluation (`86,860` test clips/model, 2,000 paired bootstrap replicates): `FLEURS core12` + `all14`, Official Open ASR v1.18.0 7-Set, Classic 7/8-Set, and filler-preserving `DisfluencySpeech`. |
| `iphone15pro_kirinki_global_bench.json` | Physical iPhone 15 Pro (`A17 Pro`, iOS 27.4) main-app ANE & `.cpuOnly` benchmark for `Kirinki-Global`. |
| `iphone15pro_kirinki_global_5s_keyboard_bench.json` | Physical iPhone 15 Pro (`A17 Pro`, iOS 27.4) resident `5 s` `.cpuOnly` (`56.28 MiB`) vs. sequential reload (`+44.94 MiB` `BNNSGraph` leak) and long-form overlap stitching benchmark. |
| `iphone11pro_kirinki_global_bench.json` | Physical 4 GB iPhone 11 Pro (`A13`, iOS 27.3.1) `MLComputePlan` `0%`-ANE trap (`1,177.5 MiB`) vs. auto-routed `.cpuOnly` (`77.14 MiB`). |
| `pixel11_portable_bench.json` | Physical Google Pixel 11 (`Tensor G6`, Android 17, `arm64-v8a`) C++20/NEON `.kbin` v1 telemetry, `64/64` parity vs. M3 Pro C++, big.LITTLE scheduler sweeps, and `RssAnon`/`RssFile` memory receipts for both models. |
