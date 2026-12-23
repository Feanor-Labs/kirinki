# Contributing to Kirinki

We welcome bug reports, device telemetry, runtime bindings, and improvements to the Swift and Python SDKs.

## Running Tests Locally

### Swift Package (`macOS 14+` / Apple Silicon)

```bash
swift test
```

### Python SDK & CLI

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Pull Request Guidelines

- Keep Core ML runtime code zero-dependency where practical (Swift: Foundation / CoreML / Accelerate / CryptoKit / NaturalLanguage; Python Core ML: `coremltools` + `numpy`).
- Preserve numerical parity on `SlaneyMelFrontend`, `KEBD v1` embedding reconstruction, and `OfflineITNFormatter` — add unit tests for any changes.
- Do not commit model weights (`.mlmodelc`, `.safetensors`, `.onnx`, `.zip`) or raw audio fixtures into git.
- All code contributions are accepted under the Apache License 2.0 (see `LICENSE`).
