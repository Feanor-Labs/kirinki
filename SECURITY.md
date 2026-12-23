# Security Policy

Kirinki runs 100% offline on-device with zero telemetry and zero network calls during inference.

## Model Integrity Verification

All official Core ML release archives include pinned SHA-256 checksums in the model registry (`Sources/Kirinki/KirinkiModels.swift` and `python/kirinki/registry.py`). The `KEBD v1` embedding reconstructor additionally verifies both the source decoder `weight.bin` SHA-256 and the reconstructed `embed_lut3.bin` SHA-256 before memory-mapping.

## Reporting a Vulnerability

If you discover a security issue in the Kirinki SDK, bundle parser, or model distribution pipeline, please report it privately via GitHub Security Advisories on `Feanor-Labs/kirinki` or contact Feanor Labs directly rather than opening a public issue.
