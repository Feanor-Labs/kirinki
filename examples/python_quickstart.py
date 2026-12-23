#!/usr/bin/env python3
"""Quickstart examples for Kirinki-Global and Kirinki-110M on Apple Silicon Core ML."""
from __future__ import annotations

from pathlib import Path
import sys

from kirinki import download_coreml_bundle, format_offline_itn
from kirinki.en_110m import Kirinki110MTranscriber
from kirinki.global_coreml import KirinkiGlobalCoreMLTranscriber


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python examples/python_quickstart.py <audio.wav> [global|110m]")
        print("\nOffline ITN v2 demo (0 MB, no download needed):")
        sample = "Shipping v four point two on November twenty second for four dollars and ninety nine cents."
        print("  Input :", sample)
        print("  Output:", format_offline_itn(sample))
        return

    audio_path = Path(sys.argv[1])
    model_key = sys.argv[2] if len(sys.argv) > 2 else "global"

    if model_key == "110m":
        bundle_dir = download_coreml_bundle("110m")
        transcriber = Kirinki110MTranscriber(bundle_dir)
        res = transcriber.transcribe_file(audio_path, clean=True, itn=True)
        print(f"[Kirinki-110M] {res.text}")
        print(f"  ASR: {res.asr_ms:.1f} ms ({res.rtfx:.1f}x RTFx) | Edit: {res.edit_ms:.2f} ms | ITN: {res.itn_ms:.2f} ms")
    else:
        bundle_dir = download_coreml_bundle("global")
        with KirinkiGlobalCoreMLTranscriber(bundle_dir) as transcriber:
            clean = transcriber.transcribe_file(audio_path, language=None, mode="clean")
            verbatim = transcriber.transcribe_file(audio_path, language=None, mode="verbatim")
            print(f"[Kirinki-Global clean]    {clean.text} ({clean.rtfx:.1f}x RTFx)")
            print(f"[Kirinki-Global verbatim] {verbatim.text} ({verbatim.rtfx:.1f}x RTFx)")


if __name__ == "__main__":
    main()
