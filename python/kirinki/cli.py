"""Command-line interface for Kirinki (`kirinki models | download | transcribe | edit`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from .itn import format_offline_itn
from .registry import CORE12_LANGUAGES, MODELS, download_coreml_bundle, get_model_spec


def _cmd_models(_args: argparse.Namespace) -> int:
    print("Available Kirinki Models (Feanor Labs):\n")
    for key, spec in MODELS.items():
        langs = ", ".join(spec.languages)
        print(f"  {key:<8} {spec.name}")
        print(f"           HF Repo : https://huggingface.co/{spec.hf_repo_id}")
        print(f"           License : {spec.license}")
        print(f"           Core ML : {spec.coreml_zip_bytes / 1_000_000:.2f} MB ZIP / {spec.uncompressed_mb:.2f} MB unpacked")
        print(f"           Langs   : {langs}")
        print(f"           Summary : {spec.summary}\n")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    spec = get_model_spec(args.model)
    bundle_dir = download_coreml_bundle(
        spec.key,
        cache_dir=args.cache_dir,
        verify_sha256=not args.no_verify,
        force=args.force,
    )
    print(f"Ready: {spec.name} -> {bundle_dir}")
    return 0


def _cmd_transcribe(args: argparse.Namespace) -> int:
    spec = get_model_spec(args.model)

    if spec.key == "110m":
        if args.backend != "coreml":
            raise SystemExit("Kirinki-110M CLI currently supports --backend coreml (macOS Apple Silicon).")
        from .en_110m import Kirinki110MTranscriber

        model_dir = args.model_dir or download_coreml_bundle("110m", cache_dir=args.cache_dir)
        use_clean = args.mode == "clean"
        use_itn = not args.no_itn
        transcriber = Kirinki110MTranscriber(
            model_dir,
            compute_units=args.compute_units,
            load_edit=use_clean,
            delete_threshold=args.threshold,
        )
        res = transcriber.transcribe_file(args.audio, clean=use_clean, itn=use_itn)
        if args.json:
            print(
                json.dumps(
                    {
                        "model": spec.key,
                        "text": res.text,
                        "raw_text": res.raw_text,
                        "raw_itn_text": res.raw_itn_text,
                        "audio_seconds": round(res.audio_seconds, 2),
                        "asr_ms": round(res.asr_ms, 2),
                        "edit_ms": round(res.edit_ms, 2),
                        "itn_ms": round(res.itn_ms, 2),
                        "rtfx": round(res.rtfx, 1),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(res.text)
            print(
                f"[{res.audio_seconds:.2f}s | ASR {res.asr_ms:.1f} ms ({res.rtfx:.1f}x RTFx) | "
                f"Edit {res.edit_ms:.2f} ms | ITN {res.itn_ms:.2f} ms]"
            )
        return 0

    # Kirinki-Global
    language = None if (args.language is None or args.language == "auto") else args.language
    if args.backend == "transformers":
        from .global_transformers import KirinkiGlobalTransformersTranscriber

        tr = KirinkiGlobalTransformersTranscriber(model_id=args.hf_model or spec.hf_repo_id)
        res_tf = tr.transcribe_file(args.audio, language=language, mode=args.mode)
        if args.json:
            print(
                json.dumps(
                    {
                        "model": spec.key,
                        "backend": "transformers",
                        "language": res_tf.language,
                        "mode": res_tf.mode,
                        "text": res_tf.text,
                        "audio_seconds": round(res_tf.audio_seconds, 2),
                        "total_ms": round(res_tf.total_ms, 2),
                        "rtfx": round(res_tf.rtfx, 1),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(res_tf.text)
            print(f"[{res_tf.audio_seconds:.2f}s | {res_tf.total_ms:.1f} ms ({res_tf.rtfx:.1f}x RTFx) | {res_tf.language}/{res_tf.mode}]")
        return 0

    from .global_coreml import KirinkiGlobalCoreMLTranscriber

    model_dir = args.model_dir or download_coreml_bundle("global", cache_dir=args.cache_dir)
    cu = "cpu_only" if args.keyboard_mode else args.compute_units
    tr_cm = KirinkiGlobalCoreMLTranscriber(
        model_dir,
        compute_units=cu,
        keyboard_mode=args.keyboard_mode,
    )
    try:
        res_cm = tr_cm.transcribe_file(
            args.audio,
            language=language,
            mode=args.mode,
        )
    finally:
        tr_cm.close()

    if args.json:
        print(
            json.dumps(
                {
                    "model": spec.key,
                    "backend": "coreml",
                    "compute_units": cu,
                    "keyboard_mode": args.keyboard_mode,
                    "language": res_cm.language,
                    "mode": res_cm.mode,
                    "text": res_cm.text,
                    "audio_seconds": round(res_cm.audio_seconds, 2),
                    "total_ms": round(res_cm.total_ms, 2),
                    "rtfx": round(res_cm.rtfx, 1),
                    "chunks": res_cm.num_chunks,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(res_cm.text)
        print(
            f"[{res_cm.audio_seconds:.2f}s | {res_cm.total_ms:.1f} ms ({res_cm.rtfx:.1f}x RTFx) | "
            f"{res_cm.language}/{res_cm.mode} | chunks={res_cm.num_chunks}]"
        )
    return 0


def _cmd_edit(args: argparse.Namespace) -> int:
    if args.itn_only:
        print(format_offline_itn(args.text))
        return 0

    from .edit_14m import KirinkiEditCoreML

    model_dir = args.model_dir or download_coreml_bundle("110m", cache_dir=args.cache_dir)
    runner = KirinkiEditCoreML(model_dir, delete_threshold=args.threshold)
    cleaned, ms = runner.edit(args.text, apply_itn=not args.no_itn)
    print(cleaned)
    if not args.quiet:
        print(f"[{ms:.2f} ms on Apple Neural Engine]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kirinki",
        description="Kirinki on-device ASR & disfluency-cleaning CLI (Feanor Labs).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_models = sub.add_parser("models", help="List available Kirinki models, sizes, and Hugging Face IDs.")
    p_models.set_defaults(func=_cmd_models)

    p_dl = sub.add_parser("download", help="Download and SHA-256 verify a Kirinki Core ML bundle from Hugging Face.")
    p_dl.add_argument("model", choices=("110m", "global"), help="Model family key ('110m' or 'global').")
    p_dl.add_argument("--cache-dir", type=Path, default=None, help="Override local cache directory (default: ~/.cache/kirinki).")
    p_dl.add_argument("--force", action="store_true", help="Force re-download and re-extraction.")
    p_dl.add_argument("--no-verify", action="store_true", help="Skip SHA-256 verification (not recommended).")
    p_dl.set_defaults(func=_cmd_download)

    p_tr = sub.add_parser("transcribe", help="Transcribe an audio file using Kirinki-110M or Kirinki-Global.")
    p_tr.add_argument("audio", type=Path, help="Input audio file (WAV, M4A, MP3, FLAC).")
    p_tr.add_argument("--model", default="global", choices=("110m", "global"), help="Model to run (default: global).")
    p_tr.add_argument("--backend", default="coreml", choices=("coreml", "transformers"), help="Execution backend (default: coreml).")
    p_tr.add_argument("--mode", default="clean", choices=("clean", "verbatim"), help="Disfluency mode (default: clean).")
    p_tr.add_argument(
        "--language",
        default="auto",
        choices=("auto",) + CORE12_LANGUAGES,
        help="Language code for Kirinki-Global, or 'auto' for single-pass LID (default: auto).",
    )
    p_tr.add_argument("--model-dir", type=Path, default=None, help="Local directory with compiled .mlmodelc files.")
    p_tr.add_argument("--hf-model", default=None, help="Override Hugging Face model ID for --backend transformers.")
    p_tr.add_argument("--cache-dir", type=Path, default=None, help="Override bundle cache directory.")
    p_tr.add_argument("--compute-units", default="cpu_and_ne", choices=("cpu_and_ne", "cpu_only", "all"))
    p_tr.add_argument("--keyboard-mode", action="store_true", help="Use resident 5s .cpuOnly keyboard envelope (Kirinki-Global).")
    p_tr.add_argument("--threshold", type=float, default=None, help="Delete threshold for Kirinki-Edit-14M (default: 0.65).")
    p_tr.add_argument("--no-itn", action="store_true", help="Disable Offline ITN v2 (Kirinki-110M).")
    p_tr.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_tr.set_defaults(func=_cmd_transcribe)

    p_ed = sub.add_parser("edit", help="Clean fillers/self-corrections (Kirinki-Edit-14M) and/or apply Offline ITN v2.")
    p_ed.add_argument("text", help="Input transcript text.")
    p_ed.add_argument("--itn-only", action="store_true", help="Run deterministic Offline ITN v2 only (0 MB, no Core ML).")
    p_ed.add_argument("--no-itn", action="store_true", help="Skip Offline ITN v2 after neural editing.")
    p_ed.add_argument("--model-dir", type=Path, default=None, help="Local directory containing KirinkiEdit.mlmodelc.")
    p_ed.add_argument("--cache-dir", type=Path, default=None, help="Override bundle cache directory.")
    p_ed.add_argument("--threshold", type=float, default=None, help="Delete probability threshold (default: 0.65).")
    p_ed.add_argument("--quiet", action="store_true", help="Suppress latency footer.")
    p_ed.set_defaults(func=_cmd_edit)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
