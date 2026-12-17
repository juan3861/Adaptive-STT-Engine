"""CLI entrypoint for Adaptive STT Engine v2.0 (AGI Auditory Cortex)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import uvicorn

from api.server import create_app
from benchmarks.suite import run_ab_benchmark
from engine.config import EngineConfig
from engine.orchestrator import AdaptiveSTTEngine


def fix_mangled_string(s: str) -> str:
    """Restore UTF-8 strings mangled by Windows PowerShell cp1252/cp850 encoding."""
    for enc in ("cp1252", "cp850", "cp437", "iso-8859-1"):
        try:
            return s.encode(enc).decode("utf-8")
        except UnicodeError:
            continue
    return s


def main() -> int:
    parser = argparse.ArgumentParser(description="ADAPTIVE STT ENGINE v2.0 (AGI Auditory Cortex) CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("transcribe", help="Transcribe audio with Metacognitive Supervision, SED, and Zone Meter")
    p_tr.add_argument("audio_file", help="Path to input WAV/FLAC/MP3/OGG")
    p_tr.add_argument("--resident", action="store_true", help="Use resident RX 580 Vulkan whisper-server")
    p_tr.add_argument("--deep", action="store_true", help="Force deep cross-architecture consensus (Whisper + FastConformer)")
    p_tr.add_argument("--vocab", default="", help="Comma-separated extra domain terms")
    p_tr.add_argument("--max-range", type=float, default=3.0, help="Pickup radius in meters (e.g. 0.5, 1.0, 3.0)")
    p_tr.add_argument("--zone-policy", default="tag_passive", choices=["tag_passive", "discard"])
    p_tr.add_argument("--loopback-ref", default="", help="Optional PC speaker reference WAV for NLMS AEC")

    p_srv = sub.add_parser("serve", help="Run standalone HTTP & Sub-200ms Streaming API server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8095)
    p_srv.add_argument("--ssl-certfile", default=os.environ.get("ADAPTIVE_STT_SSL_CERT", ""))
    p_srv.add_argument("--ssl-keyfile", default=os.environ.get("ADAPTIVE_STT_SSL_KEY", ""))

    sub.add_parser("benchmark", help="Run reproducible A/B empirical benchmark suite")

    p_fb = sub.add_parser("feedback", help="Record a validated error correction")
    p_fb.add_argument("--wrong", required=True)
    p_fb.add_argument("--right", required=True)

    p_ev = sub.add_parser("enroll-voice", help="Enroll speaker voice (48-D Cepstral + 192-D Neural TitaNet)")
    p_ev.add_argument("target_path", help="WAV file or directory containing speaker WAVs")

    args = parser.parse_args()
    cfg = EngineConfig()

    if args.command == "transcribe":
        eng = AdaptiveSTTEngine(config=cfg, use_resident_whisper=args.resident)
        try:
            extra = [fix_mangled_string(x.strip()) for x in args.vocab.split(",") if x.strip()]
            ref_p = Path(fix_mangled_string(args.loopback_ref)) if args.loopback_ref else None
            res = eng.transcribe_file(
                Path(fix_mangled_string(args.audio_file)),
                extra_vocabulary=extra,
                force_deep=args.deep,
                loopback_ref_path=ref_p,
                max_range_meters=args.max_range,
                out_of_zone_policy=args.zone_policy,
            )
            print(json.dumps(res.model_dump(), ensure_ascii=False, indent=2))
        finally:
            eng.close()
        return 0

    if args.command == "serve":
        app = create_app(config=cfg, use_resident_whisper=True)
        uv_kwargs = {"host": args.host, "port": args.port, "log_level": "info"}
        if args.ssl_certfile and args.ssl_keyfile and Path(args.ssl_certfile).exists() and Path(args.ssl_keyfile).exists():
            uv_kwargs["ssl_certfile"] = args.ssl_certfile
            uv_kwargs["ssl_keyfile"] = args.ssl_keyfile
        uvicorn.run(app, **uv_kwargs)
        return 0

    if args.command == "benchmark":
        summary = run_ab_benchmark()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "feedback":
        eng = AdaptiveSTTEngine(config=cfg, use_resident_whisper=False)
        ok = eng.error_memory.record_correction(fix_mangled_string(args.wrong), fix_mangled_string(args.right))
        if ok:
            eng.vocab.add_terms([fix_mangled_string(args.right)])
        print(json.dumps({"accepted": ok, "entries": eng.error_memory.list_entries()}, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    if args.command == "enroll-voice":
        eng = AdaptiveSTTEngine(config=cfg, use_resident_whisper=False)
        rep = eng.enroll_target_voice(Path(fix_mangled_string(args.target_path)))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
