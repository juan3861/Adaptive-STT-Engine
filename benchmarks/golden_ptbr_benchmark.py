"""Golden Benchmark PT-BR Multi-Domínio — Google FLEURS PT-BR + RULER PT-BR + RAM Soak (v7.0).

Supports single-mode or side-by-side `--compare-modes` evaluation across all 100 FLEURS PT-BR
multi-speaker clips and all 36 RULER PT-BR conversational clips.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
FLEURS_MANIFEST = Path(r"C:\VoiceRuntime_Models\corpus\fleurs_ptbr\manifest.jsonl")
RULER_DIR = Path(r"C:\VoiceRuntime_Models\corpus\ruler_ptbr")
RULER_MANIFEST = RULER_DIR / "manifest.json"
OUT_REPORT = ROOT / "benchmarks" / "v6_golden_ptbr_report.json"
OUT_REPORT_V7 = ROOT / "benchmarks" / "v7_golden_100_ptbr_report.json"


def _norm_words(text: str) -> List[str]:
    s = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
    s = re.sub(r"\bpra\b", "para", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [w for w in s.split() if w]


def compute_wer_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = _norm_words(reference)
    hyp = _norm_words(hypothesis)
    n, m = len(ref), len(hyp)
    if n == 0:
        return (m, 1)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m], n


def compute_cer_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = " ".join(_norm_words(reference))
    hyp = " ".join(_norm_words(hypothesis))
    n, m = len(ref), len(hyp)
    if n == 0:
        return (m, 1)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            tmp = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[m], n


def evaluate_mode(api: str, limit: int, mode: str) -> Dict[str, Any]:
    m_start = requests.get(f"{api}/metrics", timeout=5.0).json()
    rss_start_mb = float(m_start.get("process_rss_mb", 0.0))

    fleurs_errs, fleurs_words = 0, 0
    fleurs_cerrs, fleurs_chars = 0, 0
    fleurs_rtfs: List[float] = []
    fleurs_lats: List[float] = []
    fleurs_dnsmos_ovr: List[float] = []
    fleurs_samples = 0

    if FLEURS_MANIFEST.exists():
        lines = FLEURS_MANIFEST.read_text(encoding="utf-8").splitlines()[:limit]
        for ln in lines:
            row = json.loads(ln)
            r = requests.post(
                f"{api}/transcribe/path",
                json={
                    "file_path": row["wav_path"],
                    "only_target_voice": False,
                    "persist_artifacts": False,
                    "inference_mode": mode,
                },
                timeout=90.0,
            ).json()
            e_w, n_w = compute_wer_counts(row["transcription"], r["text"])
            e_c, n_c = compute_cer_counts(row["transcription"], r["text"])
            fleurs_errs += e_w
            fleurs_words += n_w
            fleurs_cerrs += e_c
            fleurs_chars += n_c
            fleurs_rtfs.append(float(r["total_rtf"]))
            fleurs_lats.append(float(r["total_latency_ms"]))
            d_ovr = (r.get("audio_metadata") or {}).get("dnsmos_ovr")
            if d_ovr is not None:
                fleurs_dnsmos_ovr.append(float(d_ovr))
            fleurs_samples += 1

    ruler_errs, ruler_words = 0, 0
    ruler_rtfs: List[float] = []
    ruler_lats: List[float] = []
    ruler_samples = 0
    if RULER_MANIFEST.exists():
        rdata: Dict[str, Any] = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
        for _, meta in list(rdata.items())[:limit]:
            wav_p = RULER_DIR / meta["file"]
            if not wav_p.exists():
                continue
            r = requests.post(
                f"{api}/transcribe/path",
                json={
                    "file_path": str(wav_p),
                    "only_target_voice": False,
                    "persist_artifacts": False,
                    "inference_mode": mode,
                },
                timeout=60.0,
            ).json()
            e_w, n_w = compute_wer_counts(meta["ref_text"], r["text"])
            ruler_errs += e_w
            ruler_words += n_w
            ruler_rtfs.append(float(r["total_rtf"]))
            ruler_lats.append(float(r["total_latency_ms"]))
            ruler_samples += 1

    m_end = requests.get(f"{api}/metrics", timeout=5.0).json()
    rss_end_mb = float(m_end.get("process_rss_mb", 0.0))

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inference_mode": mode,
        "fleurs_ptbr": {
            "clips_evaluated": fleurs_samples,
            "total_ref_words": fleurs_words,
            "corpus_wer": round(fleurs_errs / max(1, fleurs_words), 4),
            "corpus_cer": round(fleurs_cerrs / max(1, fleurs_chars), 4),
            "median_rtf": round(float(np.median(fleurs_rtfs)), 4) if fleurs_rtfs else 0.0,
            "p50_latency_ms": round(float(np.percentile(fleurs_lats, 50)), 2) if fleurs_lats else 0.0,
            "p95_latency_ms": round(float(np.percentile(fleurs_lats, 95)), 2) if fleurs_lats else 0.0,
            "mean_dnsmos_ovr": round(float(np.mean(fleurs_dnsmos_ovr)), 3) if fleurs_dnsmos_ovr else None,
        },
        "ruler_ptbr_commands": {
            "clips_evaluated": ruler_samples,
            "total_ref_words": ruler_words,
            "corpus_wer": round(ruler_errs / max(1, ruler_words), 4),
            "median_rtf": round(float(np.median(ruler_rtfs)), 4) if ruler_rtfs else 0.0,
            "p50_latency_ms": round(float(np.percentile(ruler_lats, 50)), 2) if ruler_lats else 0.0,
        },
        "memory_soak_stability": {
            "rss_start_mb": rss_start_mb,
            "rss_end_mb": rss_end_mb,
            "rss_delta_mb": round(rss_end_mb - rss_start_mb, 1),
            "zero_copy_calls_total": m_end.get("zero_copy_calls", 0),
            "arbiter_interventions": m_end.get("arbiter_interventions", 0),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8095")
    ap.add_argument("--limit", type=int, default=100, help="Number of FLEURS + RULER clips per corpus")
    ap.add_argument("--mode", default="superhuman_dual", choices=["ultra_fast", "superhuman_dual"])
    ap.add_argument("--compare-modes", action="store_true", help="Evaluate both ultra_fast and superhuman_dual")
    args = ap.parse_args()

    api = args.api.rstrip("/")
    if args.compare_modes:
        res_fast = evaluate_mode(api, args.limit, "ultra_fast")
        res_dual = evaluate_mode(api, args.limit, "superhuman_dual")
        summary = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "ultra_fast": res_fast, "superhuman_dual": res_dual}
        OUT_REPORT_V7.parent.mkdir(parents=True, exist_ok=True)
        OUT_REPORT_V7.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    summary = evaluate_mode(api, args.limit, args.mode)
    out = OUT_REPORT_V7 if args.limit >= 100 else OUT_REPORT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
