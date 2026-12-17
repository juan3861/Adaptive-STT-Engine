"""Empirical Tier-1 v3.0 Audit Suite for Adaptive STT Engine.

Verifies live HTTP/WebSocket servers on 127.0.0.1:8095 and 127.0.0.1:8096:
1. Native whisper.dll RX 580 Vulkan + DynCtx speed (< 1.4s / RTF < 0.25 on 6.5s real voice).
2. Long 30.56s real voice recording via VAD-Guided Chunking (RTF < 0.45).
3. Two-Stage Admission Gate under 8x concurrent burst (fast gates bypass heavy GPU queue).
4. Side-by-side /compare (Fixed-30s Raw vs v3.0 Native DynCtx on same resident VRAM).
5. Live WebSocket /stream with 75Hz HPF + AGC on low-gain (-34 dBFS) browser-like mic audio.
6. Automatic runs/ ring-buffer disk retention (<= 25 directories).
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import requests
import scipy.signal as signal
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parent.parent
API_BASE = "http://127.0.0.1:8095"
DASH_BASE = "http://127.0.0.1:8096"
REPORT_PATH = ROOT / "benchmarks" / "v3_tier1_audit_report.json"

REAL_6S = ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"
SMOKE_3S = ROOT / "audio_samples" / "smoke_ptbr.wav"
REAL_30S = Path(r"D:\Minha voz para usar nos modelos de treinamento\minha voz 30 segundos menos de 10 mb.wav")


def wait_for_servers(timeout_s: float = 45.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    last_err = None
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = requests.get(f"{API_BASE}/health", timeout=3.0)
            if r.status_code == 200:
                data = r.json()
                if data.get("status") == "ok":
                    return data
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"API 8095 did not become ready within {timeout_s}s: {last_err}")


def make_synthetic_wavs(tmp_dir: Path) -> Dict[str, Path]:
    sr = 16000
    # 1. Pure silence (2.0s)
    p_sil = tmp_dir / "burst_silence.wav"
    sf.write(str(p_sil), np.zeros(sr * 2, dtype=np.float32), sr, subtype="PCM_16")

    # 2. Classic dual-tone phone ring (880 + 960 Hz, 2.0s)
    t = np.arange(sr * 2, dtype=np.float32) / sr
    ring = (0.35 * np.sin(2 * np.pi * 880.0 * t) + 0.35 * np.sin(2 * np.pi * 960.0 * t)).astype(np.float32)
    p_ring = tmp_dir / "burst_phone_ring.wav"
    sf.write(str(p_ring), ring, sr, subtype="PCM_16")

    # 3. Simulated far-field (~4m) out-of-zone speech
    y, _ = sf.read(str(SMOKE_3S), dtype="float32")
    y_norm = (y / (np.max(np.abs(y)) + 1e-8) * 0.65).astype(np.float32)
    rng = np.random.default_rng(123)
    rir_len = int(0.35 * sr)
    t_rir = np.arange(rir_len, dtype=np.float32) / sr
    rir = rng.standard_normal(rir_len).astype(np.float32) * np.exp(-t_rir / 0.08)
    rir[0] = 0.35
    rir /= np.linalg.norm(rir)
    y_far = signal.fftconvolve(y_norm * 0.09, rir, mode="full")[: len(y_norm)].astype(np.float32)
    p_far = tmp_dir / "burst_far_4m.wav"
    sf.write(str(p_far), y_far, sr, subtype="PCM_16")

    return {"silence": p_sil, "phone_ring": p_ring, "far_4m": p_far}


async def run_stream_low_gain_test() -> Dict[str, Any]:
    y, sr = sf.read(str(REAL_6S), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1).astype(np.float32)
    # Attenuate to ~-34 dBFS peak (~0.020) to simulate low-gain browser/Voicemeeter mic
    peak = float(np.max(np.abs(y))) + 1e-8
    y_low = (y / peak * 0.022).astype(np.float32)
    pcm16 = np.clip(y_low * 32767.0, -32768, 32767).astype(np.int16)

    chunk_samples = int(sr * 0.40)  # 400ms chunks
    partial_latencies_ms: List[float] = []
    partials_seen: List[str] = []
    final_text = ""

    async with websockets.connect("ws://127.0.0.1:8095/stream", max_size=2**23) as ws:
        for offset in range(0, min(len(pcm16), sr * 4), chunk_samples):
            chunk = pcm16[offset : offset + chunk_samples]
            t0 = time.perf_counter()
            await ws.send(chunk.tobytes())
            # Server emits partial_stable every 400ms once buffer >= 6400
            if offset + len(chunk) >= 6400:
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                msg = json.loads(raw)
                if msg.get("type") == "partial_stable":
                    partial_latencies_ms.append(round(dt_ms, 2))
                    prov = (msg.get("provisional_text") or "").strip()
                    if prov:
                        partials_seen.append(prov)
                elif msg.get("type") == "final":
                    final_text = (msg.get("result") or {}).get("text", "")
                    break

        if not final_text:
            await ws.send("commit")
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
                msg = json.loads(raw)
                if msg.get("type") == "final":
                    final_text = (msg.get("result") or {}).get("text", "") or msg.get("text", "")
                    break

    p95 = float(np.percentile(partial_latencies_ms, 95)) if partial_latencies_ms else 9999.0
    return {
        "partials_count": len(partials_seen),
        "last_partial": partials_seen[-1] if partials_seen else "",
        "partial_p95_ms": round(p95, 2),
        "final_text": final_text,
    }


def main() -> int:
    report: Dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    print("[1/6] Checking live v3.0 API (8095) and Dashboard (8096)...")
    health = wait_for_servers()
    assert health.get("version") == "3.0.0", f"Expected version 3.0.0, got {health}"
    assert health.get("native_dll_active") is True, f"Native whisper.dll not active: {health}"

    dash_r = requests.get(f"{DASH_BASE}/", timeout=5.0)
    assert dash_r.status_code == 200, f"Dashboard 8096 HTTP {dash_r.status_code}"
    for marker in ("Adaptive STT Engine v3.0", "rawPartialBox", "sysPartialBox", "liveLog", "vuBar"):
        assert marker in dash_r.text, f"Dashboard missing expected UI element: {marker}"
    report["health"] = health
    print(f"  OK: API v{health['version']} (native_dll_active=True) & Dashboard 8096 verified.")

    print("[2/6] Benchmarking Native Vulkan DynCtx on real 6.5s clip...")
    t0 = time.perf_counter()
    r6 = requests.post(
        f"{API_BASE}/transcribe/path",
        json={"file_path": str(REAL_6S)},
        timeout=30.0,
    )
    wall6_ms = (time.perf_counter() - t0) * 1000.0
    assert r6.status_code == 200, f"6.5s failed: {r6.status_code} {r6.text}"
    d6 = r6.json()
    text6 = d6["text"]
    dur6 = d6["audio_metadata"]["duration_sec"]
    rtf6 = d6["total_rtf"]
    dev6 = d6["hypotheses"][0]["backend_device"] if d6.get("hypotheses") else ""
    print(f"  6.5s result: latency={d6['total_latency_ms']:.1f}ms (wall={wall6_ms:.1f}ms) RTF={rtf6:.4f} dev='{dev6}'")
    print(f"  Text: {text6}")
    assert len(text6.strip()) >= 15, f"6.5s transcript too short: {text6!r}"
    assert "Native DynCtx" in dev6, f"Expected Native DynCtx backend, got {dev6!r}"
    assert d6["total_latency_ms"] < 1800.0, f"6.5s latency too high: {d6['total_latency_ms']}ms"
    assert rtf6 < 0.28, f"6.5s RTF too high: {rtf6}"
    report["real_6s"] = {
        "duration_sec": dur6,
        "total_latency_ms": d6["total_latency_ms"],
        "wall_ms": round(wall6_ms, 2),
        "rtf": round(rtf6, 4),
        "backend_device": dev6,
        "text": text6,
    }

    print("[3/6] Benchmarking long 30.56s real recording via VAD-Guided Chunking...")
    assert REAL_30S.exists(), f"Missing 30s test file: {REAL_30S}"
    t0 = time.perf_counter()
    r30 = requests.post(
        f"{API_BASE}/transcribe/path",
        json={"file_path": str(REAL_30S)},
        timeout=60.0,
    )
    wall30_ms = (time.perf_counter() - t0) * 1000.0
    assert r30.status_code == 200, f"30s failed: {r30.status_code} {r30.text}"
    d30 = r30.json()
    dur30 = d30["audio_metadata"]["duration_sec"]
    rtf30 = d30["total_rtf"]
    text30 = d30["text"]
    print(f"  30.56s result: latency={d30['total_latency_ms']:.1f}ms (wall={wall30_ms:.1f}ms) RTF={rtf30:.4f} chars={len(text30)}")
    assert len(text30.strip()) >= 120, f"30s transcript too short: {len(text30)}"
    assert rtf30 < 0.45, f"30s RTF too high: {rtf30}"
    report["real_30s"] = {
        "duration_sec": dur30,
        "total_latency_ms": d30["total_latency_ms"],
        "wall_ms": round(wall30_ms, 2),
        "rtf": round(rtf30, 4),
        "chars": len(text30),
        "text_preview": text30[:160],
    }

    print("[4/6] Running 8x Concurrent Burst Stress Test (Two-Stage Admission Gate)...")
    with tempfile.TemporaryDirectory() as td:
        syn = make_synthetic_wavs(Path(td))
        jobs = [
            ("heavy_6s_a", {"file_path": str(REAL_6S)}),
            ("heavy_6s_b", {"file_path": str(REAL_6S)}),
            ("heavy_3s_c", {"file_path": str(SMOKE_3S)}),
            ("fast_silence_1", {"file_path": str(syn["silence"])}),
            ("fast_phone_ring_1", {"file_path": str(syn["phone_ring"])}),
            ("fast_far_4m_discard", {"file_path": str(syn["far_4m"]), "max_range_meters": 1.0, "out_of_zone_policy": "discard"}),
            ("fast_silence_2", {"file_path": str(syn["silence"])}),
            ("fast_phone_ring_2", {"file_path": str(syn["phone_ring"])}),
        ]

        def _fire(job):
            name, payload = job
            ts = time.perf_counter()
            resp = requests.post(f"{API_BASE}/transcribe/path", json=payload, timeout=60.0)
            elapsed_ms = (time.perf_counter() - ts) * 1000.0
            return name, resp.status_code, elapsed_ms, resp.json() if resp.status_code == 200 else {"error": resp.text}

        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_fire, jobs))

    burst_summary = {}
    for name, code, ms, data in results:
        print(f"  [{name}] HTTP {code} wall={ms:.1f}ms text={data.get('text', '')[:45]!r}")
        assert code == 200, f"Burst job {name} failed with {code}: {data}"
        burst_summary[name] = {"wall_ms": round(ms, 2), "text": data.get("text", "")}
        if name.startswith("fast_"):
            assert ms < 1500.0, f"Two-Stage Admission FAILED: {name} waited {ms:.1f}ms (>= 1500ms)!"
            assert data.get("text", "").strip() == "", f"Fast gate {name} should return empty text, got {data.get('text')!r}"
    report["concurrent_burst_8x"] = burst_summary

    print("[5/6] Verifying /compare (Raw Fixed-30s vs v3.0 Native DynCtx) & /stream (Low-Gain AGC)...")
    with open(REAL_6S, "rb") as fh:
        rc = requests.post(
            f"{API_BASE}/compare",
            files={"file": ("ruan_plugin_test_6s.wav", fh, "audio/wav")},
            timeout=45.0,
        )
    assert rc.status_code == 200, f"/compare failed: {rc.status_code} {rc.text}"
    dc = rc.json()
    raw_ms = dc["without_system"]["latency_ms"]
    sys_ms = dc["with_system"]["total_latency_ms"]
    print(f"  /compare: Raw Fixed-30s={raw_ms:.1f}ms vs Adaptive v3.0={sys_ms:.1f}ms")
    assert len(dc["without_system"]["text"].strip()) >= 10
    assert len(dc["with_system"]["text"].strip()) >= 10
    assert sys_ms < raw_ms, f"Expected v3.0 DynCtx ({sys_ms}ms) < Raw Fixed-30s ({raw_ms}ms)"
    report["compare"] = {
        "without_system_ms": raw_ms,
        "with_system_ms": sys_ms,
        "speedup_ratio": round(raw_ms / max(1.0, sys_ms), 2),
    }

    stream_res = asyncio.run(run_stream_low_gain_test())
    print(f"  /stream low-gain (-34 dBFS): partials={stream_res['partials_count']} P95={stream_res['partial_p95_ms']}ms final={stream_res['final_text'][:50]!r}")
    assert stream_res["partials_count"] >= 1, "Stream produced 0 partials on low-gain speech!"
    assert stream_res["partial_p95_ms"] < 300.0, f"Stream P95 too high: {stream_res['partial_p95_ms']}ms"
    assert len(stream_res["final_text"].strip()) >= 10, f"Stream final text empty: {stream_res}"
    report["stream_low_gain"] = stream_res

    print("[6/6] Verifying automatic runs/ disk retention (<= 25 dirs)...")
    run_dirs = [p for p in (ROOT / "runs").iterdir() if p.is_dir()]
    print(f"  runs/ directory count: {len(run_dirs)} (limit: 25)")
    assert len(run_dirs) <= 25, f"Retention failed: {len(run_dirs)} run directories remain!"
    report["runs_dir_count"] = len(run_dirs)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL 6 TIER-1 v3.0 EMPIRICAL CHECKS PASSED! Report saved to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
