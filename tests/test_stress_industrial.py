"""Industrial Stress Test Suite for ADAPTIVE STT ENGINE v2.0 (Live Server :8095).

Tests under real concurrent & sustained load (ZERO mocks):
1. Concurrent HTTP Burst (8 parallel requests across mixed real voice, silence, phone ring, far-field, 0dB combat, fan noise).
2. Sustained 15-second WebSocket /stream Stress (38 consecutive 400ms chunks -> P50/P95 step latency).
3. Full 30.56s Deep Cross-Architecture Stress (Whisper RX 580 Vulkan + FastConformer PT-BR + TitaNet + GTCRN + Zipformer).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy.signal as signal
import soundfile as sf
import websockets

ROOT = Path(r"F:\ADAPTIVE_STT_ENGINE")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.voice_runtime_plugin import AdaptiveSTTPluginClient


def _extract_16k_clip(wav_path: Path, start_sec: float, dur_sec: float, out_path: Path) -> Path:
    info = sf.info(str(wav_path))
    st_f = int(start_sec * info.samplerate)
    n_f = int(dur_sec * info.samplerate)
    data, sr = sf.read(str(wav_path), start=st_f, frames=n_f, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1).astype(np.float32)
    if sr != 16000:
        gcd = int(np.gcd(sr, 16000))
        data = signal.resample_poly(data, 16000 // gcd, sr // gcd).astype(np.float32)
    sf.write(str(out_path), np.clip(data, -0.99, 0.99), 16000, subtype="PCM_16")
    return out_path


def main() -> int:
    plugin = AdaptiveSTTPluginClient(base_url="http://127.0.0.1:8095", max_range_meters=3.0)
    health = plugin.health(timeout=3.0)
    assert health.get("status") == "ok", f"Servidor :8095 não saudável: {health}"

    stress_dir = ROOT / "audio_samples" / "stress"
    stress_dir.mkdir(parents=True, exist_ok=True)

    ruan_dir = Path(r"D:\Minha voz para usar nos modelos de treinamento")
    c1 = _extract_16k_clip(ruan_dir / "Gravando (7).wav", 5.0, 5.0, stress_dir / "g7_5s.wav")
    c2 = _extract_16k_clip(ruan_dir / "Gravando (8).wav", 10.0, 5.0, stress_dir / "g8_5s.wav")
    c3 = _extract_16k_clip(ruan_dir / "Gravando (9).wav", 15.0, 5.0, stress_dir / "g9_5s.wav")
    c4 = ROOT / "audio_samples" / "v2_equal_volume_combat.wav"
    c5 = ROOT / "audio_samples" / "v2_phone_ring.wav"
    c6 = ROOT / "audio_samples" / "bench_fan_noise.wav"
    c7 = ROOT / "audio_samples" / "bench_ambient_silence.wav"
    c8 = ROOT / "audio_samples" / "v2_far_4m.wav"

    # ---------------- STAGE 1: 8x CONCURRENT HTTP BURST ----------------
    print("[STRESS 1] Disparando rajada concorrente de 8 requisições paralelas na porta 8095...")
    jobs = [
        ("g7_real", c1, False, "tag_passive"),
        ("g8_real", c2, False, "tag_passive"),
        ("g9_real", c3, False, "tag_passive"),
        ("combat_0db", c4, True, "tag_passive"),
        ("phone_ring", c5, False, "tag_passive"),
        ("fan_noise", c6, True, "tag_passive"),
        ("silence", c7, False, "tag_passive"),
        ("far_4m_discard", c8, False, "discard"),
    ]

    def run_job(job: tuple[str, Path, bool, str]) -> Dict[str, Any]:
        name, path, deep, zpol = job
        t0 = time.perf_counter()
        c = AdaptiveSTTPluginClient(base_url="http://127.0.0.1:8095", max_range_meters=1.0 if zpol == "discard" else 3.0, out_of_zone_policy=zpol)
        res = c.transcribe_file(path, force_deep=deep, timeout=120.0)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "job": name,
            "wall_ms": wall_ms,
            "rtf": res["total_rtf"],
            "decision": res["final_decision"],
            "text": res["text"],
            "confidence": res["overall_confidence"],
            "sound_events": [e["category"] for e in res["sound_events"][:2]],
        }

    t_burst0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        burst_results = list(pool.map(run_job, jobs))
    burst_wall_ms = round((time.perf_counter() - t_burst0) * 1000.0, 2)

    for br in burst_results:
        print(f"  -> [{br['job']}] wall={br['wall_ms']}ms | rtf={br['rtf']} | dec={br['decision']} | text='{br['text'][:65]}'")

    by_job = {r["job"]: r for r in burst_results}
    assert by_job["silence"]["text"] == "" and by_job["silence"]["decision"] == "reject_non_speech"
    assert by_job["phone_ring"]["text"] == "" and "phone_ring" in by_job["phone_ring"]["sound_events"]
    assert by_job["far_4m_discard"]["decision"] == "out_of_zone_filtered"
    assert "português do brasil" not in by_job["combat_0db"]["text"].lower()
    assert len(by_job["g7_real"]["text"]) > 10 and len(by_job["g8_real"]["text"]) > 10

    # ---------------- STAGE 2: SUSTAINED 15s WEBSOCKET /STREAM STRESS ----------------
    print("[STRESS 2] Estresse contínuo de 15s em WebSocket /stream (chunks de 400ms)...")
    clip_15s = _extract_16k_clip(ruan_dir / "Gravando (7).wav", 25.0, 15.0, stress_dir / "g7_15s.wav")
    samples_15s, _ = sf.read(str(clip_15s), dtype="float32")
    pcm16 = (np.clip(samples_15s, -0.99, 0.99) * 32767.0).astype(np.int16)
    chunk_len = int(16000 * 0.40)
    chunks = [pcm16[i : i + chunk_len].tobytes() for i in range(0, len(pcm16), chunk_len)]

    async def stress_ws() -> Dict[str, Any]:
        step_latencies: List[float] = []
        partials = 0
        finals: List[str] = []
        async with websockets.connect(plugin.ws_url, max_size=8 * 1024 * 1024) as ws:
            for idx, ch in enumerate(chunks):
                t0 = time.perf_counter()
                await ws.send(ch)
                if idx >= 1:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        dt = (time.perf_counter() - t0) * 1000.0
                        msg = json.loads(raw)
                        if msg.get("type") == "partial_stable":
                            step_latencies.append(dt)
                            partials += 1
                        elif msg.get("type") == "final":
                            finals.append(msg.get("result", {}).get("text", ""))
                    except asyncio.TimeoutError:
                        pass
            await ws.send("commit")
            try:
                raw_f = await asyncio.wait_for(ws.recv(), timeout=45.0)
                mf = json.loads(raw_f)
                if mf.get("type") == "partial_stable":
                    raw_f = await asyncio.wait_for(ws.recv(), timeout=45.0)
                    mf = json.loads(raw_f)
                if mf.get("type") == "final":
                    finals.append(mf.get("result", {}).get("text", ""))
            except asyncio.TimeoutError:
                pass
            await ws.send("close")
        return {
            "chunks_sent": len(chunks),
            "partials_received": partials,
            "step_p50_ms": round(float(np.median(step_latencies)), 2) if step_latencies else 0.0,
            "step_p95_ms": round(float(np.percentile(step_latencies, 95)), 2) if step_latencies else 0.0,
            "final_transcripts": finals,
        }

    ws_stats = asyncio.run(stress_ws())
    print(
        f"  -> [WS 15s]: chunks={ws_stats['chunks_sent']} | partials={ws_stats['partials_received']} | "
        f"P50={ws_stats['step_p50_ms']}ms | P95={ws_stats['step_p95_ms']}ms"
    )
    assert ws_stats["partials_received"] >= 10
    assert ws_stats["step_p50_ms"] < 250.0
    assert any(len(t) > 15 for t in ws_stats["final_transcripts"])

    # ---------------- STAGE 3: SUSTAINED 30.56s FULL DEEP CONSENSUS ----------------
    print("[STRESS 3] Carga sustentada de 30.56s completo em modo profundo (--deep)...")
    t_30 = time.perf_counter()
    res_30 = plugin.transcribe_file(ruan_dir / "minha voz 30 segundos menos de 10 mb.wav", force_deep=True, timeout=120.0)
    wall_30_ms = round((time.perf_counter() - t_30) * 1000.0, 2)
    print(f"  -> [30.56s DEEP]: wall={wall_30_ms}ms | rtf={res_30['total_rtf']} | conf={res_30['overall_confidence']}")
    assert res_30["total_rtf"] < 1.0, f"RTF acima do tempo real em 30.56s: {res_30['total_rtf']}"

    # Verify server stays responsive after full stress and collect admission gate telemetry
    post_health = plugin.health(timeout=3.0)
    assert post_health["status"] == "ok"
    import urllib.request as _ur
    with _ur.urlopen(f"{plugin.base_url}/metrics", timeout=3.0) as mr:
        server_metrics = json.loads(mr.read().decode("utf-8"))

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stage1_burst_8x_wall_ms": burst_wall_ms,
        "stage1_jobs": burst_results,
        "stage2_ws_15s_stream": ws_stats,
        "stage3_sustained_30s_deep": {
            "wall_ms": wall_30_ms,
            "rtf": res_30["total_rtf"],
            "confidence": res_30["overall_confidence"],
            "text": res_30["text"],
        },
        "server_metrics": server_metrics,
        "post_stress_health": post_health["status"],
    }
    out_rep = ROOT / "benchmarks" / "stress_test_report.json"
    out_rep.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[STRESS TEST CONCLUÍDO]: 0 falhas sob rajada 8x, streaming 15s e carga 30s!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
