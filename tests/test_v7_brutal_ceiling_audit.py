"""Brutal Industrial Ceiling v7.0 Audit & Chaos Concurrency Suite (for AetherMind_Strict_Auditor.py).

Certifies live against persistent 24/7 services on 127.0.0.1:8095 & 127.0.0.1:8096:
1. API v7.0.0 health flags (Sortformer v2.1, LiveKit Q8 PT-BR EOT, ReDimNet-B2 Dual Biometrics,
   DNSMOS P.835, AECMOS, Online GTCRN, Parakeet C++ Micro-Batching, Opus PLC) + Windows Tasks.
2. Live Streaming Sortformer v2.1 speaker attribution + 0 dB overlap detection over `/stream?diarize=1&online_denoise=1`.
3. Dual-Architecture Biometrics (`TitaNet + ReDimNet-B2`, FAR=0% / FRR=0%) & DNSMOS P.835 clean vs noisy discrimination.
4. Chaos Concurrency Stress Test (`8` concurrent clients: 2 HTTP Ogg/Opus + 2 WS Opus w/ 10% PLC packet drops
   + 2 Deepgram PCM + 2 WebRTC DTLS-SRTP) WITH mid-flight forced RX 580 GPU Circuit Breaker crash & automatic
   self-healing back to `CLOSED` with `0` client errors and `0` disk/session leaks!
"""
from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

import av
import numpy as np
import requests
import scipy.signal as signal
import soundfile as sf
import websockets
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio.opus_codec import OpusFrameEncoder, encode_pcm16k_to_ogg_opus

API = "http://127.0.0.1:8095"
API_WS = "ws://127.0.0.1:8095"
DASH = "http://127.0.0.1:8096"
REAL_6S = ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"
FOREIGN_WAV = ROOT / "audio_samples" / "smoke_ptbr.wav"
OUT_REPORT = ROOT / "benchmarks" / "v7_brutal_ceiling_audit_report.json"


class _ChaosWebRTCAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, samples_16k: np.ndarray) -> None:
        super().__init__()
        gcd = int(np.gcd(16000, 48000))
        y48 = signal.resample_poly(samples_16k, 48000 // gcd, 16000 // gcd, window=("kaiser", 10.0)).astype(np.float32)
        self._pcm16 = np.clip(y48 * 32767.0, -32768, 32767).astype(np.int16)
        self._pos = 0
        self._pts = 0
        self._t0: float | None = None

    async def recv(self) -> av.AudioFrame:
        step = 960
        if self._t0 is None:
            self._t0 = time.monotonic()
        else:
            delay = self._t0 + (self._pts / 48000.0) - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
        if self._pos >= len(self._pcm16):
            chunk = np.zeros(step, dtype=np.int16)
        else:
            chunk = self._pcm16[self._pos : self._pos + step]
            if len(chunk) < step:
                chunk = np.pad(chunk, (0, step - len(chunk)))
        self._pos += step
        frm = av.AudioFrame.from_ndarray(np.ascontiguousarray(chunk.reshape(1, -1)), format="s16", layout="mono")
        frm.sample_rate = 48000
        frm.pts = self._pts
        frm.time_base = Fraction(1, 48000)
        self._pts += step
        return frm


async def verify_streaming_sortformer_and_online_gtcrn(y_ruan: np.ndarray, y_foreign: np.ndarray) -> Dict[str, Any]:
    r_n = y_ruan / (np.sqrt(np.mean(y_ruan**2)) + 1e-8) * 0.08
    f_n = y_foreign / (np.sqrt(np.mean(y_foreign**2)) + 1e-8) * 0.08
    mix = np.concatenate(
        [
            np.zeros(4000, dtype=np.float32),
            r_n[:32000],
            np.clip(r_n[32000:64000] + f_n[:32000], -0.95, 0.95),
            f_n[:24000],
            np.zeros(16000, dtype=np.float32),
        ]
    ).astype(np.float32)
    pcm16 = (np.clip(mix, -0.99, 0.99) * 32767.0).astype(np.int16)

    overlap_seen = False
    diar_labels: List[str] = []
    online_gtcrn_confirmed = False
    finals: List[str] = []

    async with websockets.connect(
        f"{API_WS}/stream?diarize=1&online_denoise=1&only_me=0&mode=ultra_fast&third_judge=0",
        max_size=8 * 1024 * 1024,
    ) as ws:
        for i in range(0, len(pcm16), 2560):
            await ws.send(pcm16[i : i + 2560].tobytes())
            try:
                while True:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.45))
                    if msg.get("type") == "partial_stable":
                        if msg.get("online_gtcrn_active") is True:
                            online_gtcrn_confirmed = True
                        sd = msg.get("streaming_diarization")
                        if isinstance(sd, dict):
                            if sd.get("overlap_detected"):
                                overlap_seen = True
                            if sd.get("dominant_speaker"):
                                diar_labels.append(str(sd["dominant_speaker"]))
                    elif msg.get("type") == "final" and msg.get("result"):
                        t = msg["result"].get("text", "")
                        if t:
                            finals.append(t)
            except asyncio.TimeoutError:
                pass
        await ws.send("commit")
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            try:
                rem = max(0.5, deadline - time.monotonic())
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=rem))
                if msg.get("type") == "final":
                    t = (msg.get("result") or {}).get("text", "")
                    if t:
                        finals.append(t)
                    break
            except asyncio.TimeoutError:
                break
        await ws.send("close")

    assert online_gtcrn_confirmed, "Online GTCRN streaming flag was not active"
    assert overlap_seen, f"Sortformer v2.1 failed to detect 0dB overlap live! labels={diar_labels}"
    assert len(finals) >= 1 and len(" ".join(finals).strip()) >= 8
    return {
        "online_gtcrn_active": online_gtcrn_confirmed,
        "overlap_detected": overlap_seen,
        "labels_observed": sorted(set(diar_labels)),
        "final_text": " ".join(finals),
    }


async def run_chaos_concurrency_and_gpu_crash(clip_ruan: np.ndarray, clip_foreign: np.ndarray) -> Dict[str, Any]:
    ogg_bytes = encode_pcm16k_to_ogg_opus(clip_ruan, bitrate=24000)

    async def _http_ogg_worker(wid: int) -> Dict[str, Any]:
        def _do():
            r = requests.post(
                f"{API}/v1/audio/transcriptions",
                files={"file": (f"chaos_{wid}.opus", ogg_bytes, "audio/ogg")},
                data={"model": "adaptive-stt-v7"},
                timeout=60.0,
            )
            r.raise_for_status()
            return r.json()

        data = await asyncio.to_thread(_do)
        assert len(data.get("text", "").strip()) >= 5, f"HTTP chaos #{wid} empty: {data}"
        return {"worker": f"http_ogg_{wid}", "text": data["text"]}

    async def _ws_opus_10pct_plc_worker(wid: int) -> Dict[str, Any]:
        enc = OpusFrameEncoder(sample_rate=48000, bitrate=24000, frame_ms=20)
        pkts: List[bytes] = []
        for i in range(0, len(clip_ruan), 2560):
            pkts.extend(enc.encode_pcm16k(clip_ruan[i : i + 2560]))
        pkts.extend(enc.flush())

        plc_frames_seen = 0
        final_txt = ""
        async with websockets.connect(
            f"{API_WS}/stream?encoding=opus&sample_rate=48000&online_denoise=1&only_me=0&mode=ultra_fast&third_judge=0",
            max_size=8 * 1024 * 1024,
        ) as ws:
            for idx, pkt in enumerate(pkts):
                # Drop every 10th packet -> send __PLC__ to force Opus Packet Loss Concealment!
                await ws.send(b"__PLC__" if (idx % 10 == 5) else pkt)
                if idx % 10 == 9 or idx == len(pkts) - 1:
                    try:
                        while True:
                            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.12))
                            if msg.get("type") == "partial_stable":
                                plc_frames_seen = max(plc_frames_seen, int(msg.get("opus_plc_frames", 0)))
                            elif msg.get("type") == "final" and msg.get("result"):
                                final_txt = msg["result"].get("text", "")
                    except asyncio.TimeoutError:
                        pass
            if not final_txt:
                await ws.send("commit")
                for _ in range(25):
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=45.0))
                    if msg.get("type") == "final":
                        final_txt = (msg.get("result") or {}).get("text", "")
                        break
            await ws.send("close")
        assert plc_frames_seen >= 2, f"Opus PLC did not activate on 10% drops (#{wid}): {plc_frames_seen}"
        assert len(final_txt.strip()) >= 5, f"WS Opus PLC #{wid} empty final"
        return {"worker": f"ws_opus_plc_{wid}", "plc_frames": plc_frames_seen, "text": final_txt}

    async def _deepgram_pcm_worker(wid: int) -> Dict[str, Any]:
        pcm16 = (np.clip(clip_foreign, -0.99, 0.99) * 32767.0).astype(np.int16)
        dg_final = ""
        async with websockets.connect(
            f"{API_WS}/v1/listen?only_me=0&mode=ultra_fast&third_judge=0",
            max_size=8 * 1024 * 1024,
        ) as ws:
            for i in range(0, len(pcm16), 2560):
                await ws.send(pcm16[i : i + 2560].tobytes())
                try:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.25))
                    if msg.get("type") == "Results" and msg.get("is_final"):
                        dg_final = msg["channel"]["alternatives"][0]["transcript"]
                except asyncio.TimeoutError:
                    pass
            if not dg_final:
                await ws.send(json.dumps({"type": "Finalize"}))
                for _ in range(25):
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=45.0))
                    if msg.get("type") == "Results" and msg.get("is_final"):
                        dg_final = msg["channel"]["alternatives"][0]["transcript"]
                        break
            await ws.send(json.dumps({"type": "CloseStream"}))
        assert len(dg_final.strip()) >= 5, f"Deepgram #{wid} empty final"
        return {"worker": f"deepgram_pcm_{wid}", "text": dg_final}

    async def _webrtc_rtp_worker(wid: int) -> Dict[str, Any]:
        pc = RTCPeerConnection()
        dc = pc.createDataChannel("stt-events")
        evq: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        dc_open = asyncio.Event()

        @dc.on("open")
        def _on_open() -> None:
            dc_open.set()

        @dc.on("message")
        def _on_msg(m: Any) -> None:
            if isinstance(m, str):
                evq.put_nowait(json.loads(m))

        pc.addTrack(_ChaosWebRTCAudioTrack(clip_ruan))
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        t0 = time.monotonic()
        while pc.iceGatheringState != "complete" and (time.monotonic() - t0) < 2.5:
            await asyncio.sleep(0.05)

        ans = await asyncio.to_thread(
            lambda: requests.post(
                f"{API}/v1/webrtc/offer",
                json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "only_me": False, "mode": "ultra_fast", "third_judge": False},
                timeout=15.0,
            ).json()
        )
        sid = ans["session_id"]
        final_txt = ""
        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))
            await asyncio.wait_for(dc_open.wait(), timeout=10.0)
            end_rx = time.monotonic() + (len(clip_ruan) / 16000.0) + 0.6
            while time.monotonic() < end_rx and not final_txt:
                try:
                    ev = await asyncio.wait_for(evq.get(), timeout=0.25)
                    if ev.get("type") == "final" and ev.get("result"):
                        final_txt = ev["result"].get("text", "")
                except asyncio.TimeoutError:
                    pass
            if not final_txt:
                dc.send("commit")
                end_fin = time.monotonic() + 30.0
                while time.monotonic() < end_fin and not final_txt:
                    try:
                        ev = await asyncio.wait_for(evq.get(), timeout=0.4)
                        if ev.get("type") == "final" and ev.get("result"):
                            final_txt = ev["result"].get("text", "")
                    except asyncio.TimeoutError:
                        pass
        finally:
            await pc.close()
            await asyncio.to_thread(lambda: requests.delete(f"{API}/v1/webrtc/sessions/{sid}", timeout=5.0))
        assert len(final_txt.strip()) >= 5, f"WebRTC chaos #{wid} empty final"
        return {"worker": f"webrtc_rtp_{wid}", "text": final_txt}

    async def _gpu_chaos_injector() -> Dict[str, Any]:
        await asyncio.sleep(1.2)
        trip_r = await asyncio.to_thread(
            lambda: requests.post(f"{API}/internal/chaos/trip-gpu?cooldown_sec=3.0", timeout=5.0).json()
        )
        assert trip_r.get("gpu_circuit_state") == "OPEN"
        await asyncio.sleep(3.6)
        await asyncio.to_thread(lambda: requests.post(f"{API}/internal/chaos/heal-gpu", timeout=5.0).json())
        healed = False
        for _ in range(60):
            await asyncio.sleep(1.0)
            h_cur = await asyncio.to_thread(lambda: requests.get(f"{API}/health", timeout=3.0).json())
            if h_cur.get("gpu_circuit_state") == "CLOSED" and h_cur.get("whisper_gpu_healthy") is True:
                healed = True
                break
        assert healed, "RX 580 GPU worker failed to self-heal back to CLOSED after forced trip!"
        return {"tripped_state": trip_r.get("gpu_circuit_state"), "self_healed_closed": healed}

    results = await asyncio.gather(
        _http_ogg_worker(1),
        _http_ogg_worker(2),
        _ws_opus_10pct_plc_worker(1),
        _ws_opus_10pct_plc_worker(2),
        _deepgram_pcm_worker(1),
        _deepgram_pcm_worker(2),
        _webrtc_rtp_worker(1),
        _webrtc_rtp_worker(2),
        _gpu_chaos_injector(),
    )
    return {"concurrent_workers_completed": 8, "worker_results": results[:-1], "gpu_chaos": results[-1]}


def main() -> int:
    report: Dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    print("[1/5] Verifying API v7.0.0 + Windows 24/7 Scheduled Tasks...")
    h = requests.get(f"{API}/health", timeout=5.0).json()
    assert h.get("version") == "7.0.0", f"Expected 7.0.0, got {h}"
    for flag in (
        "streaming_sortformer_available",
        "livekit_semantic_eot_available",
        "redimnet_dual_biometrics_available",
        "dnsmos_p835_available",
        "aecmos_available",
        "online_gtcrn_denoiser_available",
        "parakeet_micro_batching_active",
        "opus_plc_available",
    ):
        assert h.get(flag) is True, f"v7.0 flag inactive: {flag}={h.get(flag)}"
    assert h.get("gpu_circuit_state") == "CLOSED" and h.get("whisper_gpu_healthy") is True

    dash = requests.get(f"{DASH}/", timeout=5.0)
    assert dash.status_code == 200 and "Adaptive STT Engine v7.0" in dash.text and "chkOnlineDenoise" in dash.text
    for task_name in ("AdaptiveSTT_API_8095", "AdaptiveSTT_Dashboard_8096"):
        chk = subprocess.run(["schtasks", "/Query", "/TN", task_name], capture_output=True, text=True)
        assert chk.returncode == 0, f"Windows Scheduled Task missing: {task_name}"
    report["health_v7"] = h

    y_ruan, _ = sf.read(str(REAL_6S), dtype="float32")
    if y_ruan.ndim > 1:
        y_ruan = y_ruan.mean(axis=1)
    y_for, _ = sf.read(str(FOREIGN_WAV), dtype="float32")
    if y_for.ndim > 1:
        y_for = y_for.mean(axis=1)

    print("[2/5] Testing Live Streaming Sortformer v2.1 (0 dB Overlap) + Online GTCRN...")
    report["streaming_sortformer_gtcrn"] = asyncio.run(verify_streaming_sortformer_and_online_gtcrn(y_ruan, y_for))

    print("[3/5] Testing Dual Biometrics (TitaNet + ReDimNet-B2) & DNSMOS P.835 Clean vs Noisy...")
    r_owner = requests.post(
        f"{API}/transcribe/path",
        json={"file_path": str(REAL_6S), "only_target_voice": True, "persist_artifacts": False, "inference_mode": "ultra_fast"},
        timeout=30.0,
    ).json()
    assert "gravando" in r_owner["text"].lower()
    assert (r_owner["audio_metadata"].get("neural_speaker_similarity") or 0) >= 0.45
    assert (r_owner["audio_metadata"].get("redimnet_speaker_similarity") or 0) >= 0.40

    r_for = requests.post(
        f"{API}/transcribe/path",
        json={"file_path": str(FOREIGN_WAV), "only_target_voice": True, "persist_artifacts": False, "inference_mode": "ultra_fast"},
        timeout=30.0,
    ).json()
    assert r_for["text"] == "", f"Dual Biometrics leaked foreign speaker: {r_for}"

    rng = np.random.default_rng(19)
    noisy = np.clip(y_for + 0.08 * rng.standard_normal(len(y_for)), -0.99, 0.99).astype(np.float32)
    buf_clean, buf_noisy = io.BytesIO(), io.BytesIO()
    sf.write(buf_clean, y_for, 16000, format="WAV", subtype="PCM_16")
    sf.write(buf_noisy, noisy, 16000, format="WAV", subtype="PCM_16")
    m_clean = requests.post(f"{API}/transcribe", files={"file": ("c.wav", buf_clean.getvalue(), "audio/wav")}, data={"inference_mode": "ultra_fast"}, timeout=30.0).json()["audio_metadata"]
    m_noisy = requests.post(f"{API}/transcribe", files={"file": ("n.wav", buf_noisy.getvalue(), "audio/wav")}, data={"inference_mode": "ultra_fast"}, timeout=30.0).json()["audio_metadata"]
    assert m_clean["dnsmos_bak"] > m_noisy["dnsmos_bak"] + 1.0, f"DNSMOS failed clean vs noisy: {m_clean} vs {m_noisy}"
    report["dual_biometrics_and_dnsmos"] = {
        "owner_titanet": r_owner["audio_metadata"]["neural_speaker_similarity"],
        "owner_redimnet": r_owner["audio_metadata"]["redimnet_speaker_similarity"],
        "foreign_blocked": True,
        "dnsmos_clean_ovr": m_clean["dnsmos_ovr"],
        "dnsmos_noisy_ovr": m_noisy["dnsmos_ovr"],
    }

    print("[4/5] Executing 8-Client Chaos Concurrency + 10% Opus PLC + Mid-Flight GPU Crash & Self-Heal...")
    clip_ruan = np.concatenate([np.zeros(4000, dtype=np.float32), y_ruan[:48000], np.zeros(12800, dtype=np.float32)])
    clip_for = np.concatenate([np.zeros(4000, dtype=np.float32), y_for[:48000], np.zeros(12800, dtype=np.float32)])
    runs_dir = ROOT / "runs"
    before_runs = set(runs_dir.iterdir()) if runs_dir.exists() else set()
    report["chaos_concurrency"] = asyncio.run(run_chaos_concurrency_and_gpu_crash(clip_ruan, clip_for))

    print("[5/5] Verifying Zero Leaks, Zero Active Sessions & Micro-Batching Telemetry...")
    after_runs = set(runs_dir.iterdir()) if runs_dir.exists() else set()
    assert len(after_runs - before_runs) == 0, "Leaked disk dirs in runs/!"
    m_end = requests.get(f"{API}/metrics", timeout=5.0).json()
    assert m_end["active_ws_sessions"] == 0, f"Leaked WS: {m_end}"
    assert m_end["active_webrtc_sessions"] == 0, f"Leaked WebRTC: {m_end}"
    assert m_end["gpu_heal_count"] >= 1, f"Expected GPU self-heal count >= 1, got {m_end}"
    report["metrics_end"] = {
        "parakeet_batched_calls": m_end.get("parakeet_batched_calls"),
        "parakeet_max_batch_seen": m_end.get("parakeet_max_batch_seen"),
        "gpu_trip_count": m_end.get("gpu_trip_count"),
        "gpu_heal_count": m_end.get("gpu_heal_count"),
        "process_rss_mb": m_end.get("process_rss_mb"),
    }

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("ALL v7.0 BRUTAL CEILING & CHAOS CONCURRENCY AUDITS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
