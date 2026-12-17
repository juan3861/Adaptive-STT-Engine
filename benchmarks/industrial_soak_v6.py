"""Extended Industrial Soak Benchmark for Adaptive STT Engine v6.0.

Exercises continuous mixed load across all production protocols:
1. HTTP OpenAI `/v1/audio/transcriptions` with compressed Ogg/Opus uploads (Zero-Copy RAM)
2. WebSocket `/stream?encoding=opus` (20ms Opus packets -> O(N) streaming -> final)
3. Deepgram WebSocket `/v1/listen` (PCM16 streaming -> final)
4. Real WebRTC DTLS-SRTP Opus session (`POST /v1/webrtc/offer` -> RTP Opus -> DataChannel final -> DELETE)

Asserts 0 errors, 0 leaked `runs/` disk dirs, 0 leaked WS/WebRTC sessions, and bounded RSS memory delta.
"""
from __future__ import annotations

import argparse
import asyncio
import json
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

FLEURS_MANIFEST = Path(r"C:\VoiceRuntime_Models\corpus\fleurs_ptbr\manifest.jsonl")
REAL_6S = ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"
OUT_REPORT = ROOT / "benchmarks" / "v6_industrial_soak_report.json"


class _SoakAudioTrack(MediaStreamTrack):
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


async def _run_ws_opus(api_ws: str, clip: np.ndarray) -> str:
    enc = OpusFrameEncoder(sample_rate=48000, bitrate=24000, frame_ms=20)
    packets = []
    for i in range(0, len(clip), 2560):
        packets.extend(enc.encode_pcm16k(clip[i : i + 2560]))
    packets.extend(enc.flush())

    final_txt = ""
    async with websockets.connect(f"{api_ws}/stream?encoding=opus&sample_rate=48000&only_me=0&mode=ultra_fast&third_judge=0") as ws:
        for idx, pkt in enumerate(packets):
            await ws.send(pkt)
            if idx % 8 == 7 or idx == len(packets) - 1:
                try:
                    while True:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.15))
                        if msg.get("type") == "final" and msg.get("result"):
                            final_txt = msg["result"].get("text", "")
                except asyncio.TimeoutError:
                    pass
        if not final_txt:
            await ws.send("commit")
            for _ in range(20):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30.0))
                if msg.get("type") == "final" and msg.get("result"):
                    final_txt = msg["result"].get("text", "")
                    break
        await ws.send("close")
    return final_txt


async def _run_deepgram_pcm(api_ws: str, clip: np.ndarray) -> str:
    pcm16 = (np.clip(clip, -0.99, 0.99) * 32767.0).astype(np.int16)
    dg_final = ""
    async with websockets.connect(f"{api_ws}/v1/listen?only_me=0&mode=ultra_fast&third_judge=0") as ws:
        for i in range(0, len(pcm16), 2560):
            await ws.send(pcm16[i : i + 2560].tobytes())
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.6))
                if msg.get("type") == "Results" and msg.get("is_final"):
                    dg_final = msg["channel"]["alternatives"][0]["transcript"]
            except asyncio.TimeoutError:
                pass
        if not dg_final:
            await ws.send(json.dumps({"type": "Finalize"}))
            for _ in range(20):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30.0))
                if msg.get("type") == "Results" and msg.get("is_final"):
                    dg_final = msg["channel"]["alternatives"][0]["transcript"]
                    break
        await ws.send(json.dumps({"type": "CloseStream"}))
    return dg_final


async def _run_webrtc_cycle(api_http: str, clip: np.ndarray) -> str:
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

    pc.addTrack(_SoakAudioTrack(clip))
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    t0 = time.monotonic()
    while pc.iceGatheringState != "complete" and (time.monotonic() - t0) < 2.5:
        await asyncio.sleep(0.05)

    ans = requests.post(
        f"{api_http}/v1/webrtc/offer",
        json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "only_me": False, "mode": "ultra_fast", "third_judge": False},
        timeout=10.0,
    ).json()
    sid = ans["session_id"]
    final_txt = ""
    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))
        await asyncio.wait_for(dc_open.wait(), timeout=8.0)
        end_rx = time.monotonic() + (len(clip) / 16000.0) + 0.5
        while time.monotonic() < end_rx and not final_txt:
            try:
                msg = await asyncio.wait_for(evq.get(), timeout=0.25)
                if msg.get("type") == "final" and msg.get("result"):
                    final_txt = msg["result"].get("text", "")
            except asyncio.TimeoutError:
                pass
        if not final_txt:
            dc.send("commit")
            end_fin = time.monotonic() + 20.0
            while time.monotonic() < end_fin and not final_txt:
                try:
                    msg = await asyncio.wait_for(evq.get(), timeout=0.4)
                    if msg.get("type") == "final" and msg.get("result"):
                        final_txt = msg["result"].get("text", "")
                except asyncio.TimeoutError:
                    pass
    finally:
        await pc.close()
        requests.delete(f"{api_http}/v1/webrtc/sessions/{sid}", timeout=5.0)
    return final_txt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8095")
    ap.add_argument("--duration-sec", type=float, default=180.0)
    ap.add_argument("--sample-interval-sec", type=float, default=15.0)
    args = ap.parse_args()

    api_http = args.api.rstrip("/")
    api_ws = api_http.replace("http://", "ws://").replace("https://", "wss://")

    # Build a small pool of real PT-BR audio clips
    clips: List[np.ndarray] = []
    y_ruan, _ = sf.read(str(REAL_6S), dtype="float32")
    if y_ruan.ndim > 1:
        y_ruan = y_ruan.mean(axis=1)
    clips.append(np.concatenate([np.zeros(3200, dtype=np.float32), y_ruan[: 16000 * 3], np.zeros(12800, dtype=np.float32)]))

    if FLEURS_MANIFEST.exists():
        for ln in FLEURS_MANIFEST.read_text(encoding="utf-8").splitlines()[:8]:
            row = json.loads(ln)
            w, sr = sf.read(row["wav_path"], dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != 16000:
                g = int(np.gcd(sr, 16000))
                w = signal.resample_poly(w, 16000 // g, sr // g, window=("kaiser", 10.0)).astype(np.float32)
            clips.append(w[: 16000 * 4])

    runs_dir = ROOT / "runs"
    initial_runs_count = len(list(runs_dir.iterdir())) if runs_dir.exists() else 0

    # Warmup one cycle so Nemotron + Parakeet + Whisper GPU state reaches steady baseline
    _ = asyncio.run(_run_ws_opus(api_ws, clips[0]))
    m0 = requests.get(f"{api_http}/metrics", timeout=5.0).json()
    h0 = requests.get(f"{api_http}/health", timeout=5.0).json()
    rss_warmup_mb = float(m0.get("process_rss_mb", 0.0))

    timeline: List[Dict[str, Any]] = [
        {
            "elapsed_sec": 0.0,
            "rss_mb": rss_warmup_mb,
            "active_ws": m0.get("active_ws_sessions", 0),
            "active_webrtc": m0.get("active_webrtc_sessions", 0),
            "gpu_circuit_state": h0.get("gpu_circuit_state"),
            "runs_dir_count": initial_runs_count,
            "completed_ops": 0,
            "errors": 0,
        }
    ]

    t_start = time.monotonic()
    last_sample_t = t_start
    completed_ops = 0
    op_counts = {"openai_ogg_opus": 0, "ws_opus": 0, "deepgram_pcm": 0, "webrtc_rtp_opus": 0}
    errors: List[str] = []
    idx = 0

    while (time.monotonic() - t_start) < args.duration_sec:
        clip = clips[idx % len(clips)]
        mode = idx % 4
        try:
            if mode == 0:
                ogg = encode_pcm16k_to_ogg_opus(clip, bitrate=24000)
                r = requests.post(
                    f"{api_http}/v1/audio/transcriptions",
                    files={"file": ("soak.opus", ogg, "audio/ogg")},
                    data={"model": "adaptive-stt-v6-fast"},
                    timeout=30.0,
                )
                r.raise_for_status()
                assert len(r.json().get("text", "").strip()) > 0
                op_counts["openai_ogg_opus"] += 1
            elif mode == 1:
                txt = asyncio.run(_run_ws_opus(api_ws, clip))
                assert len(txt.strip()) > 0
                op_counts["ws_opus"] += 1
            elif mode == 2:
                txt = asyncio.run(_run_deepgram_pcm(api_ws, clip))
                assert len(txt.strip()) > 0
                op_counts["deepgram_pcm"] += 1
            else:
                txt = asyncio.run(_run_webrtc_cycle(api_http, clips[0]))
                assert len(txt.strip()) > 0
                op_counts["webrtc_rtp_opus"] += 1
            completed_ops += 1
        except Exception as exc:
            errors.append(f"op#{idx}(mode={mode}): {type(exc).__name__}: {exc}")
        idx += 1

        now = time.monotonic()
        if (now - last_sample_t) >= args.sample_interval_sec or (now - t_start) >= args.duration_sec:
            m = requests.get(f"{api_http}/metrics", timeout=5.0).json()
            h = requests.get(f"{api_http}/health", timeout=5.0).json()
            cur_runs = len(list(runs_dir.iterdir())) if runs_dir.exists() else 0
            snap = {
                "elapsed_sec": round(now - t_start, 1),
                "rss_mb": float(m.get("process_rss_mb", 0.0)),
                "active_ws": m.get("active_ws_sessions", 0),
                "active_webrtc": m.get("active_webrtc_sessions", 0),
                "gpu_circuit_state": h.get("gpu_circuit_state"),
                "runs_dir_count": cur_runs,
                "completed_ops": completed_ops,
                "errors": len(errors),
            }
            timeline.append(snap)
            print(f"  [SOAK {snap['elapsed_sec']:5.1f}s] ops={completed_ops} rss={snap['rss_mb']}MB ws={snap['active_ws']} rtc={snap['active_webrtc']} gpu={snap['gpu_circuit_state']} err={len(errors)}")
            last_sample_t = now

    m_end = requests.get(f"{api_http}/metrics", timeout=5.0).json()
    final_runs_count = len(list(runs_dir.iterdir())) if runs_dir.exists() else 0
    rss_end_mb = float(m_end.get("process_rss_mb", 0.0))
    rss_delta_mb = round(rss_end_mb - rss_warmup_mb, 1)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": round(time.monotonic() - t_start, 2),
        "completed_ops": completed_ops,
        "op_counts": op_counts,
        "errors_count": len(errors),
        "errors": errors,
        "leaked_runs_dirs": final_runs_count - initial_runs_count,
        "final_active_ws": m_end.get("active_ws_sessions", 0),
        "final_active_webrtc": m_end.get("active_webrtc_sessions", 0),
        "rss_post_warmup_mb": rss_warmup_mb,
        "rss_end_mb": rss_end_mb,
        "rss_post_warmup_delta_mb": rss_delta_mb,
        "timeline": timeline,
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    assert len(errors) == 0, f"Soak had errors: {errors}"
    assert report["leaked_runs_dirs"] == 0, f"Zero-copy violated in soak: {report['leaked_runs_dirs']}"
    assert report["final_active_ws"] == 0, f"Leaked WS sessions: {report['final_active_ws']}"
    assert report["final_active_webrtc"] == 0, f"Leaked WebRTC sessions: {report['final_active_webrtc']}"
    assert rss_delta_mb < 80.0, f"Memory growth too high in soak: +{rss_delta_mb} MB"
    return 0


if __name__ == "__main__":
    sys.exit(main())
