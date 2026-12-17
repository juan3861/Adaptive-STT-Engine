"""Empirical v6.0 Transport (Opus WS + WebRTC RTP/SRTP) & Dynamic AEC3 Audit (for AetherMind_Strict_Auditor.py).

Certifies against live 127.0.0.1:8095 & 127.0.0.1:8096:
1. `/health`, `/capabilities`, `/metrics/prometheus` expose Opus WS & WebRTC RTP (`adaptive_stt_active_webrtc_sessions`).
2. HTTP `POST /v1/audio/transcriptions` with in-memory Ogg/Opus upload (`~10x` compression, 0 disk `runs/` writes).
3. WebSocket `/stream?encoding=opus` & `/v1/listen?encoding=opus` streaming 20ms RFC 6716 Opus packets
   with `compression_ratio >= 6.0x`, live `O(N)` partials, and accurate PT-BR final transcript.
4. Native WebRTC DTLS/SRTP Opus streaming (`POST /v1/webrtc/offer`) using `aiortc.RTCPeerConnection` + live
   `AudioStreamTrack` pacing 20ms frames over UDP + receiving `partial_stable` & `final` over DataChannel.
5. Live `/aec/toggle?enable=true` activation + clean teardown (`active_webrtc_sessions == 0`).
"""
from __future__ import annotations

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
from integration.voice_runtime_plugin import AdaptiveSTTPluginClient

API = "http://127.0.0.1:8095"
DASH = "http://127.0.0.1:8096"
REAL_6S = ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"
OUT_REPORT = ROOT / "benchmarks" / "v6_transport_aec_audit_report.json"


class _FileOpusTestTrack(MediaStreamTrack):
    """aiortc AudioStreamTrack emitting 20ms @ 48 kHz mono s16 frames from 16 kHz float32 speech."""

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
        step = 960  # 20ms @ 48 kHz
        if self._t0 is None:
            self._t0 = time.monotonic()
        else:
            target = self._t0 + (self._pts / 48000.0)
            delay = target - time.monotonic()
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


async def verify_ws_opus_and_deepgram(clip_16k: np.ndarray) -> Dict[str, Any]:
    enc = OpusFrameEncoder(sample_rate=48000, bitrate=24000, frame_ms=20)
    packets: List[bytes] = []
    for i in range(0, len(clip_16k), 2560):
        packets.extend(enc.encode_pcm16k(clip_16k[i : i + 2560]))
    packets.extend(enc.flush())

    raw_pcm_bytes = len(clip_16k) * 2
    opus_bytes = sum(len(p) for p in packets)
    comp_ratio = round(raw_pcm_bytes / max(1, opus_bytes), 2)
    assert comp_ratio >= 6.0, f"Expected >= 6x Opus compression, got {comp_ratio}x"

    # 1. SDK stream_opus_chunks over /stream?encoding=opus
    partials: List[str] = []
    client = AdaptiveSTTPluginClient(only_target_voice=False, inference_mode="ultra_fast", enable_third_judge=False, encoding="opus")
    final_msg = await client.stream_opus_chunks(
        clip_16k,
        on_partial=lambda m: partials.append(m.get("provisional_text", "")) if m.get("provisional_text") else None,
    )
    final_txt = (final_msg.get("result") or {}).get("text", "")
    assert "gravando" in final_txt.lower() or "voz" in final_txt.lower(), f"Bad /stream?encoding=opus text: {final_txt}"
    assert len(partials) >= 2, f"Expected >= 2 Opus WS partials, got {partials}"

    # 2. Deepgram /v1/listen?encoding=opus
    dg_partials = 0
    dg_final = ""
    async with websockets.connect(
        "ws://127.0.0.1:8095/v1/listen?encoding=opus&sample_rate=48000&only_me=0&mode=ultra_fast&third_judge=0",
        max_size=8 * 1024 * 1024,
    ) as ws:
        for idx, pkt in enumerate(packets):
            await ws.send(pkt)
            if idx % 8 == 7 or idx == len(packets) - 1:
                try:
                    while True:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.25))
                        if msg.get("type") == "Results":
                            t = msg["channel"]["alternatives"][0]["transcript"]
                            if msg.get("is_final") and t:
                                dg_final = t
                            elif t:
                                dg_partials += 1
                except asyncio.TimeoutError:
                    pass
        if not dg_final:
            await ws.send(json.dumps({"type": "Finalize"}))
            for _ in range(25):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30.0))
                if msg.get("type") == "Results" and msg.get("is_final"):
                    dg_final = msg["channel"]["alternatives"][0]["transcript"]
                    break
        await ws.send(json.dumps({"type": "CloseStream"}))
    assert "gravando" in dg_final.lower() or "voz" in dg_final.lower(), f"Bad Deepgram Opus final: {dg_final}"

    return {
        "opus_packets": len(packets),
        "raw_pcm16_bytes": raw_pcm_bytes,
        "opus_wire_bytes": opus_bytes,
        "compression_ratio": comp_ratio,
        "ws_opus_partials": len(partials),
        "ws_opus_final": final_txt,
        "deepgram_opus_partials": dg_partials,
        "deepgram_opus_final": dg_final,
    }


async def verify_webrtc_rtp_opus(clip_16k: np.ndarray) -> Dict[str, Any]:
    pc = RTCPeerConnection()
    dc = pc.createDataChannel("stt-events")

    events: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
    dc_open = asyncio.Event()

    @dc.on("open")
    def _on_open() -> None:
        dc_open.set()

    @dc.on("message")
    def _on_message(message: Any) -> None:
        if isinstance(message, str):
            events.put_nowait(json.loads(message))

    track = _FileOpusTestTrack(clip_16k)
    pc.addTrack(track)

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    t0 = time.monotonic()
    while pc.iceGatheringState != "complete" and (time.monotonic() - t0) < 3.0:
        await asyncio.sleep(0.05)

    r = requests.post(
        f"{API}/v1/webrtc/offer",
        json={
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
            "only_me": False,
            "mode": "ultra_fast",
            "third_judge": False,
            "aec_live": False,
        },
        timeout=15.0,
    )
    r.raise_for_status()
    ans = r.json()
    session_id = ans["session_id"]

    partials: List[str] = []
    final_txt = ""
    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))
        await asyncio.wait_for(dc_open.wait(), timeout=10.0)

        # Wait ~4.2s while AudioStreamTrack streams 20ms RTP Opus packets over UDP/SRTP
        deadline = time.monotonic() + (len(clip_16k) / 16000.0) + 0.8
        while time.monotonic() < deadline and not final_txt:
            try:
                ev = await asyncio.wait_for(events.get(), timeout=0.25)
                if ev.get("type") == "partial_stable" and ev.get("provisional_text"):
                    partials.append(ev["provisional_text"])
                elif ev.get("type") == "final" and ev.get("result"):
                    final_txt = ev["result"].get("text", "")
            except asyncio.TimeoutError:
                pass

        if not final_txt:
            dc.send(json.dumps({"type": "Finalize"}))
            end_wait = time.monotonic() + 25.0
            while time.monotonic() < end_wait and not final_txt:
                try:
                    ev = await asyncio.wait_for(events.get(), timeout=0.5)
                    if ev.get("type") == "final" and ev.get("result"):
                        final_txt = ev["result"].get("text", "")
                except asyncio.TimeoutError:
                    pass

        assert "gravando" in final_txt.lower() or "voz" in final_txt.lower(), f"WebRTC RTP final invalid: {final_txt}"
        assert len(partials) >= 1, "Expected >= 1 WebRTC RTP partial_stable event over DataChannel"
        sess_info = requests.get(f"{API}/v1/webrtc/sessions", timeout=5.0).json()
        assert sess_info["active_sessions"] >= 1
    finally:
        await pc.close()
        requests.delete(f"{API}/v1/webrtc/sessions/{session_id}", timeout=5.0)

    sess_after = requests.get(f"{API}/v1/webrtc/sessions", timeout=5.0).json()
    assert sess_after["active_sessions"] == 0, f"Leaked WebRTC session: {sess_after}"

    return {
        "session_id": session_id,
        "ice_state": ans.get("ice_state"),
        "datachannel_partials": len(partials),
        "datachannel_final": final_txt,
        "sessions_after_close": sess_after["active_sessions"],
    }


def main() -> int:
    report: Dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    print("[1/5] Verifying API v6.0 + Opus/WebRTC health, Prometheus & Dashboard UI...")
    h = requests.get(f"{API}/health", timeout=5.0).json()
    assert h.get("version") in ("6.0.0", "7.0.0")
    assert h.get("opus_ws_transport_available") is True
    assert h.get("webrtc_rtp_transport_available") is True
    prom = requests.get(f"{API}/metrics/prometheus", timeout=5.0).text
    assert "adaptive_stt_active_webrtc_sessions" in prom
    dash = requests.get(f"{DASH}/", timeout=5.0).text
    assert "transportMode" in dash and "webrtc_opus" in dash
    report["health_flags"] = {
        "opus_ws_transport_available": h["opus_ws_transport_available"],
        "webrtc_rtp_transport_available": h["webrtc_rtp_transport_available"],
        "webrtc_aec3_10ms_available": h["webrtc_aec3_10ms_available"],
        "gpu_circuit_state": h["gpu_circuit_state"],
    }

    y, _ = sf.read(str(REAL_6S), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    clip = np.concatenate([np.zeros(4000, dtype=np.float32), y[: 16000 * 3], np.zeros(14400, dtype=np.float32)])

    print("[2/5] Testing OpenAI /v1/audio/transcriptions with Zero-Copy Ogg/Opus compressed upload...")
    runs_dir = ROOT / "runs"
    before_runs = set(runs_dir.iterdir()) if runs_dir.exists() else set()
    ogg_bytes = encode_pcm16k_to_ogg_opus(clip, bitrate=24000)
    r_oai = requests.post(
        f"{API}/v1/audio/transcriptions",
        files={"file": ("clip.opus", ogg_bytes, "audio/ogg")},
        data={"model": "adaptive-stt-v6-fast", "response_format": "verbose_json"},
        timeout=30.0,
    ).json()
    after_runs = set(runs_dir.iterdir()) if runs_dir.exists() else set()
    assert len(after_runs - before_runs) == 0, "Ogg/Opus HTTP upload created temp files on disk!"
    assert "gravando" in r_oai["text"].lower() or "voz" in r_oai["text"].lower(), f"Ogg/Opus OpenAI failed: {r_oai}"
    report["openai_ogg_opus"] = {
        "ogg_bytes": len(ogg_bytes),
        "pcm16_bytes": len(clip) * 2,
        "compression_ratio": round((len(clip) * 2) / max(1, len(ogg_bytes)), 2),
        "text": r_oai["text"],
    }

    print("[3/5] Testing WebSocket /stream?encoding=opus & Deepgram /v1/listen?encoding=opus...")
    report["ws_opus"] = asyncio.run(verify_ws_opus_and_deepgram(clip))

    print("[4/5] Testing Real WebRTC DTLS-SRTP Opus AudioTrack + DataChannel (/v1/webrtc/offer)...")
    report["webrtc_rtp_opus"] = asyncio.run(verify_webrtc_rtp_opus(clip))

    print("[5/5] Testing live /aec/toggle WASAPI loopback lifecycle...")
    tog_on = requests.post(f"{API}/aec/toggle?enable=true", timeout=8.0).json()
    assert tog_on.get("active") is True
    tog_off = requests.post(f"{API}/aec/toggle?enable=false", timeout=5.0).json()
    assert tog_off.get("active") is False
    report["live_aec_toggle"] = {"activated": tog_on["active"], "device": tog_on.get("device"), "engine": tog_on.get("engine")}

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("ALL v6.0 OPUS + WEBRTC RTP + AEC3 AUDITS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
