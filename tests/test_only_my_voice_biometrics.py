"""Empirical Biometric Verification for 'Só Minha Voz (TitaNet 192-D)' Speaker Lock."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8095"
DASH = "http://127.0.0.1:8096"
RUAN_WAV = ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"
FOREIGN_WAV = ROOT / "audio_samples" / "smoke_ptbr.wav"


def wait_ready(timeout_s: float = 40.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = requests.get(f"{API}/health", timeout=2.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("API 8095 not ready")


async def stream_check(wav_path: Path, expect_owner: bool) -> dict:
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    pcm16 = (np.clip(y[: sr * 3], -0.99, 0.99) * 32767.0).astype(np.int16)
    chunk_len = 8000  # 500ms

    partials = []
    blocked_reasons = []
    sims = []
    final_text = ""

    async with websockets.connect("ws://127.0.0.1:8095/stream?compare=1&only_me=1", max_size=8 * 1024 * 1024) as ws:
        for i in range(0, len(pcm16), chunk_len):
            await ws.send(pcm16[i : i + chunk_len].tobytes())
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=4.0))
                if msg.get("type") == "partial_stable":
                    if msg.get("provisional_text"):
                        partials.append(msg["provisional_text"])
                    cg = msg.get("capture_gate") or {}
                    if cg.get("speaker_sim") is not None:
                        sims.append(cg["speaker_sim"])
                    if str(cg.get("reason", "")).startswith("foreign_voice_blocked"):
                        blocked_reasons.append(cg["reason"])
                elif msg.get("type") == "final" and msg.get("result"):
                    final_text = msg["result"].get("text", "")
            except asyncio.TimeoutError:
                pass
        if expect_owner and not final_text:
            await ws.send("commit")
            for _ in range(3):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=20.0))
                if msg.get("type") == "final" and msg.get("result"):
                    final_text = msg["result"].get("text", "")
                    break
        await ws.send("close")
    return {
        "partials": len(partials),
        "blocked_reasons": blocked_reasons,
        "sims": sims,
        "final_text": final_text,
    }


def main() -> int:
    wait_ready()

    dash = requests.get(f"{DASH}/", timeout=5.0)
    assert dash.status_code == 200
    assert "chkOnlyMe" in dash.text and "only_me=1" in dash.text, "Dashboard missing Só Minha Voz toggle!"

    # 1. Positive HTTP: Mestre Ruan's real voice MUST PASS
    r_ruan = requests.post(
        f"{API}/transcribe/path",
        json={"file_path": str(RUAN_WAV), "only_target_voice": True},
        timeout=30.0,
    ).json()
    sim_ruan = r_ruan["audio_metadata"]["neural_speaker_similarity"]
    print(f"[HTTP RUAN only_target_voice=True]: sim={sim_ruan} dec={r_ruan['final_decision']} text={r_ruan['text']!r}")
    assert sim_ruan is not None and sim_ruan >= 0.50, f"Ruan similarity too low: {sim_ruan}"
    assert len(r_ruan["text"].strip()) >= 15, f"Ruan voice rejected: {r_ruan}"

    # 2. Negative HTTP: Foreign speaker MUST BE 100% BLOCKED
    r_for = requests.post(
        f"{API}/transcribe/path",
        json={"file_path": str(FOREIGN_WAV), "only_target_voice": True},
        timeout=30.0,
    ).json()
    sim_for = r_for["audio_metadata"]["neural_speaker_similarity"]
    print(f"[HTTP FOREIGN only_target_voice=True]: sim={sim_for} dec={r_for['final_decision']} notes={r_for['arbiter_notes']!r} text={r_for['text']!r}")
    assert sim_for is not None and sim_for < 0.34, f"Foreign similarity too high: {sim_for}"
    assert r_for["text"] == "", f"Foreign speaker was NOT blocked: {r_for['text']!r}"
    assert "foreign_speaker_blocked" in r_for["arbiter_notes"]

    # 3. Control HTTP: Foreign speaker with only_target_voice=False MUST TRANSCRIBE
    r_ctrl = requests.post(
        f"{API}/transcribe/path",
        json={"file_path": str(FOREIGN_WAV), "only_target_voice": False},
        timeout=30.0,
    ).json()
    print(f"[HTTP CONTROL only_target_voice=False]: text={r_ctrl['text']!r}")
    assert len(r_ctrl["text"].strip()) >= 15, f"Control failed: {r_ctrl}"

    # 4. Live WebSocket /stream?compare=1&only_me=1: Foreign speaker BLOCKED, Ruan ACCEPTED
    ws_for = asyncio.run(stream_check(FOREIGN_WAV, expect_owner=False))
    print(f"[WS FOREIGN only_me=1]: {ws_for}")
    assert ws_for["partials"] == 0, f"Foreign voice leaked partials: {ws_for}"
    assert ws_for["final_text"] == "", f"Foreign voice leaked final: {ws_for}"
    assert len(ws_for["blocked_reasons"]) >= 1, f"Expected foreign_voice_blocked reason: {ws_for}"

    ws_ruan = asyncio.run(stream_check(RUAN_WAV, expect_owner=True))
    print(f"[WS RUAN only_me=1]: {ws_ruan}")
    assert ws_ruan["partials"] >= 1, f"Ruan voice got 0 partials: {ws_ruan}"
    assert len(ws_ruan["final_text"].strip()) >= 10, f"Ruan voice got empty final: {ws_ruan}"

    print("\nALL BIOMETRIC 'SÓ MINHA VOZ' (TITANET 192-D) CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
