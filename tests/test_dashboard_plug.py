"""Empirical check for Dashboard (8096) + /compare + Low-Gain WebSocket /stream (8095)."""
from __future__ import annotations

import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets


def _build_multipart(file_path: Path, field_name: str = "file") -> tuple[bytes, str]:
    boundary = "----DashCompareTestBoundary"
    parts = [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'.encode(),
        b"Content-Type: audio/wav\r\n\r\n",
        file_path.read_bytes(),
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


async def _test_low_gain_stream(sample_wav: Path) -> None:
    samples, _ = sf.read(str(sample_wav), dtype="float32")
    # Simulate very low browser/Voicemeeter mic gain (-34 dBFS peak ~ 0.04)
    peak = float(np.max(np.abs(samples))) + 1e-8
    low_gain = (samples[: 16000 * 4] / peak) * 0.04
    pcm16 = (np.clip(low_gain, -0.99, 0.99) * 32767.0).astype(np.int16)
    chunk_len = 6400  # 400ms

    got_prov = []
    got_stab = []
    got_final = ""
    got_raw_final = ""
    async with websockets.connect("ws://127.0.0.1:8095/stream?compare=1", max_size=8 * 1024 * 1024) as ws:
        for i in range(0, len(pcm16), chunk_len):
            await ws.send(pcm16[i : i + chunk_len].tobytes())
            if i >= chunk_len:
                try:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if msg.get("type") == "partial_stable":
                        if msg.get("provisional_text"):
                            got_prov.append(msg["provisional_text"])
                        if msg.get("stable_text"):
                            got_stab.append(msg["stable_text"])
                    elif msg.get("type") == "final" and msg.get("result"):
                        got_final = msg["result"].get("text", "")
                        got_raw_final = (msg.get("without_system") or {}).get("text", "")
                except asyncio.TimeoutError:
                    pass
        if not got_final:
            await ws.send("commit")
            raw = await asyncio.wait_for(ws.recv(), timeout=30.0)
            msg = json.loads(raw)
            if msg.get("type") == "partial_stable":
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30.0))
            if msg.get("type") == "final" and msg.get("result"):
                got_final = msg["result"].get("text", "")
                got_raw_final = (msg.get("without_system") or {}).get("text", "")
        await ws.send("close")

    print(f"[LOW-GAIN STREAM ?compare=1]: prov={len(got_prov)}, stab={len(got_stab)}, raw_final='{got_raw_final}', sys_final='{got_final}'")
    assert len(got_prov) >= 2, "Streaming em ganho baixo não gerou parciais provisórias!"
    assert len(got_stab) >= 1, "Streaming em ganho baixo não gerou texto estabilizado!"
    assert len(got_final) >= 5, "Streaming em ganho baixo não gerou transcrição final (Com Sistema)!"
    assert len(got_raw_final) >= 5, "Streaming ?compare=1 não gerou transcrição final (Sem Sistema)!"

    # Verify 4.0s of silence + tiny click does NOT trigger phantom 'E aí' final EOT decode
    silence_pcm = np.zeros(16000 * 4, dtype=np.int16)
    silence_pcm[800:960] = 600  # 10ms ambient click
    phantom_finals = []
    async with websockets.connect("ws://127.0.0.1:8095/stream?compare=1", max_size=8 * 1024 * 1024) as ws:
        for i in range(0, len(silence_pcm), chunk_len):
            await ws.send(silence_pcm[i : i + chunk_len].tobytes())
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.6))
                if msg.get("type") == "final":
                    phantom_finals.append(msg)
            except asyncio.TimeoutError:
                pass
        await ws.send("close")
    print(f"[SILENCE ANTI-HALLUCINATION]: phantom_finals={len(phantom_finals)}")
    assert len(phantom_finals) == 0, f"Silêncio disparou final fantasma: {phantom_finals}"


def main() -> int:
    for url in ("http://127.0.0.1:8096/", "http://127.0.0.1:8095/health"):
        ready = False
        for _ in range(30):
            try:
                with urllib.request.urlopen(url, timeout=1.5) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.4)
        assert ready, f"Endpoint indisponível: {url}"

    with urllib.request.urlopen("http://127.0.0.1:8096/", timeout=3.0) as r:
        html = r.read().decode("utf-8")
        assert r.status == 200
        assert "vuBar" in html and "rawPartialBox" in html and "sysPartialBox" in html and "/stream?compare=1" in html

    sample_wav = Path(r"F:\ADAPTIVE_STT_ENGINE\audio_samples\ruan_plugin_test_6s.wav")
    asyncio.run(_test_low_gain_stream(sample_wav))

    body, ctype = _build_multipart(sample_wav)
    req = urllib.request.Request(
        "http://127.0.0.1:8095/compare",
        data=body,
        headers={"Content-Type": ctype, "Origin": "http://127.0.0.1:8096"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45.0) as r:
        assert r.status == 200
        cmp_data = json.loads(r.read().decode("utf-8"))

    wo = cmp_data["without_system"]
    ws = cmp_data["with_system"]
    print(f"[SEM SISTEMA]: {wo['latency_ms']} ms (rtf={wo['rtf']}) -> '{wo['text']}'")
    print(f"[COM SISTEMA]: {ws['total_latency_ms']} ms (rtf={ws['total_rtf']}, dec={ws['final_decision']}) -> '{ws['text']}'")
    assert "voz" in ws["text"].lower()
    return 0


if __name__ == "__main__":
    sys.exit(main())
