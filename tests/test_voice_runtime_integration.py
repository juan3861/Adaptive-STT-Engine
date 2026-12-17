"""End-to-end empirical verification of VOICE RUNTIME 1.0 Plugin Bridge against live server on :8095."""
from __future__ import annotations

import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import scipy.signal as signal
import soundfile as sf

ROOT = Path(r"F:\ADAPTIVE_STT_ENGINE")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.voice_runtime_plugin import AdaptiveSTTPluginClient


def main() -> int:
    plugin = AdaptiveSTTPluginClient(base_url="http://127.0.0.1:8095", max_range_meters=3.0)

    # Wait up to 25s for live daemon on 8095 to finish loading ONNX + Vulkan models
    health = None
    for _ in range(50):
        try:
            health = plugin.health(timeout=1.0)
            if health.get("status") == "ok":
                break
        except Exception:
            time.sleep(0.5)
    assert health is not None and health.get("status") == "ok", "Servidor :8095 não respondeu /health 200 OK!"
    print("[LIVE /health 200 OK]:", json.dumps(health, ensure_ascii=False))

    caps = plugin.capabilities()
    assert caps["version"] == "2.0.0"

    # 1. HTTP POST /transcribe/path on real Mestre Ruan voice clip
    ruan_30s = Path(r"D:\Minha voz para usar nos modelos de treinamento\minha voz 30 segundos menos de 10 mb.wav")
    raw_ruan, _ = sf.read(str(ruan_30s), frames=int(6.5 * 48000), dtype="float32")
    if raw_ruan.ndim > 1:
        raw_ruan = raw_ruan.mean(axis=1)
    ruan_16k = signal.resample_poly(raw_ruan, 1, 3).astype(np.float32)
    clip_path = ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"
    sf.write(str(clip_path), ruan_16k, 16000, subtype="PCM_16")

    tr = plugin.transcribe_file(clip_path, extra_vocabulary=["Voice Runtime"])
    print(f"[LIVE HTTP /transcribe/path]: '{tr['text']}' | rtf={tr['total_rtf']} | zone={tr['acoustic_zone']['zone']} ({tr['acoustic_zone']['estimated_distance_m']}m)")
    assert "voz" in tr["text"].lower()
    assert tr["out_of_zone"] is False, f"Calibração falhou: clipe real de perto marcou out_of_zone={tr['acoustic_zone']}"

    # 2. WebSocket /stream live streaming via AdaptiveSTTPluginClient
    pcm16 = (np.clip(ruan_16k[: 16000 * 3], -0.99, 0.99) * 32767.0).astype(np.int16)
    chunk_len = int(16000 * 0.40)
    chunks = [pcm16[i : i + chunk_len].tobytes() for i in range(0, len(pcm16), chunk_len)]

    partials = []
    final_res = asyncio.run(plugin.stream_pcm_chunks(chunks, on_partial=lambda m: partials.append(m)))
    print(f"[LIVE WS /stream]: partials={len(partials)} | final_text='{final_res.get('result', {}).get('text', '')}'")
    assert len(partials) >= 2
    assert final_res.get("type") == "final"
    assert "voz" in final_res["result"]["text"].lower()

    print("[SUCESSO INTEGRAÇÃO VOICE RUNTIME 1.0]: Servidor :8095 e plugin bridge 100% operacionais!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
