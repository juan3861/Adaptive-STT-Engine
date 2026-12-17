"""Official VOICE RUNTIME 1.0 Industrial SDK Bridge for ADAPTIVE STT ENGINE v5.0.

Upgraded to v5.0 AGI Ceiling:
1. Full v5.0 parameter support (only_target_voice, inference_mode, enable_third_judge,
   extract_target_voice / VoxLock 0 dB separation, aec_live, room noise calibration).
2. Resilient WebSocket streaming with exponential reconnect backoff.
3. Biometric-Gated Barge-In: only stops AetherMind TTS daemon (port 42435) when the
   5-signal Capture Gate + TitaNet 192-D confirms Mestre Ruan is genuinely speaking.
"""
from __future__ import annotations

import asyncio
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np


class AdaptiveSTTPluginClient:
    """Drop-in v5.0 Industrial STT SDK for VOICE RUNTIME 1.0 & AetherMind."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8095",
        max_range_meters: float = 3.0,
        out_of_zone_policy: str = "tag_passive",
        only_target_voice: bool = True,
        inference_mode: str = "superhuman_dual",
        enable_third_judge: bool = True,
        extract_target_voice: bool = False,
        aec_live: bool = False,
        diarize: bool = False,
        online_denoise: bool = False,
        encoding: str = "pcm16",
        api_key: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_range_meters = max_range_meters
        self.out_of_zone_policy = out_of_zone_policy
        self.only_target_voice = only_target_voice
        self.inference_mode = inference_mode
        self.enable_third_judge = enable_third_judge
        self.extract_target_voice = extract_target_voice
        self.aec_live = aec_live
        self.diarize = diarize
        self.online_denoise = online_denoise
        self.encoding = encoding
        self.api_key = api_key

    def _headers(self, content_type: Optional[str] = "application/json") -> Dict[str, str]:
        h: Dict[str, str] = {}
        if content_type:
            h["Content-Type"] = content_type
        if self.api_key:
            h["X-API-Key"] = self.api_key
        return h

    @property
    def ws_url(self) -> str:
        base_ws = self.base_url.replace("http://", "ws://").replace("https://", "wss://")
        params_dict = {
            "only_me": "1" if self.only_target_voice else "0",
            "mode": self.inference_mode,
            "third_judge": "1" if self.enable_third_judge else "0",
            "voxlock": "1" if self.extract_target_voice else "0",
            "aec_live": "1" if self.aec_live else "0",
            "diarize": "1" if self.diarize else "0",
            "online_denoise": "1" if self.online_denoise else "0",
        }
        if self.encoding and self.encoding != "pcm16":
            params_dict["encoding"] = self.encoding
            params_dict["sample_rate"] = "48000"
        if self.api_key:
            params_dict["token"] = self.api_key
        params = urllib.parse.urlencode(params_dict)
        return f"{base_ws}/stream?{params}"

    def health(self, timeout: float = 2.0) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def capabilities(self, timeout: float = 2.0) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/capabilities", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def metrics(self, timeout: float = 2.0) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/metrics", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def toggle_aec(self, enable: bool = True, timeout: float = 3.0) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/aec/toggle?enable={'true' if enable else 'false'}",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def prometheus_metrics(self, timeout: float = 2.0) -> str:
        req = urllib.request.Request(f"{self.base_url}/metrics/prometheus", headers=self._headers(None))
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8")

    def transcribe_file(
        self,
        file_path: Path | str,
        extra_vocabulary: Optional[List[str]] = None,
        force_deep: bool = False,
        loopback_ref_path: Optional[Path | str] = None,
        only_target_voice: Optional[bool] = None,
        inference_mode: Optional[str] = None,
        enable_third_judge: Optional[bool] = None,
        extract_target_voice: Optional[bool] = None,
        diarize: Optional[bool] = None,
        timeout: float = 90.0,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "file_path": str(file_path),
            "extra_vocabulary": extra_vocabulary or [],
            "force_deep": force_deep,
            "max_range_meters": self.max_range_meters,
            "out_of_zone_policy": self.out_of_zone_policy,
            "only_target_voice": self.only_target_voice if only_target_voice is None else only_target_voice,
            "inference_mode": self.inference_mode if inference_mode is None else inference_mode,
            "enable_third_judge": self.enable_third_judge if enable_third_judge is None else enable_third_judge,
            "extract_target_voice": self.extract_target_voice if extract_target_voice is None else extract_target_voice,
            "diarize": self.diarize if diarize is None else diarize,
        }
        if loopback_ref_path:
            payload["loopback_ref_path"] = str(loopback_ref_path)

        req = urllib.request.Request(
            f"{self.base_url}/transcribe/path",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def record_feedback(self, wrong_surface: str, validated_right: str, environment: str = "any") -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/feedback",
            data=json.dumps(
                {"wrong_surface": wrong_surface, "validated_right": validated_right, "environment": environment}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def interrupt_tts_daemon(tts_port: int = 42435) -> bool:
        """Send barge-in stop signal to AetherMind Voice Daemon v3 when Mestre Ruan speaks."""
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{tts_port}/stop",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=0.4):
                return True
        except Exception:
            return False

    async def stream_pcm_chunks(
        self,
        pcm_chunks: List[bytes],
        on_partial: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_final: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Stream 16kHz PCM16 mono chunks over WebSocket /stream and return final committed result."""
        import websockets  # type: ignore

        final_msg: Dict[str, Any] = {}
        async with websockets.connect(self.ws_url, max_size=8 * 1024 * 1024) as ws:
            for chunk in pcm_chunks:
                await ws.send(chunk)
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=0.6)
                    msg = json.loads(raw)
                    if msg.get("type") == "partial_stable" and on_partial:
                        on_partial(msg)
                    elif msg.get("type") == "final":
                        final_msg = msg
                        if on_final:
                            on_final(msg)
                except asyncio.TimeoutError:
                    pass

            if not final_msg:
                await ws.send("commit")
                for _ in range(5):
                    raw = await asyncio.wait_for(ws.recv(), timeout=45.0)
                    msg = json.loads(raw)
                    if msg.get("type") == "final":
                        final_msg = msg
                        if on_final:
                            on_final(msg)
                        break

            await ws.send("close")
        return final_msg

    async def stream_opus_chunks(
        self,
        samples_16k: np.ndarray,
        on_partial: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_final: Optional[Callable[[Dict[str, Any]], None]] = None,
        bitrate: int = 24000,
    ) -> Dict[str, Any]:
        """Encode 16 kHz PCM into 20ms Opus frames (via PyAV) and stream over `/stream?encoding=opus`."""
        import websockets  # type: ignore
        from audio.opus_codec import OpusFrameEncoder

        enc = OpusFrameEncoder(sample_rate=48000, bitrate=bitrate, frame_ms=20)
        packets: List[bytes] = []
        for i in range(0, len(samples_16k), 2560):
            packets.extend(enc.encode_pcm16k(samples_16k[i : i + 2560]))
        packets.extend(enc.flush())

        url = self.ws_url
        if "encoding=" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}encoding=opus&sample_rate=48000"

        final_msg: Dict[str, Any] = {}
        async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
            for idx, pkt in enumerate(packets):
                await ws.send(pkt)
                if idx % 8 == 7 or idx == len(packets) - 1:
                    try:
                        while True:
                            raw = await asyncio.wait_for(ws.recv(), timeout=0.25)
                            msg = json.loads(raw)
                            if msg.get("type") == "partial_stable" and on_partial:
                                on_partial(msg)
                            elif msg.get("type") == "final":
                                final_msg = msg
                                if on_final:
                                    on_final(msg)
                    except asyncio.TimeoutError:
                        pass

            if not final_msg:
                await ws.send("commit")
                for _ in range(25):
                    raw = await asyncio.wait_for(ws.recv(), timeout=45.0)
                    msg = json.loads(raw)
                    if msg.get("type") == "final":
                        final_msg = msg
                        if on_final:
                            on_final(msg)
                        break

            await ws.send("close")
        return final_msg


def run_live_microphone_session(
    plugin: AdaptiveSTTPluginClient,
    on_final: Callable[[Dict[str, Any]], None],
    on_partial: Optional[Callable[[Dict[str, Any]], None]] = None,
    barge_in_tts: bool = True,
    device_index: Optional[int] = None,
) -> None:
    """Capture 16kHz mono microphone audio with biometric-gated barge-in and automatic WS reconnect."""
    import sounddevice as sd
    import websockets  # type: ignore

    async def _loop() -> None:
        q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)
        loop = asyncio.get_running_loop()

        def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            pcm = (np.clip(indata[:, 0], -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            if not q.full():
                loop.call_soon_threadsafe(q.put_nowait, pcm)

        backoff = 0.5
        with sd.InputStream(samplerate=16000, channels=1, blocksize=6400, dtype="float32", device=device_index, callback=callback):
            while True:
                try:
                    async with websockets.connect(plugin.ws_url, max_size=8 * 1024 * 1024) as ws:
                        backoff = 0.5
                        while True:
                            pcm = await q.get()
                            await ws.send(pcm)
                            try:
                                raw = await asyncio.wait_for(ws.recv(), timeout=0.05)
                                msg = json.loads(raw)
                                if msg.get("type") == "partial_stable":
                                    cg = msg.get("capture_gate") or {}
                                    # Biometric-gated barge-in: only interrupt TTS when verified owner voice is active!
                                    if barge_in_tts and cg.get("active") and msg.get("provisional_text"):
                                        plugin.interrupt_tts_daemon()
                                    if on_partial:
                                        on_partial(msg)
                                elif msg.get("type") == "final":
                                    on_final(msg)
                            except asyncio.TimeoutError:
                                continue
                except Exception:
                    await asyncio.sleep(backoff)
                    backoff = min(8.0, backoff * 2.0)

    asyncio.run(_loop())
