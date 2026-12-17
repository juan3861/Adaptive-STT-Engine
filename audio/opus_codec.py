"""Native Opus Frame Codec & Universal In-Memory Audio Decoder (PyAV + Kaiser Resampling).

Provides RFC 6716 Opus packet encoding/decoding for low-bandwidth WAN WebSocket streaming
and universal zero-copy in-RAM container decoding (WAV/FLAC/OGG/OPUS/WEBM/MP3/M4A).
"""
from __future__ import annotations

import io
from fractions import Fraction
from typing import List

import numpy as np
import scipy.signal as signal
import soundfile as sf

try:
    import av  # type: ignore

    _HAS_AV = True
except Exception:
    av = None  # type: ignore
    _HAS_AV = False


def is_opus_available() -> bool:
    if not _HAS_AV:
        return False
    try:
        av.Codec("opus", "r")
        av.Codec("libopus", "w")
        return True
    except Exception:
        return False


class OpusFrameEncoder:
    """Encodes 16 kHz mono float32 PCM into exact RFC 6716 Opus packets (default 20ms @ 48 kHz)."""

    def __init__(self, sample_rate: int = 48000, bitrate: int = 24000, frame_ms: int = 20) -> None:
        if not _HAS_AV:
            raise RuntimeError("PyAV (`av`) is required for Opus encoding.")
        self.sample_rate = int(sample_rate)
        self.bitrate = int(bitrate)
        self.frame_ms = int(frame_ms)
        self._frame_samples = max(120, int(round(self.sample_rate * self.frame_ms / 1000.0)))

        self._ctx = av.CodecContext.create("libopus", "w")
        self._ctx.sample_rate = self.sample_rate
        self._ctx.layout = "mono"
        self._ctx.format = "s16"
        self._ctx.bit_rate = self.bitrate
        self._ctx.time_base = Fraction(1, self.sample_rate)
        self._ctx.options = {"application": "voip"}
        self._ctx.open()

        self._resampler = av.AudioResampler(format="s16", layout="mono", rate=self.sample_rate)
        self._pcm_buf = np.zeros(0, dtype=np.int16)
        self._pts = 0
        self._in_pts = 0

    def _encode_buffered(self, pad_last: bool = False) -> List[bytes]:
        packets: List[bytes] = []
        if pad_last and 0 < len(self._pcm_buf) < self._frame_samples:
            pad_len = self._frame_samples - len(self._pcm_buf)
            self._pcm_buf = np.concatenate([self._pcm_buf, np.zeros(pad_len, dtype=np.int16)])

        while len(self._pcm_buf) >= self._frame_samples:
            chunk = self._pcm_buf[: self._frame_samples]
            self._pcm_buf = self._pcm_buf[self._frame_samples :]
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(chunk.reshape(1, -1), dtype=np.int16),
                format="s16",
                layout="mono",
            )
            frame.sample_rate = self.sample_rate
            frame.pts = self._pts
            frame.time_base = Fraction(1, self.sample_rate)
            self._pts += self._frame_samples
            for pkt in self._ctx.encode(frame):
                packets.append(bytes(pkt))
        return packets

    def encode_pcm16k(self, samples_16k: np.ndarray) -> List[bytes]:
        if len(samples_16k) == 0:
            return []
        pcm16 = np.clip(samples_16k.astype(np.float32), -0.99, 0.99)
        in_i16 = np.ascontiguousarray((pcm16 * 32767.0).astype(np.int16).reshape(1, -1))
        in_frame = av.AudioFrame.from_ndarray(in_i16, format="s16", layout="mono")
        in_frame.sample_rate = 16000
        in_frame.pts = self._in_pts
        in_frame.time_base = Fraction(1, 16000)
        self._in_pts += len(pcm16)

        resampled = self._resampler.resample(in_frame)
        chunks = [rf.to_ndarray().reshape(-1).astype(np.int16) for rf in resampled if rf.samples > 0]
        if chunks:
            self._pcm_buf = np.concatenate([self._pcm_buf, *chunks])
        return self._encode_buffered(pad_last=False)

    def flush(self) -> List[bytes]:
        packets = self._encode_buffered(pad_last=True)
        try:
            for pkt in self._ctx.encode(None):
                packets.append(bytes(pkt))
        except Exception:
            pass
        self._pcm_buf = np.zeros(0, dtype=np.int16)
        return packets


class OpusFrameDecoder:
    """Decodes raw RFC 6716 Opus packets into 16 kHz mono float32 PCM."""

    def __init__(self, input_sample_rate: int = 48000) -> None:
        if not _HAS_AV:
            raise RuntimeError("PyAV (`av`) is required for Opus decoding.")
        self.input_sample_rate = int(input_sample_rate)
        self._ctx = av.CodecContext.create("opus", "r")
        self._ctx.sample_rate = self.input_sample_rate
        self._ctx.layout = "mono"
        self._ctx.open()
        self._resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        self._last_good_pcm: np.ndarray = np.zeros(320, dtype=np.float32)
        self.packets_decoded: int = 0
        self.plc_frames_generated: int = 0

    def decode_plc(self, frame_ms: int = 20) -> np.ndarray:
        """Packet Loss Concealment without flushing FFmpeg CodecContext (never call decode(None)!)."""
        target_len = max(160, int(round(16000 * frame_ms / 1000.0)))
        self.plc_frames_generated += 1
        tail = self._last_good_pcm
        if len(tail) < target_len:
            tail = np.tile(tail, int(np.ceil(target_len / max(1, len(tail)))))[:target_len]
        else:
            tail = tail[:target_len]
        # Cosine-tapered 0.55x attenuation preserves speech envelope smoothly across 20ms drops
        fade = np.linspace(0.65, 0.35, len(tail), dtype=np.float32)
        plc_out = np.ascontiguousarray((tail * fade).astype(np.float32))
        self._last_good_pcm = plc_out
        return plc_out

    def decode_packet(self, packet_bytes: bytes) -> np.ndarray:
        if not packet_bytes or packet_bytes == b"__PLC__":
            return self.decode_plc()
        try:
            pkt = av.Packet(packet_bytes)
            frames = self._ctx.decode(pkt)
        except Exception:
            return self.decode_plc()

        out_parts: List[np.ndarray] = []
        for frm in frames:
            for rf in self._resampler.resample(frm):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                if len(arr) > 0:
                    out_parts.append(arr)
        if not out_parts:
            return np.zeros(0, dtype=np.float32)
        out = np.ascontiguousarray(np.concatenate(out_parts), dtype=np.float32)
        self.packets_decoded += 1
        if len(out) >= 160:
            self._last_good_pcm = out[-min(len(out), 320) :].copy()
        return out


def encode_pcm16k_to_ogg_opus(samples_16k: np.ndarray, bitrate: int = 24000) -> bytes:
    """Encode 16 kHz float32 PCM to an in-memory Ogg/Opus container (zero disk I/O)."""
    if not _HAS_AV:
        raise RuntimeError("PyAV (`av`) is required for Ogg/Opus container encoding.")
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        stream.bit_rate = int(bitrate)
        stream.options = {"application": "voip"}

        resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)
        pcm = np.clip(samples_16k.astype(np.float32), -0.99, 0.99)
        in_i16 = np.ascontiguousarray((pcm * 32767.0).astype(np.int16).reshape(1, -1))
        in_frame = av.AudioFrame.from_ndarray(in_i16, format="s16", layout="mono")
        in_frame.sample_rate = 16000
        in_frame.pts = 0
        in_frame.time_base = Fraction(1, 16000)

        parts = [rf.to_ndarray().reshape(-1).astype(np.int16) for rf in resampler.resample(in_frame)]
        merged = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
        frame_samples = 960  # 20ms @ 48 kHz
        rem = len(merged) % frame_samples
        if rem != 0:
            merged = np.concatenate([merged, np.zeros(frame_samples - rem, dtype=np.int16)])

        pts = 0
        for i in range(0, len(merged), frame_samples):
            chunk = np.ascontiguousarray(merged[i : i + frame_samples].reshape(1, -1), dtype=np.int16)
            frm = av.AudioFrame.from_ndarray(chunk, format="s16", layout="mono")
            frm.sample_rate = 48000
            frm.pts = pts
            frm.time_base = Fraction(1, 48000)
            pts += frame_samples
            for pkt in stream.encode(frm):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return buf.getvalue()


def decode_any_audio_bytes_to_16k(raw_bytes: bytes) -> np.ndarray:
    """Decode WAV/FLAC/OGG/OPUS/WEBM/MP3/M4A bytes directly in RAM to 16 kHz mono float32."""
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32)
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1).astype(np.float32)
        if len(data) > 0:
            data = (data - float(np.mean(data))).astype(np.float32)
        if sr != 16000 and len(data) > 16:
            gcd = int(np.gcd(sr, 16000))
            data = signal.resample_poly(data, 16000 // gcd, sr // gcd, window=("kaiser", 10.0)).astype(np.float32)
        return np.ascontiguousarray(data, dtype=np.float32)
    except Exception:
        if not _HAS_AV:
            raise

    with av.open(io.BytesIO(raw_bytes)) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found inside uploaded media container.")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        parts: List[np.ndarray] = []
        for frm in container.decode(audio_stream):
            for rf in resampler.resample(frm):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                if len(arr) > 0:
                    parts.append(arr)
        for rf in resampler.resample(None):
            arr = rf.to_ndarray().reshape(-1).astype(np.float32)
            if len(arr) > 0:
                parts.append(arr)
    if not parts:
        return np.zeros(0, dtype=np.float32)
    data = np.concatenate(parts).astype(np.float32)
    if len(data) > 0:
        data = (data - float(np.mean(data))).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)
