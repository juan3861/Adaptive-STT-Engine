"""Live Windows WASAPI Loopback Ring Buffer for Real-Time NLMS AEC.

Captures system playback audio (music, YouTube, TTS) in a background daemon thread
only when explicitly started (opt-in toggle), resampling continuously into a
16 kHz mono ring buffer so cancel_acoustic_echo_nlms can subtract PC audio in real time.
"""
from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np
import scipy.signal as signal


class LiveWasapiLoopbackBuffer:
    """Thread-safe 16 kHz mono circular buffer backed by pyaudiowpatch WASAPI loopback."""

    def __init__(self, max_seconds: float = 20.0) -> None:
        self._max_samples = int(16000 * max_seconds)
        self._buf = np.zeros(self._max_samples, dtype=np.float32)
        self._write_pos = 0
        self._filled = 0
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active = False
        self._device_name = ""
        self._last_write_ts: float = 0.0
        self._total_samples: int = 0
        self._last_rms_dbfs: float = -120.0
        self._device_index: Optional[int] = None

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def last_rms_dbfs(self) -> float:
        return self._last_rms_dbfs

    @property
    def total_samples_captured(self) -> int:
        return self._total_samples

    @property
    def last_write_age_sec(self) -> float:
        if self._last_write_ts <= 0.0:
            return float("inf")
        return max(0.0, time.monotonic() - self._last_write_ts)

    def start(self, device_index: Optional[int] = None) -> bool:
        with self._lock:
            if self._active:
                return True
            self._device_index = device_index
            self._stop_ev.clear()
            self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="wasapi-loopback-aec")
            self._thread.start()
        # Wait briefly for stream open confirmation
        for _ in range(15):
            if self._active or self._stop_ev.is_set():
                break
            self._stop_ev.wait(0.05)
        return self._active

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self._active = False

    def _append_16k(self, chunk_16k: np.ndarray) -> None:
        n = len(chunk_16k)
        if n == 0:
            return
        rms_db = round(20.0 * float(np.log10(np.sqrt(np.mean(chunk_16k**2) + 1e-12))), 2)
        with self._lock:
            if n >= self._max_samples:
                self._buf[:] = chunk_16k[-self._max_samples :]
                self._write_pos = 0
                self._filled = self._max_samples
            else:
                end = self._write_pos + n
                if end <= self._max_samples:
                    self._buf[self._write_pos : end] = chunk_16k
                else:
                    first = self._max_samples - self._write_pos
                    self._buf[self._write_pos :] = chunk_16k[:first]
                    self._buf[: n - first] = chunk_16k[first:]
                self._write_pos = end % self._max_samples
                self._filled = min(self._max_samples, self._filled + n)
            self._last_write_ts = time.monotonic()
            self._total_samples += n
            self._last_rms_dbfs = rms_db

    def _read_tail_locked(self, total_wanted: int) -> np.ndarray:
        avail = min(total_wanted, self._filled)
        if avail <= 0:
            return np.zeros(total_wanted, dtype=np.float32)
        start = (self._write_pos - avail) % self._max_samples
        if start < self._write_pos:
            out = self._buf[start : self._write_pos].copy()
        else:
            out = np.concatenate([self._buf[start:], self._buf[: self._write_pos]]).astype(np.float32)
        if len(out) < total_wanted:
            out = np.pad(out, (total_wanted - len(out), 0))
        return out

    def get_recent_reference(self, n_samples: int, max_age_sec: float = 0.6) -> Optional[np.ndarray]:
        """Return the latest `n_samples` of 16 kHz mono playback reference audio."""
        if not self._active or n_samples <= 0:
            return None
        with self._lock:
            if self._last_write_ts <= 0.0 or (time.monotonic() - self._last_write_ts) > max_age_sec:
                return np.zeros(n_samples, dtype=np.float32)
            if min(n_samples, self._filled) < 160:
                return None
            return self._read_tail_locked(n_samples)

    def get_reference_history(
        self, n_samples: int, lookback_samples: int = 5600, max_age_sec: float = 0.6
    ) -> Optional[np.ndarray]:
        """Return `n_samples + lookback_samples` of fresh reference audio for cross-correlation delay tracking."""
        if not self._active or n_samples <= 0:
            return None
        total_wanted = n_samples + max(0, int(lookback_samples))
        with self._lock:
            if self._last_write_ts <= 0.0 or (time.monotonic() - self._last_write_ts) > max_age_sec:
                return None
            if self._filled < max(160, n_samples):
                return None
            return self._read_tail_locked(total_wanted)

    def _capture_loop(self) -> None:
        try:
            import pyaudiowpatch as pyaudio  # type: ignore
        except Exception:
            self._stop_ev.set()
            return

        p = None
        stream = None
        try:
            p = pyaudio.PyAudio()
            if self._device_index is not None:
                dev = p.get_device_info_by_index(int(self._device_index))
            else:
                wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
                dev = p.get_device_info_by_index(int(wasapi_info["defaultOutputDevice"]))
                loopbacks = list(p.get_loopback_device_info_generator())
                if not dev.get("isLoopbackDevice", False):
                    for lb in loopbacks:
                        if dev["name"] in lb["name"]:
                            dev = lb
                            break
                # Virtual mixers (e.g. Voicemeeter VAIO / Oculus) often yield empty WASAPI loopback streams;
                # auto-prefer a real physical hardware speaker loopback when available.
                virtual_kw = ("voicemeeter", "virtual", "oculus", "cable")
                if any(k in str(dev.get("name", "")).lower() for k in virtual_kw):
                    phys = next(
                        (lb for lb in loopbacks if not any(k in str(lb.get("name", "")).lower() for k in virtual_kw)),
                        None,
                    )
                    if phys is not None:
                        dev = phys
            sr = int(dev["defaultSampleRate"])
            ch = max(1, int(dev["maxInputChannels"]))
            self._device_name = str(dev["name"])
            frames_per_buf = max(256, int(sr * 0.02))  # 20ms chunks for low-jitter AEC tracking

            stream = p.open(
                format=pyaudio.paFloat32,
                channels=ch,
                rate=sr,
                input=True,
                input_device_index=int(dev["index"]),
                frames_per_buffer=frames_per_buf,
            )
            self._active = True
            while not self._stop_ev.is_set():
                try:
                    raw = stream.read(frames_per_buf, exception_on_overflow=False)
                except Exception:
                    continue
                arr = np.frombuffer(raw, dtype=np.float32)
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                if sr != 16000 and len(arr) > 16:
                    gcd = int(np.gcd(sr, 16000))
                    arr = signal.resample_poly(arr, 16000 // gcd, sr // gcd, window=("kaiser", 10.0)).astype(np.float32)
                self._append_16k(arr)
        except Exception:
            pass
        finally:
            self._active = False
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if p is not None:
                try:
                    p.terminate()
                except Exception:
                    pass
            self._stop_ev.set()
