"""Industrial Acoustic Echo Cancellation (AEC) — C++ WebRTC AEC3 (10ms) + NLMS Fallback (v6.0).

Primary Engine: Google WebRTC Audio Processing Module (`pywebrtc_audio.EchoCanceller`, C++ native)
operating on strict `10 ms` frames (`160` samples @ `16 kHz` mono) with automatic acoustic propagation
delay alignment (`stream_delay_ms`), double-talk protection, and nonlinear residual echo suppression.

Fallback Engine: Frequency-Domain Block NLMS (`cancel_acoustic_echo_nlms`) if `pywebrtc_audio` is absent.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import scipy.signal as signal

try:
    import pywebrtc_audio  # type: ignore

    _HAS_WEBRTC_AEC3 = True
except Exception:
    pywebrtc_audio = None  # type: ignore
    _HAS_WEBRTC_AEC3 = False


def is_webrtc_aec3_available() -> bool:
    return _HAS_WEBRTC_AEC3


class WebRTCAEC3StreamSession:
    """Stateful 10ms frame-by-frame C++ WebRTC AEC3 session for live WebSocket / microphone streaming."""

    FRAME_SAMPLES = 160  # 10ms @ 16 kHz

    def __init__(self, stream_delay_ms: int = 20) -> None:
        self._delay_ms = max(0, min(300, int(stream_delay_ms)))
        self._tracked_lag_samples: int = max(0, int(round(self._delay_ms * 16.0)))
        self._lag_locked: bool = False
        self._ec = (
            pywebrtc_audio.EchoCanceller(
                sample_rate=16000, num_channels=1, stream_delay_ms=self._delay_ms
            )
            if _HAS_WEBRTC_AEC3
            else None
        )
        self._ec_aligned = (
            pywebrtc_audio.EchoCanceller(
                sample_rate=16000, num_channels=1, stream_delay_ms=0
            )
            if _HAS_WEBRTC_AEC3
            else None
        )

    @property
    def tracked_delay_ms(self) -> float:
        return round(self._tracked_lag_samples / 16.0, 2)

    def reset(self) -> None:
        self._lag_locked = False
        if self._ec is not None:
            self._ec.reset()
        if self._ec_aligned is not None:
            self._ec_aligned.reset()

    def process_chunk_with_history(
        self,
        mic_16k: np.ndarray,
        ref_history_16k: np.ndarray,
        max_delay_samples: int = 5600,
    ) -> Tuple[np.ndarray, float, float]:
        """Track variable speaker-to-mic delay via normalized FFT cross-correlation and run 10ms WebRTC AEC3."""
        L = len(mic_16k)
        H = len(ref_history_16k)
        if L < self.FRAME_SAMPLES or H < L:
            return mic_16k.copy(), 0.0, self.tracked_delay_ms

        mic = np.ascontiguousarray(mic_16k, dtype=np.float32)
        ref_hist = np.ascontiguousarray(ref_history_16k, dtype=np.float32)
        mic_rms = float(np.sqrt(np.mean(mic**2) + 1e-12))
        ref_rms = float(np.sqrt(np.mean(ref_hist**2) + 1e-12))
        if ref_rms < 1e-4:
            return mic_16k.copy(), 0.0, self.tracked_delay_ms

        max_lag = min(H - L, max(0, int(max_delay_samples)))
        prev_lag = self._tracked_lag_samples
        was_locked = self._lag_locked
        if max_lag > 0 and mic_rms >= 0.006:
            ref_search = ref_hist[H - L - max_lag : H]
            corr = signal.fftconvolve(ref_search, mic[::-1], mode="valid")
            best_idx = int(np.argmax(np.abs(corr)))
            best_lag = max_lag - best_idx
            seg = ref_search[best_idx : best_idx + L]
            seg_rms = float(np.sqrt(np.mean(seg**2) + 1e-12))
            mic_norm = float(np.linalg.norm(mic)) + 1e-9
            seg_norm = float(np.linalg.norm(seg)) + 1e-9
            norm_corr = abs(float(corr[best_idx])) / (mic_norm * seg_norm)
            if seg_rms >= 0.006:
                if not was_locked and norm_corr >= 0.28:
                    self._tracked_lag_samples = int(best_lag)
                    self._lag_locked = True
                elif was_locked:
                    diff = abs(best_lag - self._tracked_lag_samples)
                    if diff <= 16 and norm_corr >= 0.45:
                        self._tracked_lag_samples = int(round(0.8 * self._tracked_lag_samples + 0.2 * best_lag))
                    elif diff > 48 and norm_corr >= 0.65:
                        self._tracked_lag_samples = int(best_lag)

        lag = min(max(0, self._tracked_lag_samples), H - L)
        if not self._lag_locked and mic_rms < 0.006:
            return mic.copy(), 0.0, self.tracked_delay_ms
        if self._ec_aligned is not None and ((not was_locked and self._lag_locked) or abs(lag - prev_lag) > 48):
            self._ec_aligned.reset()
        aligned_ref = np.ascontiguousarray(ref_hist[H - L - lag : H - lag], dtype=np.float32)
        if self._ec_aligned is None:
            cleaned, erle_db = cancel_acoustic_echo_nlms(mic, aligned_ref)
            return cleaned, erle_db, self.tracked_delay_ms

        n_full = (L // self.FRAME_SAMPLES) * self.FRAME_SAMPLES
        out_frames = [
            self._ec_aligned.process(mic[i : i + self.FRAME_SAMPLES], aligned_ref[i : i + self.FRAME_SAMPLES])
            for i in range(0, n_full, self.FRAME_SAMPLES)
        ]
        cleaned = np.concatenate(out_frames).astype(np.float32) if out_frames else mic[:n_full].copy()
        if n_full < L:
            cleaned = np.concatenate([cleaned, mic[n_full:].astype(np.float32)])

        eval_start = min(n_full // 2, 7200)
        rms_before = float(np.sqrt(np.mean(mic[eval_start:n_full] ** 2) + 1e-12))
        rms_after = float(np.sqrt(np.mean(cleaned[eval_start:n_full] ** 2) + 1e-12))
        erle_db = round(max(0.0, 20.0 * float(np.log10(rms_before / max(1e-7, rms_after)))), 2)
        return np.clip(cleaned, -0.99, 0.99), erle_db, self.tracked_delay_ms

    def process_chunk(self, mic_16k: np.ndarray, ref_16k: np.ndarray) -> Tuple[np.ndarray, float]:
        """Cancel far-end speaker echo from mic_16k in continuous 10ms C++ WebRTC AEC3 frames."""
        if self._ec is None:
            return cancel_acoustic_echo_nlms(mic_16k, ref_16k)

        n = min(len(mic_16k), len(ref_16k))
        if n < self.FRAME_SAMPLES:
            return mic_16k.copy(), 0.0

        mic = np.ascontiguousarray(mic_16k[:n], dtype=np.float32)
        ref = np.ascontiguousarray(ref_16k[:n], dtype=np.float32)
        if float(np.sqrt(np.mean(ref**2))) < 1e-4:
            return mic_16k.copy(), 0.0

        n_full = (n // self.FRAME_SAMPLES) * self.FRAME_SAMPLES
        out_frames = [
            self._ec.process(mic[i : i + self.FRAME_SAMPLES], ref[i : i + self.FRAME_SAMPLES])
            for i in range(0, n_full, self.FRAME_SAMPLES)
        ]
        cleaned = np.concatenate(out_frames).astype(np.float32) if out_frames else mic[:n_full].copy()
        if n_full < len(mic_16k):
            cleaned = np.concatenate([cleaned, mic_16k[n_full:].astype(np.float32)])

        # Compute converged steady-state ERLE (dB) after initial 450ms WebRTC AEC3 broadband delay convergence
        eval_start = min(n_full // 2, 7200)
        rms_before = float(np.sqrt(np.mean(mic[eval_start:n_full] ** 2) + 1e-12))
        rms_after = float(np.sqrt(np.mean(cleaned[eval_start:n_full] ** 2) + 1e-12))
        erle_db = round(max(0.0, 20.0 * float(np.log10(rms_before / max(1e-7, rms_after)))), 2)
        return np.clip(cleaned, -0.99, 0.99), erle_db


def cancel_acoustic_echo_webrtc_or_nlms(
    mic_16k: np.ndarray,
    ref_16k: np.ndarray,
    max_delay_samples: int = 2400,
) -> Tuple[np.ndarray, float]:
    """Cancel reference playback echo using C++ WebRTC AEC3 (10ms frames + coarse delay sync) or NLMS fallback."""
    n = min(len(mic_16k), len(ref_16k))
    if n < 640:
        return mic_16k.copy(), 0.0

    mic = np.ascontiguousarray(mic_16k[:n], dtype=np.float32)
    ref = np.ascontiguousarray(ref_16k[:n], dtype=np.float32)
    if float(np.sqrt(np.mean(ref**2))) < 1e-4:
        return mic_16k.copy(), 0.0

    if not _HAS_WEBRTC_AEC3:
        return cancel_acoustic_echo_nlms(mic_16k, ref_16k, max_delay_samples=max_delay_samples)

    # Coarse acoustic delay alignment via FFT cross-correlation (0..150ms speaker-to-mic propagation)
    corr = signal.fftconvolve(mic, ref[::-1], mode="full")
    zero_idx = n - 1
    search_end = min(len(corr), zero_idx + max_delay_samples)
    lag_samples = int(np.argmax(np.abs(corr[zero_idx:search_end])))
    aligned_ref = np.pad(ref, (lag_samples, 0))[:n] if lag_samples > 0 else ref

    ec = pywebrtc_audio.EchoCanceller(sample_rate=16000, num_channels=1, stream_delay_ms=0)
    # Warm-start WebRTC AEC3 adaptive filter for 150ms so frame-0 convergence is immediate even on short 1-2s clips
    warm_len = min(n, 3200)
    warm_full = (warm_len // 160) * 160
    for i in range(0, warm_full, 160):
        ec.process(mic[i : i + 160], aligned_ref[i : i + 160])

    n_full = (n // 160) * 160
    out_frames = [
        ec.process(mic[i : i + 160], aligned_ref[i : i + 160])
        for i in range(0, n_full, 160)
    ]
    cleaned = np.concatenate(out_frames).astype(np.float32)
    if n_full < len(mic_16k):
        cleaned = np.concatenate([cleaned, mic_16k[n_full:].astype(np.float32)])

    rms_before = float(np.sqrt(np.mean(mic[:n_full] ** 2) + 1e-12))
    rms_after = float(np.sqrt(np.mean(cleaned[:n_full] ** 2) + 1e-12))
    erle_db = round(max(0.0, 20.0 * float(np.log10(rms_before / max(1e-7, rms_after)))), 2)
    return np.clip(cleaned, -0.99, 0.99), erle_db


def cancel_acoustic_echo_nlms(
    mic_16k: np.ndarray,
    ref_16k: np.ndarray,
    filter_taps: int = 1024,
    mu: float = 0.35,
    max_delay_samples: int = 2400,
) -> Tuple[np.ndarray, float]:
    """Cancel reference playback echo using C++ WebRTC AEC3 when available, with frequency-domain NLMS fallback."""
    if _HAS_WEBRTC_AEC3 and len(mic_16k) >= 640 and len(ref_16k) >= 640:
        cleaned, erle_db = cancel_acoustic_echo_webrtc_or_nlms(
            mic_16k, ref_16k, max_delay_samples=max_delay_samples
        )
        if erle_db >= 4.0:
            return cleaned, erle_db

    n = min(len(mic_16k), len(ref_16k))
    if n < filter_taps * 2:
        return mic_16k.copy(), 0.0

    mic = mic_16k[:n].astype(np.float32)
    ref = ref_16k[:n].astype(np.float32)
    if float(np.sqrt(np.mean(ref**2))) < 1e-4:
        return mic_16k.copy(), 0.0

    corr = signal.fftconvolve(mic, ref[::-1], mode="full")
    zero_idx = n - 1
    search_end = min(len(corr), zero_idx + max_delay_samples)
    lag = int(np.argmax(np.abs(corr[zero_idx:search_end])))
    aligned_ref = np.pad(ref, (lag, 0))[:n] if lag > 0 else ref

    _, _, z_mic = signal.stft(mic, fs=16000, nperseg=512, noverlap=384)
    _, _, z_ref = signal.stft(aligned_ref, fs=16000, nperseg=512, noverlap=384)

    n_bins, n_frames = z_mic.shape
    w_freq = np.zeros(n_bins, dtype=np.complex64)
    z_err = np.zeros_like(z_mic)
    eps = 1e-8

    for t in range(n_frames):
        x = z_ref[:, t]
        d = z_mic[:, t]
        y_hat = w_freq * x
        e = d - y_hat
        z_err[:, t] = e
        p_x = np.abs(x) ** 2 + eps
        p_e = np.abs(e) ** 2 + eps
        dt_guard = np.clip(p_x / (p_x + 0.5 * p_e), 0.05, 1.0)
        w_freq += (mu * dt_guard * np.conj(x) * e) / (p_x + 1e-4)

    _, cleaned = signal.istft(z_err, fs=16000, nperseg=512, noverlap=384)
    cleaned = cleaned[:n].astype(np.float32)
    if len(mic_16k) > n:
        cleaned = np.concatenate([cleaned, mic_16k[n:]])

    rms_before = float(np.sqrt(np.mean(mic**2) + 1e-12))
    rms_after = float(np.sqrt(np.mean(cleaned[:n] ** 2) + 1e-12))
    erle_db = round(max(0.0, 20.0 * float(np.log10(rms_before / max(1e-7, rms_after)))), 2)
    return np.clip(cleaned, -0.99, 0.99), erle_db


def probe_wasapi_loopback_device() -> Optional[dict]:
    """Locate the active default Windows WASAPI Loopback output device via pyaudiowpatch."""
    try:
        import pyaudiowpatch as pyaudio  # type: ignore

        p = pyaudio.PyAudio()
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = p.get_device_info_by_index(int(wasapi_info["defaultOutputDevice"]))
            loopbacks = list(p.get_loopback_device_info_generator())
            if not default_speakers.get("isLoopbackDevice", False):
                for loopback in loopbacks:
                    if default_speakers["name"] in loopback["name"]:
                        default_speakers = loopback
                        break
            virtual_kw = ("voicemeeter", "virtual", "oculus", "cable")
            if any(k in str(default_speakers.get("name", "")).lower() for k in virtual_kw):
                phys = next(
                    (lb for lb in loopbacks if not any(k in str(lb.get("name", "")).lower() for k in virtual_kw)),
                    None,
                )
                if phys is not None:
                    default_speakers = phys
            return {
                "index": int(default_speakers["index"]),
                "name": str(default_speakers["name"]),
                "sample_rate": int(default_speakers["defaultSampleRate"]),
                "channels": int(default_speakers["maxInputChannels"]),
            }
        finally:
            p.terminate()
    except Exception:
        return None
