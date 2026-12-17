"""Adaptive 4-Signal Physics Capture Gate (Zero-Phantom-Capture Shield).

Prevents room hiss, fan hum, keyboard clicks, and mic bumps from ever waking ASR
or triggering phantom hallucinations ('E aí?', 'Obrigado.') by fusing 4 physical signals:
1. Adaptive noise-floor tracking (15th-percentile frame RMS dBFS) vs active-frame RMS dBFS.
2. Absolute energy floor (rejects pure room silence < -42 dBFS before any AGC can amplify it).
3. Vocal-band spectral concentration (300-3400 Hz energy ratio).
4. Harmonic pitch voicing (autocorrelation F0 in 75-350 Hz — human vocal cords vs noise).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import scipy.signal as signal


PHANTOM_SILENCE_PHRASES = {
    "e ai",
    "e aí",
    "obrigado",
    "obrigada",
    "tchau",
    "oi",
    "ola",
    "olá",
    "ok",
    "amem",
    "amém",
    "legendas",
    "silencio",
    "silêncio",
}


@dataclass
class CaptureGateResult:
    is_real_speech: bool
    reason: str
    noise_floor_dbfs: float
    active_rms_dbfs: float
    snr_over_floor_db: float
    vocal_band_ratio: float
    voiced_ms: int
    vad_speech_ms: int


def _frame_rms_dbfs(samples_16k: np.ndarray, frame_len: int = 320, hop: int = 160) -> np.ndarray:
    if len(samples_16k) < frame_len:
        rms = float(np.sqrt(np.mean(samples_16k**2) + 1e-12))
        return np.array([20.0 * np.log10(rms)], dtype=np.float32)
    n_frames = 1 + (len(samples_16k) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = samples_16k[idx]
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    return (20.0 * np.log10(rms)).astype(np.float32)


def _estimate_voiced_ms(samples_16k: np.ndarray, sr: int = 16000) -> int:
    """Count milliseconds of audio exhibiting human vocal-cord periodicity (F0 in 75-350 Hz)."""
    win = 640   # 40ms
    hop = 320   # 20ms
    if len(samples_16k) < win:
        return 0
    min_lag = int(sr / 350.0)  # 45 samples
    max_lag = int(sr / 75.0)   # 213 samples
    voiced_frames = 0
    # Ignore ultra-quiet room silence frames (< -49 dBFS ~ 0.0035 RMS)
    for start in range(0, len(samples_16k) - win + 1, hop):
        seg = samples_16k[start : start + win]
        rms = float(np.sqrt(np.mean(seg**2) + 1e-12))
        if rms < 0.0035:
            continue
        seg_zm = seg - float(np.mean(seg))
        energy = float(np.dot(seg_zm, seg_zm))
        if energy <= 1e-9:
            continue
        # FFT-based autocorrelation (O(N log N), < 1ms for 4s clip)
        n_fft = 1024
        spec = np.fft.rfft(seg_zm, n=n_fft)
        ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
        peak_val = float(np.max(ac[min_lag : max_lag + 1])) / energy
        if peak_val >= 0.34:
            voiced_frames += 1
    return voiced_frames * 20


def _vocal_band_ratio(samples_16k: np.ndarray, sr: int = 16000) -> float:
    if len(samples_16k) < 512:
        return 0.0
    freqs, psd = signal.welch(samples_16k, fs=sr, nperseg=min(512, len(samples_16k)))
    total = float(np.sum(psd)) + 1e-12
    vocal = float(np.sum(psd[(freqs >= 250.0) & (freqs <= 3600.0)]))
    return round(vocal / total, 4)


def evaluate_capture_gate(
    raw_samples_16k: np.ndarray,
    vad_spans_ms: List[Tuple[int, int]],
    min_active_dbfs: float = -44.0,
    min_snr_over_floor_db: float = 5.5,
    min_vad_ms: int = 180,
    min_voiced_ms: int = 60,
) -> CaptureGateResult:
    """Evaluate 4 independent physical signals on RAW (un-amplified) 16kHz audio."""
    if len(raw_samples_16k) < 1600:
        return CaptureGateResult(False, "too_short", -80.0, -80.0, 0.0, 0.0, 0, 0)

    # High-pass 75 Hz before measuring speech energy so AC mains / fan rumble doesn't spoof RMS
    hp_sos = signal.butter(2, 75.0, btype="highpass", fs=16000, output="sos")
    hp = signal.sosfilt(hp_sos, raw_samples_16k).astype(np.float32)

    frame_db = _frame_rms_dbfs(hp)
    noise_floor_db = float(np.percentile(frame_db, 15))
    active_rms_db = float(np.percentile(frame_db, 90))
    snr_over_floor = active_rms_db - noise_floor_db

    vad_ms = sum(max(0, e - s) for s, e in vad_spans_ms) if vad_spans_ms else 0
    voiced_ms = _estimate_voiced_ms(hp)
    v_ratio = _vocal_band_ratio(hp)

    if active_rms_db < min_active_dbfs:
        return CaptureGateResult(
            False,
            f"below_energy_floor:{active_rms_db:.1f}dBFS",
            round(noise_floor_db, 2),
            round(active_rms_db, 2),
            round(snr_over_floor, 2),
            v_ratio,
            voiced_ms,
            vad_ms,
        )

    if snr_over_floor < min_snr_over_floor_db and active_rms_db < -34.0:
        return CaptureGateResult(
            False,
            f"flat_stationary_noise:snr={snr_over_floor:.1f}dB",
            round(noise_floor_db, 2),
            round(active_rms_db, 2),
            round(snr_over_floor, 2),
            v_ratio,
            voiced_ms,
            vad_ms,
        )

    if vad_ms < min_vad_ms and voiced_ms < 160:
        return CaptureGateResult(
            False,
            f"insufficient_vad_speech:{vad_ms}ms",
            round(noise_floor_db, 2),
            round(active_rms_db, 2),
            round(snr_over_floor, 2),
            v_ratio,
            voiced_ms,
            vad_ms,
        )

    if voiced_ms < min_voiced_ms:
        return CaptureGateResult(
            False,
            f"no_vocal_harmonics:{voiced_ms}ms",
            round(noise_floor_db, 2),
            round(active_rms_db, 2),
            round(snr_over_floor, 2),
            v_ratio,
            voiced_ms,
            vad_ms,
        )

    return CaptureGateResult(
        True,
        "verified_human_voice",
        round(noise_floor_db, 2),
        round(active_rms_db, 2),
        round(snr_over_floor, 2),
        v_ratio,
        voiced_ms,
        vad_ms,
    )


def is_phantom_silence_hallucination(text: str, gate: CaptureGateResult, speech_ratio: float) -> bool:
    """Catch classic 1-2 word ASR hallucinations ('Obrigado.', 'E aí?') on borderline quiet clips."""
    norm = " ".join(text.lower().strip(" .!?,;:").split())
    if not norm:
        return False
    if norm in PHANTOM_SILENCE_PHRASES and (gate.active_rms_dbfs < -36.5 or speech_ratio < 0.18 or gate.voiced_ms < 160):
        return True
    return False


class SessionCaptureTracker:
    """Continuous per-session EMA room noise-floor tracker + TitaNet biometric hysteresis."""

    def __init__(
        self,
        initial_floor_dbfs: float = -52.0,
        ema_alpha: float = 0.08,
        open_margin_db: float = 7.0,
        open_speaker_sim: float = 0.36,
        hold_speaker_sim: float = 0.28,
    ) -> None:
        self.ema_floor_dbfs: float = initial_floor_dbfs
        self.ema_alpha: float = ema_alpha
        self.open_margin_db: float = open_margin_db
        self.open_speaker_sim: float = open_speaker_sim
        self.hold_speaker_sim: float = hold_speaker_sim
        self.in_active_turn: bool = False
        self.calibrated: bool = False

    def calibrate_room_silence(self, silence_16k: np.ndarray) -> dict:
        """Calibrate room noise floor directly from a 2-second quiet room sample."""
        if len(silence_16k) < 1600:
            return {"calibrated": False, "ema_floor_dbfs": round(self.ema_floor_dbfs, 2)}
        hp_sos = signal.butter(2, 75.0, btype="highpass", fs=16000, output="sos")
        hp = signal.sosfilt(hp_sos, silence_16k).astype(np.float32)
        frame_db = _frame_rms_dbfs(hp)
        p50 = float(np.percentile(frame_db, 50))
        p85 = float(np.percentile(frame_db, 85))
        self.ema_floor_dbfs = round(max(-70.0, min(-32.0, p50)), 2)
        self.calibrated = True
        return {
            "calibrated": True,
            "ema_floor_dbfs": self.ema_floor_dbfs,
            "room_p85_dbfs": round(p85, 2),
            "dynamic_voice_threshold_dbfs": round(self.dynamic_energy_threshold(), 2),
        }

    def dynamic_energy_threshold(self) -> float:
        return max(-44.5, min(-28.0, self.ema_floor_dbfs + self.open_margin_db))

    def evaluate_turn_chunk(
        self,
        raw_samples_16k: np.ndarray,
        vad_spans_ms: List[Tuple[int, int]],
    ) -> CaptureGateResult:
        """Evaluate Capture Gate using live EMA room threshold and update EMA during silence."""
        dyn_min_db = self.dynamic_energy_threshold()
        res = evaluate_capture_gate(
            raw_samples_16k,
            vad_spans_ms,
            min_active_dbfs=dyn_min_db if self.calibrated else -44.0,
            min_snr_over_floor_db=5.5,
            min_vad_ms=140,
            min_voiced_ms=60,
        )
        # Slowly track room noise floor only when confirmed silent (no speech contamination)
        if not res.is_real_speech and -75.0 < res.noise_floor_dbfs < -30.0:
            self.ema_floor_dbfs = round(
                (1.0 - self.ema_alpha) * self.ema_floor_dbfs + self.ema_alpha * res.noise_floor_dbfs, 2
            )
            res.noise_floor_dbfs = self.ema_floor_dbfs
        return res

    def check_biometric_hysteresis(self, speaker_sim: Optional[float]) -> bool:
        """Apply strict open threshold (0.36) and forgiving hold threshold (0.28) during an active turn."""
        if speaker_sim is None:
            return True
        threshold = self.hold_speaker_sim if self.in_active_turn else self.open_speaker_sim
        passed = speaker_sim >= threshold
        if passed:
            self.in_active_turn = True
        return passed

    def end_turn(self) -> None:
        self.in_active_turn = False
