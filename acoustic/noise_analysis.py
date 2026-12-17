"""Acoustic Intelligence v2.0: SNR, Interference, Distance Zone (0.5m/1m/3m), and Sound Events."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import scipy.signal as signal

from acoustic.distance_meter import estimate_acoustic_zone
from acoustic.sound_events import NeuralSoundEventDetector
from engine.schemas import AudioMetadata, NoiseEnvironment


def analyze_acoustic_scene(
    segment_id: str,
    raw_audio_path: Path,
    sha256_raw: str,
    samples_16k: np.ndarray,
    speech_spans_ms: List[Tuple[int, int]],
    vad_probs: np.ndarray,
    clean_snr_db: float = 18.0,
    reference_0_5m_dbfs: float = -16.5,
    max_range_meters: float = 3.0,
    sed_detector: Optional[NeuralSoundEventDetector] = None,
) -> AudioMetadata:
    """Classify the acoustic scene, speaker distance zone, and parallel non-speech sound events."""
    sr = 16000
    n = len(samples_16k)
    duration_sec = round(n / float(sr), 4) if n > 0 else 0.0

    if n < 320:
        return AudioMetadata(
            segment_id=segment_id,
            raw_audio_path=str(raw_audio_path),
            sha256_raw=sha256_raw,
            duration_sec=duration_sec,
            rms_dbfs=-96.0,
            peak_dbfs=-96.0,
            estimated_snr_db=0.0,
            speech_ratio=0.0,
            environment=NoiseEnvironment.SILENCE,
            speech_spans_ms=[],
        )

    eps = 1e-9
    rms_all = float(np.sqrt(np.mean(samples_16k**2) + eps))
    peak_all = float(np.max(np.abs(samples_16k)) + eps)
    rms_dbfs = round(20.0 * float(np.log10(rms_all)), 2)
    peak_dbfs = round(20.0 * float(np.log10(peak_all)), 2)

    # Run 527-class SED only when needed (low speech ratio or low energy/noise) to keep fast path < 50ms overhead
    events = []
    if sed_detector is not None and (len(speech_spans_ms) == 0 or rms_dbfs < -35.0):
        events = sed_detector.detect_events(samples_16k[: min(len(samples_16k), 32000)])
    zone_rep = estimate_acoustic_zone(
        samples_16k=samples_16k,
        vad_probs=vad_probs,
        reference_0_5m_dbfs=reference_0_5m_dbfs,
        max_range_meters=max_range_meters,
    )

    chunk = 512
    n_frames = len(vad_probs) if len(vad_probs) > 0 else max(1, n // chunk)
    padded = np.pad(samples_16k, (0, max(0, n_frames * chunk - n)))
    frames = padded[: n_frames * chunk].reshape(n_frames, chunk)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + eps)

    speech_mask = vad_probs >= 0.40 if len(vad_probs) == n_frames else (frame_rms > np.median(frame_rms))
    speech_ratio = round(float(np.mean(speech_mask)), 4)

    if rms_dbfs < -52.0 or (speech_ratio < 0.03 and len(speech_spans_ms) == 0):
        return AudioMetadata(
            segment_id=segment_id,
            raw_audio_path=str(raw_audio_path),
            sha256_raw=sha256_raw,
            duration_sec=duration_sec,
            rms_dbfs=rms_dbfs,
            peak_dbfs=peak_dbfs,
            estimated_snr_db=0.0,
            speech_ratio=speech_ratio,
            environment=NoiseEnvironment.SILENCE,
            acoustic_zone=zone_rep,
            sound_events=events,
            speech_spans_ms=speech_spans_ms,
        )

    speech_energies = frame_rms[speech_mask] if np.any(speech_mask) else frame_rms
    non_speech_energies = frame_rms[~speech_mask] if np.any(~speech_mask) else np.percentile(frame_rms, [5, 15])

    sig_level = float(np.percentile(speech_energies, 80))
    noise_floor = float(
        max(np.percentile(non_speech_energies, 50) if np.sum(~speech_mask) >= 3 else np.percentile(frame_rms, 12), 1e-5)
    )
    snr_db = round(max(-5.0, min(50.0, 20.0 * float(np.log10((sig_level + eps) / (noise_floor + eps))))), 2)

    diff_jumps = float(np.mean(np.abs(np.diff(samples_16k)) > 0.45))
    clipped_ratio = float(np.mean(np.abs(samples_16k) >= 0.995))

    _, _, zxx = signal.stft(samples_16k, fs=sr, nperseg=512, noverlap=256)
    mag = np.abs(zxx) + eps

    bg_frames = frame_rms[~speech_mask] if np.sum(~speech_mask) >= 5 else frame_rms[frame_rms < np.percentile(frame_rms, 45)]
    bg_cv = float(np.std(bg_frames) / (np.mean(bg_frames) + eps)) if len(bg_frames) >= 3 else 0.0

    competing_speaker = False
    if len(speech_energies) >= 10:
        p25_sp = float(np.percentile(speech_energies, 25))
        p85_sp = float(np.percentile(speech_energies, 85))
        mid_vad = float(np.mean((vad_probs >= 0.22) & (vad_probs < 0.65))) if len(vad_probs) > 0 else 0.0
        if (p85_sp / max(eps, p25_sp) > 3.4 and mid_vad > 0.18) or (snr_db < clean_snr_db and bg_cv > 0.65):
            competing_speaker = True

    spec_geom = np.exp(np.mean(np.log(mag), axis=0))
    spec_arith = np.mean(mag, axis=0)
    flatness = float(np.median(spec_geom / spec_arith))

    event_cats = {e.category for e in events if e.confidence >= 0.22}
    if clipped_ratio > 0.015 or diff_jumps > 0.008:
        env = NoiseEnvironment.DIGITAL_ARTIFACTS
    elif "music" in event_cats and snr_db < clean_snr_db + 4.0:
        env = NoiseEnvironment.MUSIC_OR_COMPLEX
    elif snr_db >= clean_snr_db and not competing_speaker:
        env = NoiseEnvironment.CLEAN
    elif competing_speaker or "tv_broadcast" in event_cats:
        env = NoiseEnvironment.TV_OR_COMPETING_SPEECH
    elif flatness > 0.22 or bg_cv < 0.45:
        env = NoiseEnvironment.FAN_STATIONARY
    else:
        env = NoiseEnvironment.MUSIC_OR_COMPLEX

    return AudioMetadata(
        segment_id=segment_id,
        raw_audio_path=str(raw_audio_path),
        sha256_raw=sha256_raw,
        duration_sec=duration_sec,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        estimated_snr_db=snr_db,
        speech_ratio=speech_ratio,
        environment=env,
        competing_speaker_detected=competing_speaker,
        acoustic_zone=zone_rep,
        sound_events=events,
        speech_spans_ms=speech_spans_ms,
    )
