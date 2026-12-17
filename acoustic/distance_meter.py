"""Acoustic Distance & Spatial Zone Meter (0.5m / 1.0m / 3.0m) via DRR + Calibrated Inverse-Square Law.

Estimates source distance from a mono microphone by combining:
1. Calibrated Speech RMS Attenuation (-6 dB per distance doubling relative to 0.5m reference).
2. Direct-to-Reverberant Ratio (DRR, dB) computed from speech onset peaks vs. late reverberant tails,
   plus spectral high-frequency air/room absorption roll-off.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import scipy.signal as signal

from engine.schemas import AcousticZoneReport, DistanceZoneLabel


def estimate_drr_db(samples_16k: np.ndarray, vad_probs: np.ndarray) -> float:
    """Estimate Direct-to-Reverberant Ratio (dB) from frame energy envelope transitions."""
    sr = 16000
    hop = 256  # 16 ms frames
    n_frames = len(samples_16k) // hop
    if n_frames < 12:
        return 12.0

    frames = samples_16k[: n_frames * hop].reshape(n_frames, hop)
    env = np.mean(frames**2, axis=1) + 1e-12
    log_env = 10.0 * np.log10(env)

    # Identify sharp phoneme attacks (direct sound dominates) vs post-offset decay tails (reverb dominates)
    diff_env = np.diff(log_env, prepend=log_env[0])
    onset_idx = np.where((diff_env > 3.5) & (log_env > np.percentile(log_env, 55)))[0]

    direct_powers: List[float] = []
    reverb_powers: List[float] = []

    for idx in onset_idx:
        # Direct energy: peak within 0..32 ms of onset
        d_end = min(n_frames, idx + 2)
        direct_p = float(np.max(env[idx:d_end]))
        direct_powers.append(direct_p)

    # Offset decay: frames where envelope drops after voiced peak (48..144 ms tail)
    offset_idx = np.where((diff_env < -2.8) & (log_env > np.percentile(log_env, 35)))[0]
    for idx in offset_idx:
        t_start = min(n_frames - 1, idx + 3)  # +48 ms
        t_end = min(n_frames, idx + 9)        # +144 ms
        if t_end > t_start:
            tail_p = float(np.median(env[t_start:t_end]))
            reverb_powers.append(tail_p)

    noise_floor = float(np.percentile(env, 12))
    if direct_powers and reverb_powers:
        d_med = max(1e-10, float(np.percentile(direct_powers, 75)) - noise_floor)
        r_med = max(1e-11, float(np.median(reverb_powers)) - noise_floor * 0.85)
        drr = 10.0 * float(np.log10(d_med / r_med))
    else:
        # Fallback crest-factor / envelope modulation depth proxy (reverb flattens modulation!)
        p90 = float(np.percentile(env, 90))
        p35 = float(np.percentile(env, 35))
        drr = 10.0 * float(np.log10(max(1.1, (p90 + 1e-11) / (p35 + 1e-11)))) - 3.0

    # High-frequency vs low-frequency ratio penalty (distant/reverberant speech loses >3.5kHz energy)
    _, _, zxx = signal.stft(samples_16k, fs=sr, nperseg=512, noverlap=256)
    mag2 = np.mean(np.abs(zxx) ** 2, axis=1) + 1e-12
    low_band = float(np.mean(mag2[8:64]))     # ~250..2000 Hz
    high_band = float(np.mean(mag2[112:224])) # ~3500..7000 Hz
    hf_ratio_db = 10.0 * float(np.log10(high_band / low_band))
    if hf_ratio_db < -24.0:
        drr -= min(6.0, (-24.0 - hf_ratio_db) * 0.45)

    return round(max(-6.0, min(28.0, drr)), 2)


def estimate_acoustic_zone(
    samples_16k: np.ndarray,
    vad_probs: np.ndarray,
    reference_0_5m_dbfs: float = -22.0,
    max_range_meters: float = 3.0,
) -> AcousticZoneReport:
    """Estimate speaker distance in meters and classify into 0.5m / 1.0m / 3.0m / out_of_range."""
    chunk = 512
    n = len(samples_16k)
    if n < chunk:
        return AcousticZoneReport(max_configured_range_m=max_range_meters)

    n_frames = len(vad_probs) if len(vad_probs) > 0 else max(1, n // chunk)
    padded = np.pad(samples_16k, (0, max(0, n_frames * chunk - n)))
    frames = padded[: n_frames * chunk].reshape(n_frames, chunk)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)

    voiced_mask = vad_probs >= 0.45 if len(vad_probs) == n_frames else (frame_rms >= np.percentile(frame_rms, 60))
    if np.sum(voiced_mask) < 2:
        speech_rms = float(np.percentile(frame_rms, 85))
    else:
        speech_rms = float(np.percentile(frame_rms[voiced_mask], 75))

    speech_dbfs = round(20.0 * float(np.log10(max(1e-7, speech_rms))), 2)
    drr_db = estimate_drr_db(samples_16k, vad_probs)

    # 1. Level-based distance estimate (Inverse-Square Law in indoor room: ~5.5 dB drop per doubling)
    attenuation_db = reference_0_5m_dbfs - speech_dbfs
    dist_from_level = 0.5 * (10.0 ** (attenuation_db / 18.5))
    dist_from_level = max(0.20, min(8.0, dist_from_level))

    # 2. DRR-based distance estimate: at 0.5m dry speech DRR ~ 10..18 dB; at 3.0m reverberant DRR ~ -2..4 dB
    dist_from_drr = 0.5 * (10.0 ** ((10.5 - drr_db) / 14.0))
    dist_from_drr = max(0.20, min(8.0, dist_from_drr))

    # Fuse level + reverberation DRR: if speech is very dry (DRR >= 8.5 dB), weight DRR higher
    # so low Voicemeeter input gain doesn't falsely push close speech to >3m.
    if drr_db >= 8.5:
        est_m = round(0.35 * dist_from_level + 0.65 * dist_from_drr, 2)
    else:
        est_m = round(0.65 * dist_from_level + 0.35 * dist_from_drr, 2)

    if est_m <= 0.68:
        zone = DistanceZoneLabel.CLOSE_0_5M
    elif est_m <= 1.65:
        zone = DistanceZoneLabel.NEAR_1_0M
    elif est_m <= 3.25:
        zone = DistanceZoneLabel.FAR_3_0M
    else:
        zone = DistanceZoneLabel.OUT_OF_RANGE

    out_of_zone = est_m > (max_range_meters * 1.08)
    return AcousticZoneReport(
        estimated_distance_m=est_m,
        zone=zone,
        drr_db=drr_db,
        speech_rms_dbfs=speech_dbfs,
        max_configured_range_m=max_range_meters,
        out_of_zone=out_of_zone,
    )
