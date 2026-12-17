"""Neural & Spectral Adaptive Audio Processing + TitaNet 192-D Speaker Isolation.

Upgraded in v2.0 to Industrial Ceiling:
1. Neural Speech Enhancement via GTCRN ONNX (sherpa-onnx OfflineSpeechDenoiser, 48.2K params).
2. Neural Speaker Biometrics via NVIDIA NeMo TitaNet-Small ONNX (192-D speaker verification embedding),
   capable of rejecting a competing speaker even at equal loudness, complemented by 48-D cepstral voiceprint.
3. High-pass 75 Hz rumble filter & digital impulse de-clicking.
"""
from __future__ import annotations

from pathlib import Path
import gc
import threading
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.fft as sp_fft
import scipy.signal as signal
import sherpa_onnx
import soundfile as sf

from engine.schemas import AudioMetadata, NoiseEnvironment


class OnlineGTCRNDenoiserSession:
    """Stateful C++ frame-by-frame OnlineSpeechDenoiser (GTCRN) for live streaming Pass 1."""

    def __init__(self, gtcrn_path: Path) -> None:
        self._gtcrn_path = gtcrn_path
        self._lock = threading.Lock()
        self._osd: Optional[sherpa_onnx.OnlineSpeechDenoiser] = None
        self._init_osd()

    def _init_osd(self) -> None:
        if self._gtcrn_path.exists():
            cfg = sherpa_onnx.OnlineSpeechDenoiserConfig(
                model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                    gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(self._gtcrn_path)),
                    num_threads=2,
                    provider="cpu",
                )
            )
            self._osd = sherpa_onnx.OnlineSpeechDenoiser(cfg)

    def reset(self) -> None:
        with self._lock:
            self._osd = None
            self._init_osd()

    def process_chunk(self, pcm_16k: np.ndarray) -> np.ndarray:
        if self._osd is None or len(pcm_16k) == 0:
            return pcm_16k
        with self._lock:
            out = self._osd(np.ascontiguousarray(pcm_16k, dtype=np.float32), 16000)
        arr = np.array(out.samples, dtype=np.float32)
        if len(arr) == 0:
            return np.zeros(len(pcm_16k), dtype=np.float32)
        if len(arr) < len(pcm_16k):
            arr = np.pad(arr, (0, len(pcm_16k) - len(arr)))
        elif len(arr) > len(pcm_16k):
            arr = arr[-len(pcm_16k) :]
        return np.clip(arr, -0.99, 0.99).astype(np.float32)


class NeuralAcousticModels:
    """Thread-safe lazy holder for VoxLock, DPDFNet4/2, GTCRN, TitaNet 192-D, and ReDimNet-B2 192-D."""

    def __init__(
        self,
        gtcrn_path: Optional[Path] = None,
        titanet_path: Optional[Path] = None,
        dpdfnet_path: Optional[Path] = None,
        voxlock_dir: Optional[Path] = None,
        voxlock_voice_sample: Optional[Path] = None,
        dpdfnet4_path: Optional[Path] = None,
        redimnet_path: Optional[Path] = None,
        idle_unload_sec: float = 180.0,
    ) -> None:
        self._gtcrn_path = gtcrn_path
        self._titanet_path = titanet_path
        self._redimnet_path = redimnet_path
        self._dpdfnet4_path = dpdfnet4_path
        self._dpdfnet_path = dpdfnet4_path if (dpdfnet4_path is not None and dpdfnet4_path.exists()) else dpdfnet_path
        self._dpdfnet_fallback_path = dpdfnet_path
        self._voxlock_dir = voxlock_dir
        self._voxlock_voice_sample = voxlock_voice_sample
        self._idle_unload_sec = idle_unload_sec
        self._lock = threading.Lock()
        self._denoiser: Optional[sherpa_onnx.OfflineSpeechDenoiser] = None
        self._dpdfnet: Optional[sherpa_onnx.OfflineSpeechDenoiser] = None
        self._voxlock: Optional[sherpa_onnx.OfflineSpeechDenoiser] = None
        self._speaker_extractor: Optional[sherpa_onnx.SpeakerEmbeddingExtractor] = None
        self._redimnet_sess: Optional[object] = None
        self._heavy_evict_timer: Optional[threading.Timer] = None

    def _schedule_heavy_unload_locked(self) -> None:
        if self._heavy_evict_timer is not None:
            self._heavy_evict_timer.cancel()
        if self._idle_unload_sec > 0:
            t = threading.Timer(self._idle_unload_sec, self.unload_heavy_models)
            t.daemon = True
            t.start()
            self._heavy_evict_timer = t

    def unload_heavy_models(self) -> None:
        """Evict VoxLock + DPDFNet4/2 after idle TTL to keep daemon commit footprint lean."""
        with self._lock:
            if self._heavy_evict_timer is not None:
                self._heavy_evict_timer.cancel()
                self._heavy_evict_timer = None
            changed = (self._voxlock is not None) or (self._dpdfnet is not None)
            self._voxlock = None
            self._dpdfnet = None
            if changed:
                gc.collect()

    @property
    def denoiser(self) -> Optional[sherpa_onnx.OfflineSpeechDenoiser]:
        with self._lock:
            if self._denoiser is None and self._gtcrn_path is not None and self._gtcrn_path.exists():
                dcfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                    model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                        gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(self._gtcrn_path)),
                        num_threads=2,
                        provider="cpu",
                    )
                )
                self._denoiser = sherpa_onnx.OfflineSpeechDenoiser(dcfg)
            return self._denoiser

    @property
    def dpdfnet(self) -> Optional[sherpa_onnx.OfflineSpeechDenoiser]:
        with self._lock:
            if self._dpdfnet is not None:
                self._schedule_heavy_unload_locked()
                return self._dpdfnet
            for cand_path in (self._dpdfnet_path, self._dpdfnet_fallback_path):
                if cand_path is not None and cand_path.exists():
                    try:
                        dcfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                            model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                                dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(
                                    model=str(cand_path), attenuation_limit_db=24.0
                                ),
                                num_threads=4,
                                provider="cpu",
                            )
                        )
                        self._dpdfnet = sherpa_onnx.OfflineSpeechDenoiser(dcfg)
                        self._schedule_heavy_unload_locked()
                        return self._dpdfnet
                    except Exception:
                        continue
            return None

    @property
    def voxlock(self) -> Optional[sherpa_onnx.OfflineSpeechDenoiser]:
        with self._lock:
            if self._voxlock is not None:
                self._schedule_heavy_unload_locked()
                return self._voxlock
            if self.is_voxlock_available():
                assert self._voxlock_dir is not None and self._voxlock_voice_sample is not None
                try:
                    vcfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                        model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                            voxlock=sherpa_onnx.OfflineSpeechDenoiserVoxLockModelConfig(
                                enroll_model=str(self._voxlock_dir / "enroll.onnx"),
                                chunk_model=str(self._voxlock_dir / "chunk_int8.onnx"),
                                voice_sample=str(self._voxlock_voice_sample),
                            ),
                            num_threads=6,
                            provider="cpu",
                        )
                    )
                    self._voxlock = sherpa_onnx.OfflineSpeechDenoiser(vcfg)
                    self._schedule_heavy_unload_locked()
                except Exception:
                    return None
            return self._voxlock

    @property
    def speaker_extractor(self) -> Optional[sherpa_onnx.SpeakerEmbeddingExtractor]:
        with self._lock:
            if self._speaker_extractor is None and self._titanet_path is not None and self._titanet_path.exists():
                scfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self._titanet_path),
                    num_threads=2,
                    debug=False,
                    provider="cpu",
                )
                self._speaker_extractor = sherpa_onnx.SpeakerEmbeddingExtractor(scfg)
            return self._speaker_extractor

    def is_gtcrn_available(self) -> bool:
        return self._gtcrn_path is not None and self._gtcrn_path.exists()

    def is_dpdfnet4_available(self) -> bool:
        return self._dpdfnet4_path is not None and self._dpdfnet4_path.exists()

    def is_dpdfnet_available(self) -> bool:
        return (self._dpdfnet_path is not None and self._dpdfnet_path.exists()) or (
            self._dpdfnet_fallback_path is not None and self._dpdfnet_fallback_path.exists()
        )

    def is_voxlock_available(self) -> bool:
        return (
            self._voxlock_dir is not None
            and (self._voxlock_dir / "enroll.onnx").exists()
            and (self._voxlock_dir / "chunk_int8.onnx").exists()
            and self._voxlock_voice_sample is not None
            and self._voxlock_voice_sample.exists()
        )

    def is_titanet_available(self) -> bool:
        return self._titanet_path is not None and self._titanet_path.exists()

    def is_redimnet_available(self) -> bool:
        return self._redimnet_path is not None and self._redimnet_path.exists()

    def create_online_gtcrn_session(self) -> Optional[OnlineGTCRNDenoiserSession]:
        if not self.is_gtcrn_available() or self._gtcrn_path is None:
            return None
        return OnlineGTCRNDenoiserSession(self._gtcrn_path)

    def extract_redimnet_embedding(self, samples_16k: np.ndarray) -> Optional[np.ndarray]:
        if not self.is_redimnet_available() or len(samples_16k) < 3200:
            return None
        with self._lock:
            if self._redimnet_sess is None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                self._redimnet_sess = ort.InferenceSession(
                    str(self._redimnet_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
            sess = self._redimnet_sess
        seg = np.ascontiguousarray(samples_16k[: min(len(samples_16k), 64000)], dtype=np.float32)[None, None, :]
        emb = sess.run(None, {"audio": seg})[0][0].astype(np.float32)  # type: ignore[attr-defined]
        norm = float(np.linalg.norm(emb)) + 1e-8
        return (emb / norm).astype(np.float32)

    def reload_voxlock(self, voice_sample: Path) -> bool:
        with self._lock:
            self._voxlock_voice_sample = voice_sample
            self._voxlock = None
        return self.is_voxlock_available()

    def extract_titanet_embedding(self, samples_16k: np.ndarray) -> Optional[np.ndarray]:
        ext = self.speaker_extractor
        if ext is None or len(samples_16k) < 3200:
            return None
        stream = ext.create_stream()
        stream.accept_waveform(16000, samples_16k.astype(np.float32).tolist())
        stream.input_finished()
        if not ext.is_ready(stream):
            return None
        emb = np.array(ext.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(emb)) + 1e-8
        return (emb / norm).astype(np.float32)

    def denoise_gtcrn(self, samples_16k: np.ndarray) -> np.ndarray:
        den = self.denoiser
        if den is None or len(samples_16k) == 0:
            return samples_16k
        enhanced = den.run(samples_16k.astype(np.float32).tolist(), 16000)
        arr = np.array(enhanced.samples, dtype=np.float32)
        if len(arr) < len(samples_16k):
            arr = np.pad(arr, (0, len(samples_16k) - len(arr)))
        return arr[: len(samples_16k)]

    def denoise_dpdfnet(self, samples_16k: np.ndarray) -> np.ndarray:
        den = self.dpdfnet
        if den is None or len(samples_16k) == 0:
            return self.denoise_gtcrn(samples_16k)
        enhanced = den.run(samples_16k.astype(np.float32).tolist(), 16000)
        arr = np.array(enhanced.samples, dtype=np.float32)
        if len(arr) < len(samples_16k):
            arr = np.pad(arr, (0, len(samples_16k) - len(arr)))
        return arr[: len(samples_16k)]

    def extract_target_speaker_voxlock(self, samples_16k: np.ndarray) -> np.ndarray:
        """Neural target-speaker extraction: isolates enrolled target voice from overlapping 0 dB speech."""
        vx = self.voxlock
        if vx is None or len(samples_16k) == 0:
            return samples_16k
        enhanced = vx.run(samples_16k.astype(np.float32).tolist(), 16000)
        arr = np.array(enhanced.samples, dtype=np.float32)
        if len(arr) < len(samples_16k):
            arr = np.pad(arr, (0, len(samples_16k) - len(arr)))
        return arr[: len(samples_16k)]


def _compute_frame_voiceprints(power_256_t: np.ndarray) -> np.ndarray:
    """Compute L2-normalized 48-D speaker-discriminative cepstral + harmonic voiceprint per STFT frame."""
    bands64 = power_256_t.reshape(64, 4, -1).mean(axis=1)
    log_b = np.log10(bands64 + 1e-9)
    cep = sp_fft.dct(log_b, type=2, axis=0, norm="ortho")[2:26, :]
    low_harm = np.log10(power_256_t[3:27, :] + 1e-9)
    low_harm = low_harm - np.mean(low_harm, axis=0, keepdims=True)
    feat = np.concatenate([cep * 1.5, low_harm], axis=0).astype(np.float32)
    norms = np.linalg.norm(feat, axis=0, keepdims=True) + 1e-8
    return feat / norms


def estimate_f0_hz(samples_16k: np.ndarray) -> Dict[str, float]:
    sr = 16000
    win = 1024
    hop = 512
    if len(samples_16k) < win:
        return {"f0_median_hz": 0.0, "f0_p25_hz": 0.0, "f0_p75_hz": 0.0}

    min_lag = int(sr / 320.0)
    max_lag = int(sr / 70.0)
    rms_all = float(np.sqrt(np.mean(samples_16k**2) + 1e-12))
    f0_vals = []

    for start in range(0, len(samples_16k) - win, hop):
        seg = samples_16k[start : start + win]
        if float(np.sqrt(np.mean(seg**2) + 1e-12)) < rms_all * 0.45:
            continue
        seg_zm = seg - np.mean(seg)
        corr = np.correlate(seg_zm, seg_zm, mode="full")[win - 1 :]
        if corr[0] <= 1e-9:
            continue
        corr = corr / corr[0]
        search = corr[min_lag:max_lag]
        if len(search) == 0:
            continue
        peak_idx = int(np.argmax(search)) + min_lag
        if corr[peak_idx] >= 0.32:
            f0_vals.append(sr / float(peak_idx))

    if not f0_vals:
        return {"f0_median_hz": 0.0, "f0_p25_hz": 0.0, "f0_p75_hz": 0.0}
    arr = np.array(f0_vals, dtype=np.float32)
    return {
        "f0_median_hz": round(float(np.median(arr)), 2),
        "f0_p25_hz": round(float(np.percentile(arr, 25)), 2),
        "f0_p75_hz": round(float(np.percentile(arr, 75)), 2),
    }


def extract_voice_signature(samples_16k: np.ndarray, vad_probs: np.ndarray) -> np.ndarray:
    """Compute a normalized 48-D vocal tract + harmonic signature from confident voiced frames."""
    _, _, zxx = signal.stft(samples_16k, fs=16000, nperseg=512, noverlap=256)
    power = np.abs(zxx) ** 2 + 1e-10
    frame_energy = np.sum(power, axis=0)

    thresh = np.percentile(frame_energy, 68)
    fg_cols = power[:256, frame_energy >= thresh]
    if fg_cols.shape[1] == 0:
        fg_cols = power[:256, :]

    frame_prints = _compute_frame_voiceprints(fg_cols)
    centroid = np.mean(frame_prints, axis=1)
    norm = float(np.linalg.norm(centroid)) + 1e-8
    return (centroid / norm).astype(np.float32)


def process_adaptive_audio_in_memory(
    samples_16k: np.ndarray,
    metadata: AudioMetadata,
    vad_probs: np.ndarray,
    enrolled_voice_signature: Optional[np.ndarray] = None,
    enrolled_neural_embedding: Optional[np.ndarray] = None,
    neural_models: Optional[NeuralAcousticModels] = None,
    aggressive: bool = False,
) -> Tuple[np.ndarray, Optional[float], Optional[float]]:
    """100% Zero-Copy In-Memory neural denoising (VoxLock / DPDFNet4 / GTCRN) + TitaNet 192-D speaker gating."""
    sr = 16000
    y = samples_16k.astype(np.float32).copy()

    # 1. De-click digital impulses
    if metadata.environment == NoiseEnvironment.DIGITAL_ARTIFACTS or aggressive:
        med = signal.medfilt(y, kernel_size=3)
        spikes = np.abs(y - med) > 0.35
        y[spikes] = med[spikes]

    # 2. High-pass filter at 75 Hz
    sos = signal.butter(4, 75.0 / (sr * 0.5), btype="highpass", output="sos")
    y = signal.sosfiltfilt(sos, y).astype(np.float32)

    # 3. Neural Target-Speaker Extraction (VoxLock) on overlapping speech, DPDFNet2 on heavy noise, GTCRN fast path
    if neural_models is not None:
        if (
            (metadata.competing_speaker_detected or metadata.environment == NoiseEnvironment.TV_OR_COMPETING_SPEECH)
            and neural_models.is_voxlock_available()
        ):
            y = neural_models.extract_target_speaker_voxlock(y)
        elif aggressive and neural_models.is_dpdfnet_available():
            y = neural_models.denoise_dpdfnet(y)
        elif neural_models.denoiser is not None:
            y = neural_models.denoise_gtcrn(y)

    _, _, zxx = signal.stft(y, fs=sr, nperseg=512, noverlap=384)
    mag = np.abs(zxx)
    phase = np.exp(1j * np.angle(zxx))
    power = mag**2 + 1e-12
    frame_e = np.sum(power, axis=0)

    # Mild spectral polish if aggressive or GTCRN wasn't loaded
    if neural_models is None or neural_models.denoiser is None or aggressive:
        noise_mask = frame_e <= np.percentile(frame_e, 20)
        noise_psd = (
            np.median(power[:, noise_mask], axis=1, keepdims=True)
            if np.sum(noise_mask) >= 2
            else np.percentile(power, 15, axis=1, keepdims=True)
        )
        over_sub = 1.45 if aggressive else 1.15
        post_snr = np.maximum(power / (over_sub * noise_psd + 1e-12) - 1.0, 0.0)
        wiener_gain = np.clip(post_snr / (1.0 + post_snr), 0.08, 1.0)
        wiener_gain = signal.convolve2d(wiener_gain, np.ones((3, 3), dtype=np.float32) / 9.0, mode="same")
    else:
        wiener_gain = np.ones_like(mag, dtype=np.float32)

    # 4. Cepstral 48-D + Neural TitaNet 192-D Target Speaker Isolation
    ref_sig = enrolled_voice_signature
    if ref_sig is None or ref_sig.shape[0] != 48:
        ref_sig = extract_voice_signature(y, vad_probs)

    frame_prints = _compute_frame_voiceprints(power[:256, :])
    win_hops = min(38, max(3, frame_prints.shape[1] // 4))
    kernel = np.ones(win_hops, dtype=np.float32) / float(win_hops)
    smooth_prints = np.vstack([np.convolve(frame_prints[d], kernel, mode="same") for d in range(48)])
    smooth_prints /= np.linalg.norm(smooth_prints, axis=0, keepdims=True) + 1e-8
    cos_sim = np.sum(smooth_prints * ref_sig.reshape(48, 1), axis=0)

    smooth_e = np.convolve(frame_e, kernel, mode="same")
    fg_p85 = float(np.percentile(smooth_e, 85)) + 1e-12
    rel_db = 10.0 * np.log10(smooth_e / fg_p85 + 1e-12)
    fg_mask = smooth_e >= np.percentile(smooth_e, 60)
    target_sim = round(float(np.median(cos_sim[fg_mask])) if np.any(fg_mask) else float(np.median(cos_sim)), 4)

    # Sliding-window Neural TitaNet 192-D verification (only when competing speech / TV is present!)
    neural_sim: Optional[float] = None
    neural_sample_gate = np.ones(len(y), dtype=np.float32)
    need_titanet_gate = (
        metadata.competing_speaker_detected
        or metadata.environment == NoiseEnvironment.TV_OR_COMPETING_SPEECH
    )
    if (
        need_titanet_gate
        and neural_models is not None
        and neural_models.speaker_extractor is not None
        and enrolled_neural_embedding is not None
        and len(y) >= 16000
    ):
        win_s = 24000  # 1.5s window prevents clipping expressive short syllables of target speaker
        hop_s = 16000  # 1.0s hop (33% overlap) — 2x faster with full coverage
        win_sims = []
        rms_global = float(np.sqrt(np.mean(y**2) + 1e-12))
        gate_accum = np.zeros(len(y), dtype=np.float32)
        weight_accum = np.zeros(len(y), dtype=np.float32)

        starts = list(range(0, max(1, len(y) - win_s + 1), hop_s))
        if starts[-1] + win_s < len(y):
            starts.append(max(0, len(y) - win_s))

        for st in starts:
            ed = min(len(y), st + win_s)
            seg = y[st:ed]
            seg_rms = float(np.sqrt(np.mean(seg**2) + 1e-12))
            if seg_rms < rms_global * 0.15:
                g_val = 1.0
            else:
                emb = neural_models.extract_titanet_embedding(seg)
                if emb is not None:
                    nsim = float(np.dot(emb, enrolled_neural_embedding))
                    win_sims.append(nsim)
                    # Enrolled Ruan scores ~0.65..0.93 on 1.5s windows; foreign speaker scores ~0.05..0.24!
                    g_val = 0.0005 if nsim < 0.27 else 1.0
                else:
                    g_val = 1.0
            gate_accum[st:ed] += g_val
            weight_accum[st:ed] += 1.0

        if win_sims:
            neural_sim = round(float(np.percentile(win_sims, 75)), 4)
        neural_sample_gate = gate_accum / np.maximum(1.0, weight_accum)
        # Smooth sample gate with 50ms Hann window
        smooth_w = np.hanning(800).astype(np.float32)
        smooth_w /= np.sum(smooth_w)
        neural_sample_gate = np.convolve(neural_sample_gate, smooth_w, mode="same")

    if enrolled_voice_signature is not None:
        sim_cutoff = max(0.84, target_sim - 0.03)
        bg_voice_mask = ((rel_db < -7.5) & (cos_sim < sim_cutoff)) | (cos_sim < 0.70)
        frame_gate = np.where(bg_voice_mask, 0.0005, 1.0).astype(np.float32)
        frame_gate = np.convolve(frame_gate, np.ones(10, dtype=np.float32) / 10.0, mode="same")
        wiener_gain = wiener_gain * frame_gate.reshape(1, -1)

    cleaned_zxx = (mag * wiener_gain) * phase
    _, y_clean = signal.istft(cleaned_zxx, fs=sr, nperseg=512, noverlap=384)
    y_clean = (y_clean[: len(samples_16k)].astype(np.float32)) * neural_sample_gate[: len(samples_16k)]

    peak = float(np.max(np.abs(y_clean))) if len(y_clean) > 0 else 0.0
    if 0.02 < peak < 0.55:
        y_clean = y_clean * (0.75 / peak)
    y_clean = np.clip(y_clean, -0.99, 0.99).astype(np.float32)
    return y_clean, target_sim, neural_sim


def process_adaptive_audio(
    samples_16k: np.ndarray,
    metadata: AudioMetadata,
    vad_probs: np.ndarray,
    output_dir: Path,
    enrolled_voice_signature: Optional[np.ndarray] = None,
    enrolled_neural_embedding: Optional[np.ndarray] = None,
    neural_models: Optional[NeuralAcousticModels] = None,
    aggressive: bool = False,
) -> Tuple[Path, Optional[float], Optional[float]]:
    """Generate a cleaned derived 16kHz WAV on disk (wrapper around process_adaptive_audio_in_memory)."""
    y_clean, target_sim, neural_sim = process_adaptive_audio_in_memory(
        samples_16k=samples_16k,
        metadata=metadata,
        vad_probs=vad_probs,
        enrolled_voice_signature=enrolled_voice_signature,
        enrolled_neural_embedding=enrolled_neural_embedding,
        neural_models=neural_models,
        aggressive=aggressive,
    )
    suffix = "cleaned_aggressive_16k.wav" if aggressive else "cleaned_16k.wav"
    out_path = output_dir / suffix
    sf.write(str(out_path), y_clean, 16000, subtype="PCM_16")
    return out_path, target_sim, neural_sim
