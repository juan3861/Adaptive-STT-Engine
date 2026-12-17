"""Neural Prosodic End-of-Turn Detector powered by Pipecat Smart Turn v3.2 ONNX.

Uses the open-source `pipecat-ai/smart-turn-v3` quantized INT8 CPU ONNX model (~8.7 MB,
trained across 23 languages including Brazilian Portuguese) to analyze raw speech prosody,
pitch contour, rhythm, and intonation over the trailing <=8s window in ~20-40ms on CPU.

Implements a zero-dependency, bit-accurate NumPy Whisper 80-mel log-spectrogram extractor
matching `pipecat-ai/smart-turn/main/inference.py` + `audio_utils.py` (left zero-padding to
8s so trailing speech is right-aligned, zero-mean/unit-variance normalization, periodic
Hann STFT, Slaney 80-mel filterbank, Whisper log10 dynamic-range compression).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TurnPrediction:
    complete: bool
    probability: float
    latency_ms: float
    model_used: bool = True


def _slaney_hertz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * np.asarray(freq, dtype=np.float64) / 200.0
    log_region = np.asarray(freq, dtype=np.float64) >= min_log_hertz
    if np.ndim(mels) == 0:
        if bool(log_region):
            return float(min_log_mel + np.log(float(freq) / min_log_hertz) * logstep)
        return float(mels)
    mels = mels.copy()
    f_arr = np.asarray(freq, dtype=np.float64)
    mels[log_region] = min_log_mel + np.log(f_arr[log_region] / min_log_hertz) * logstep
    return mels


def _slaney_mel_to_hertz(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    log_region = mels >= min_log_mel
    freq = freq.copy()
    freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    return freq


def _build_whisper_mel_filters(
    n_fft: int = 400, n_mels: int = 80, sample_rate: int = 16000
) -> np.ndarray:
    """Build Whisper's Slaney-normalized 80-mel filterbank matrix of shape (201, 80)."""
    num_freq_bins = 1 + n_fft // 2
    mel_min = float(_slaney_hertz_to_mel(0.0))
    mel_max = float(_slaney_hertz_to_mel(float(sample_rate) / 2.0))
    mel_freqs = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    filter_freqs = _slaney_mel_to_hertz(mel_freqs)
    fft_freqs = np.linspace(0.0, float(sample_rate // 2), num_freq_bins, dtype=np.float64)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    mel_filters *= np.expand_dims(enorm, 0)
    return mel_filters.astype(np.float32)


class SmartTurnV3Detector:
    """Thread-safe CPU ONNX wrapper for Pipecat Smart Turn v3.2 (23 languages incl. PT-BR)."""

    def __init__(self, model_path: Path, threshold: float = 0.55) -> None:
        self.model_path = model_path
        self.threshold = threshold
        self._lock = threading.Lock()
        self._session: Any = None
        self._init_failed = False

        # Precompute Whisper STFT window + Slaney 80-mel filterbank once (<1ms)
        self._n_fft = 400
        self._hop_length = 160
        self._max_samples = 8 * 16000  # 128,000 samples -> 800 frames
        self._hann = (
            0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(self._n_fft, dtype=np.float64) / self._n_fft))
        ).astype(np.float32)
        self._mel_filters = _build_whisper_mel_filters(self._n_fft, 80, 16000)

    def is_available(self) -> bool:
        return not self._init_failed and self.model_path.exists()

    def _ensure_loaded(self) -> bool:
        with self._lock:
            if self._session is not None:
                return True
            if self._init_failed or not self.model_path.exists():
                return False
            try:
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                so.intra_op_num_threads = 2
                so.inter_op_num_threads = 1
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(
                    str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"]
                )
                return True
            except Exception:
                self._init_failed = True
                return False

    def _extract_whisper_features(self, samples_16k: np.ndarray) -> np.ndarray:
        """Exact Pipecat Smart-Turn v3 preprocessing: left-pad to 8s -> z-norm -> Whisper 80x800 log-mel."""
        audio = np.asarray(samples_16k, dtype=np.float32)
        if len(audio) > self._max_samples:
            audio = audio[-self._max_samples :]
        elif len(audio) < self._max_samples:
            # Official Pipecat audio_utils.truncate_audio_to_last_n_seconds: left zero-pad!
            pad_left = self._max_samples - len(audio)
            audio = np.pad(audio, (pad_left, 0), mode="constant", constant_values=0.0)

        # WhisperFeatureExtractor(do_normalize=True): zero-mean unit-variance over full 8s buffer
        mean = float(np.mean(audio))
        var = float(np.var(audio))
        audio = (audio - mean) / float(np.sqrt(var + 1e-7))

        # Centered reflect-padded STFT matching torch.stft(center=True, pad_mode="reflect")
        pad = self._n_fft // 2
        padded = np.pad(audio, (pad, pad), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, self._n_fft)[:: self._hop_length]
        # Whisper drops the final (801st) frame -> exact 800 frames for 8s audio
        frames = frames[:800]
        windowed = frames * self._hann
        spec_power = np.abs(np.fft.rfft(windowed, n=self._n_fft, axis=-1)).astype(np.float32) ** 2
        mel_spec = (spec_power @ self._mel_filters).T  # (80, 800)

        log_spec = np.log10(np.maximum(mel_spec, 1e-10))
        log_spec = np.maximum(log_spec, float(np.max(log_spec)) - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return np.expand_dims(log_spec.astype(np.float32), axis=0)  # (1, 80, 800)

    def predict(self, samples_16k: np.ndarray) -> TurnPrediction:
        """Predict whether the trailing utterance (<=8s at 16 kHz) is prosodically complete."""
        if not self._ensure_loaded() or len(samples_16k) < 3200:
            return TurnPrediction(complete=True, probability=0.5, latency_ms=0.0, model_used=False)

        with self._lock:
            t0 = time.perf_counter()
            feats = self._extract_whisper_features(samples_16k)
            outputs = self._session.run(None, {"input_features": feats})
            raw_val = float(np.asarray(outputs[0]).reshape(-1)[0])
            # Smart Turn v3 ONNX outputs sigmoid probability in [0, 1]; guard if raw logit
            if raw_val < 0.0 or raw_val > 1.0:
                prob = float(1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, raw_val)))))
            else:
                prob = raw_val
            lat_ms = (time.perf_counter() - t0) * 1000.0

        return TurnPrediction(
            complete=(prob >= self.threshold),
            probability=round(prob, 4),
            latency_ms=round(lat_ms, 2),
            model_used=True,
        )
