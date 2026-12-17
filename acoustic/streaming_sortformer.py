"""Real-Time Streaming 4-Speaker Diarization & Overlap Detection — NVIDIA Streaming Sortformer v2.1.

Pure NumPy/SciPy 128-bin NeMo log-mel feature extractor + stateful `onnxruntime`
execution over `diar_streaming_sortformer_4spk-v2.1.onnx`, maintaining `spkcache`
(max 188 frames x 512) and `fifo` (max 124 frames x 512) via Arrival-Order Speaker Cache
(AOSC) updates to detect up to 4 speakers and simultaneous overlapping speech in real time.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
import scipy.signal as signal


def _build_nemo_mel_filterbank(
    sr: int = 16000, n_fft: int = 512, n_mels: int = 128, fmin: float = 0.0, fmax: float = 8000.0
) -> np.ndarray:
    """Slaney-style Mel filterbank matching NVIDIA NeMo AudioToMelSpectrogramPreprocessor."""
    def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    m_min = _hz_to_mel(np.array([fmin], dtype=np.float64))[0]
    m_max = _hz_to_mel(np.array([fmax], dtype=np.float64))[0]
    mel_pts = np.linspace(m_min, m_max, n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        up = (fft_freqs - f_l) / max(1e-9, f_c - f_l)
        down = (f_r - fft_freqs) / max(1e-9, f_r - f_c)
        slope = np.maximum(0.0, np.minimum(up, down))
        # Slaney area normalization
        enorm = 2.0 / max(1e-9, f_r - f_l)
        fb[m - 1, :] = (slope * enorm).astype(np.float32)
    return fb


_MEL_FB_128 = _build_nemo_mel_filterbank()


def extract_nemo_mel_128(samples_16k: np.ndarray) -> np.ndarray:
    """Compute (T, 128) float32 normalized log-mel spectrogram matching NeMo Sortformer v2.1."""
    if len(samples_16k) < 400:
        return np.zeros((0, 128), dtype=np.float32)
    y = np.ascontiguousarray(samples_16k, dtype=np.float32)
    # Pre-emphasis 0.97
    y_pe = np.empty_like(y)
    y_pe[0] = y[0]
    y_pe[1:] = y[1:] - 0.97 * y[:-1]

    _, _, zxx = signal.stft(
        y_pe,
        fs=16000,
        window="hann",
        nperseg=400,
        noverlap=240,  # hop = 160 samples (10ms)
        nfft=512,
        boundary="zeros",
        padded=True,
    )
    pow_spec = (np.abs(zxx) ** 2).astype(np.float32)  # (257, T)
    mel = _MEL_FB_128 @ pow_spec  # (128, T)
    log_mel = np.log(np.maximum(mel, 1e-6))  # (128, T)
    # Per-feature utterance normalization (matches NeMo normalize='per_feature')
    mean = np.mean(log_mel, axis=1, keepdims=True)
    std = np.std(log_mel, axis=1, keepdims=True) + 1e-5
    norm_mel = ((log_mel - mean) / std).T  # (T, 128)
    return np.ascontiguousarray(norm_mel, dtype=np.float32)


@dataclass
class SortformerStepResult:
    active_speakers: List[int]
    dominant_speaker_slot: Optional[int]
    dominant_speaker_label: str
    overlap_detected: bool
    slot_max_probs: List[float]
    latency_ms: float
    frames_processed: int


class StreamingSortformerEngine:
    """Thread-safe lazy ONNX holder for NVIDIA Streaming Sortformer 4-Speaker v2.1."""

    def __init__(self, model_path: Path, idle_unload_sec: float = 240.0) -> None:
        self._model_path = model_path
        self._idle_unload_sec = idle_unload_sec
        self._lock = threading.Lock()
        self._sess: Optional[ort.InferenceSession] = None
        self._evict_timer: Optional[threading.Timer] = None
        self._failed_until: float = 0.0

    def is_available(self) -> bool:
        return time.monotonic() >= self._failed_until and self._model_path.exists()

    def _schedule_unload_locked(self) -> None:
        if self._evict_timer is not None:
            self._evict_timer.cancel()
        if self._idle_unload_sec > 0:
            t = threading.Timer(self._idle_unload_sec, self.unload)
            t.daemon = True
            t.start()
            self._evict_timer = t

    def unload(self) -> None:
        with self._lock:
            if self._evict_timer is not None:
                self._evict_timer.cancel()
                self._evict_timer = None
            if self._sess is not None:
                self._sess = None
                gc.collect()

    def _ensure_loaded_locked(self) -> Optional[ort.InferenceSession]:
        if self._sess is not None:
            self._schedule_unload_locked()
            return self._sess
        if not self.is_available():
            return None
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.enable_mem_pattern = False
            opts.enable_cpu_mem_arena = False
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(str(self._model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._schedule_unload_locked()
            return self._sess
        except Exception:
            self._failed_until = time.monotonic() + 60.0
            return None

    def infer_step(
        self,
        chunk_mel: np.ndarray,
        spkcache: np.ndarray,
        fifo: np.ndarray,
    ) -> Optional[tuple[np.ndarray, np.ndarray, int]]:
        with self._lock:
            sess = self._ensure_loaded_locked()
            if sess is None:
                return None
            t_chunk = int(chunk_mel.shape[1])
            t_cache = int(spkcache.shape[1])
            t_fifo = int(fifo.shape[1])
            outs = sess.run(
                None,
                {
                    "chunk": np.ascontiguousarray(chunk_mel, dtype=np.float32),
                    "chunk_lengths": np.array([t_chunk], dtype=np.int64),
                    "spkcache": np.ascontiguousarray(spkcache, dtype=np.float32),
                    "spkcache_lengths": np.array([t_cache], dtype=np.int64),
                    "fifo": np.ascontiguousarray(fifo, dtype=np.float32),
                    "fifo_lengths": np.array([t_fifo], dtype=np.int64),
                },
            )
            self._schedule_unload_locked()
        preds = outs[0]
        chunk_embs = outs[1]
        emb_len = int(outs[2][0]) if len(outs) > 2 else int(chunk_embs.shape[1])
        return preds, chunk_embs, emb_len

    def create_session(self, active_threshold: float = 0.45) -> "StreamingSortformerSession":
        return StreamingSortformerSession(self, active_threshold=active_threshold)


class StreamingSortformerSession:
    """Stateful per-stream Sortformer v2.1 diarization & overlap tracker."""

    def __init__(
        self,
        engine: StreamingSortformerEngine,
        active_threshold: float = 0.45,
        max_spkcache: int = 188,
        max_fifo: int = 124,
        chunk_samples: int = 8000,  # 0.50s step for low-latency live speaker attribution
    ) -> None:
        self._engine = engine
        self._active_th = active_threshold
        self._max_spkcache = max_spkcache
        self._max_fifo = max_fifo
        self._chunk_samples = chunk_samples
        self._pcm_buf = np.zeros(0, dtype=np.float32)
        self._spkcache = np.zeros((1, 0, 512), dtype=np.float32)
        self._fifo = np.zeros((1, 0, 512), dtype=np.float32)
        self._speaker_labels: Dict[int, str] = {}
        self._last_result = SortformerStepResult(
            active_speakers=[],
            dominant_speaker_slot=None,
            dominant_speaker_label="",
            overlap_detected=False,
            slot_max_probs=[0.0, 0.0, 0.0, 0.0],
            latency_ms=0.0,
            frames_processed=0,
        )

    @property
    def last_result(self) -> SortformerStepResult:
        return self._last_result

    @property
    def has_owner_bound(self) -> bool:
        return "Mestre Ruan" in self._speaker_labels.values()

    def reset(self) -> None:
        self._pcm_buf = np.zeros(0, dtype=np.float32)
        self._spkcache = np.zeros((1, 0, 512), dtype=np.float32)
        self._fifo = np.zeros((1, 0, 512), dtype=np.float32)
        self._speaker_labels.clear()
        self._last_result = SortformerStepResult([], None, "", False, [0.0, 0.0, 0.0, 0.0], 0.0, 0)

    def bind_owner_slot(self, slot_id: int, label: str = "Mestre Ruan") -> None:
        self._speaker_labels[int(slot_id)] = label

    def _label_for_slot(self, slot_id: int) -> str:
        if slot_id in self._speaker_labels:
            return self._speaker_labels[slot_id]
        used = {v for v in self._speaker_labels.values() if v.startswith("Speaker ")}
        idx = 1
        while f"Speaker {idx}" in used:
            idx += 1
        lbl = f"Speaker {idx}"
        self._speaker_labels[slot_id] = lbl
        return lbl

    def accept_chunk(self, pcm_16k: np.ndarray, flush: bool = False) -> SortformerStepResult:
        if len(pcm_16k) > 0:
            self._pcm_buf = np.concatenate([self._pcm_buf, np.ascontiguousarray(pcm_16k, dtype=np.float32)])
        if not flush and len(self._pcm_buf) < self._chunk_samples:
            return self._last_result
        if len(self._pcm_buf) < 1600:
            return self._last_result

        seg = self._pcm_buf
        self._pcm_buf = np.zeros(0, dtype=np.float32)
        mel = extract_nemo_mel_128(seg)
        if mel.shape[0] < 8:
            return self._last_result

        chunk_in = mel[None, :, :]  # (1, T, 128)
        t0 = time.perf_counter()
        out = self._engine.infer_step(chunk_in, self._spkcache, self._fifo)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if out is None:
            return self._last_result

        preds, chunk_embs, emb_len = out
        n_valid_emb = max(1, min(emb_len, int(chunk_embs.shape[1])))
        # Trailing frames correspond to the newly arrived chunk
        n_tail = min(n_valid_emb, int(preds.shape[1]))
        chunk_preds = preds[0, -n_tail:, :4].astype(np.float32)
        if float(np.min(chunk_preds)) < -0.05 or float(np.max(chunk_preds)) > 1.05:
            chunk_preds = 1.0 / (1.0 + np.exp(-np.clip(chunk_preds, -20.0, 20.0)))

        # AOSC Cache update: append new embeddings to FIFO, spill oldest FIFO frames into compressed spkcache
        new_embs = chunk_embs[:, :n_valid_emb, :]
        combined_fifo = np.concatenate([self._fifo, new_embs], axis=1)
        if combined_fifo.shape[1] > self._max_fifo:
            spill_n = combined_fifo.shape[1] - self._max_fifo
            spilled = combined_fifo[:, :spill_n, :]
            self._fifo = combined_fifo[:, spill_n:, :]
            combined_cache = np.concatenate([self._spkcache, spilled], axis=1)
            if combined_cache.shape[1] > self._max_spkcache:
                # Retain arrival-order oldest anchor slots + most recent frames within max_spkcache
                anchor_n = min(48, self._max_spkcache // 4)
                recent_n = self._max_spkcache - anchor_n
                self._spkcache = np.concatenate(
                    [combined_cache[:, :anchor_n, :], combined_cache[:, -recent_n:, :]], axis=1
                )
            else:
                self._spkcache = combined_cache
        else:
            self._fifo = combined_fifo

        slot_means = np.mean(chunk_preds, axis=0)
        slot_max = np.max(chunk_preds, axis=0)
        active_speakers = [int(i) for i in range(4) if float(slot_max[i]) >= self._active_th]
        frame_active_counts = np.sum(chunk_preds >= self._active_th, axis=1)
        overlap_detected = bool(np.any(frame_active_counts >= 2))

        dom_slot: Optional[int] = None
        dom_label = ""
        if active_speakers:
            dom_slot = int(max(active_speakers, key=lambda idx: float(slot_means[idx])))
            dom_label = self._label_for_slot(dom_slot)

        self._last_result = SortformerStepResult(
            active_speakers=active_speakers,
            dominant_speaker_slot=dom_slot,
            dominant_speaker_label=dom_label,
            overlap_detected=overlap_detected,
            slot_max_probs=[round(float(x), 4) for x in slot_max],
            latency_ms=lat_ms,
            frames_processed=int(chunk_preds.shape[0]),
        )
        return self._last_result
