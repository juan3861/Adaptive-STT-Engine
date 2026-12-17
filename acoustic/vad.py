"""Silero VAD v5 Engine: Native C++ sherpa-onnx VoiceActivityDetector + ONNXRuntime / energy fallback."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np


class SileroVADEngine:
    """Dual-Engine Native C++ Voice Activity Detection (Silero VAD v5 + Agora TEN-VAD) at 16 kHz."""

    def __init__(
        self,
        model_path: Path,
        threshold: float = 0.35,
        min_speech_ms: int = 180,
        pad_ms: int = 80,
        ten_vad_path: Optional[Path] = None,
    ) -> None:
        self.model_path = model_path
        self.ten_vad_path = ten_vad_path or (model_path.parent / "ten-vad.onnx")
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.pad_ms = pad_ms
        self._lock = threading.Lock()
        self._sherpa_vad: Any = None
        self._ten_vad: Any = None
        self._ort_session: Any = None
        self._session: Any = None  # Kept non-None whenever real Silero/TEN ONNX is loaded (for /health)

        if self.ten_vad_path.exists():
            try:
                import sherpa_onnx  # type: ignore

                tcfg = sherpa_onnx.VadModelConfig(
                    ten_vad=sherpa_onnx.TenVadModelConfig(
                        model=str(self.ten_vad_path),
                        threshold=0.45,
                        min_silence_duration=0.25,
                        min_speech_duration=float(self.min_speech_ms) / 1000.0,
                        window_size=256,
                    ),
                    sample_rate=16000,
                    num_threads=2,
                    provider="cpu",
                )
                self._ten_vad = sherpa_onnx.VoiceActivityDetector(tcfg, buffer_size_in_seconds=120)
            except Exception:
                self._ten_vad = None

        if self.model_path.exists():
            # 1. Prefer native C++ sherpa_onnx.VoiceActivityDetector (fastest, zero Python frame loop)
            try:
                import sherpa_onnx  # type: ignore

                vcfg = sherpa_onnx.VadModelConfig(
                    silero_vad=sherpa_onnx.SileroVadModelConfig(
                        model=str(self.model_path),
                        threshold=float(self.threshold),
                        min_silence_duration=0.25,
                        min_speech_duration=float(self.min_speech_ms) / 1000.0,
                        window_size=512,
                    ),
                    sample_rate=16000,
                    num_threads=2,
                    provider="cpu",
                )
                self._sherpa_vad = sherpa_onnx.VoiceActivityDetector(vcfg, buffer_size_in_seconds=120)
                self._session = self._sherpa_vad
            except Exception:
                self._sherpa_vad = None

            # 2. Secondary fallback: onnxruntime if properly installed
            if self._sherpa_vad is None:
                try:
                    import onnxruntime as ort  # type: ignore

                    if hasattr(ort, "SessionOptions") and hasattr(ort, "InferenceSession"):
                        opts = ort.SessionOptions()
                        opts.intra_op_num_threads = 2
                        opts.inter_op_num_threads = 1
                        self._ort_session = ort.InferenceSession(
                            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
                        )
                        self._session = self._ort_session
                except Exception:
                    self._ort_session = None

        if self._session is None and self._ten_vad is not None:
            self._session = self._ten_vad

    @property
    def ten_vad_loaded(self) -> bool:
        return self._ten_vad is not None

    def detect_ten_vad_spans(self, samples_16k: np.ndarray) -> List[Tuple[int, int]]:
        """Run Agora TEN-VAD (16ms window_size=256) for ultra-fast speech boundary & false-positive check."""
        if self._ten_vad is None or len(samples_16k) < 256:
            return []
        n = len(samples_16k)
        chunk = 256
        total_ms = int(round(n * 1000.0 / 16000.0))
        pcm = np.ascontiguousarray(samples_16k, dtype=np.float32)
        raw_spans: List[Tuple[int, int]] = []
        with self._lock:
            self._ten_vad.reset()
            for i in range(0, n, chunk):
                sl = pcm[i : i + chunk]
                if len(sl) < chunk:
                    sl = np.pad(sl, (0, chunk - len(sl)))
                self._ten_vad.accept_waveform(sl.tolist())
            self._ten_vad.flush()
            while not self._ten_vad.empty():
                seg = self._ten_vad.front
                s_ms = max(0, int(round(seg.start * 1000.0 / 16000.0)))
                e_ms = min(total_ms, int(round((seg.start + len(seg.samples)) * 1000.0 / 16000.0)))
                if e_ms > s_ms:
                    raw_spans.append((s_ms, e_ms))
                self._ten_vad.pop()
        return raw_spans

    def _detect_via_sherpa(self, samples_16k: np.ndarray) -> Tuple[List[Tuple[int, int]], np.ndarray]:
        n = len(samples_16k)
        chunk = 512
        n_frames = max(1, int(np.ceil(n / chunk)))
        total_ms = int(round(n * 1000.0 / 16000.0))
        pcm = np.ascontiguousarray(samples_16k, dtype=np.float32)

        raw_spans: List[Tuple[int, int]] = []
        with self._lock:
            self._sherpa_vad.reset()
            for i in range(0, n, chunk):
                sl = pcm[i : i + chunk]
                if len(sl) < chunk:
                    sl = np.pad(sl, (0, chunk - len(sl)))
                self._sherpa_vad.accept_waveform(sl.tolist())
            self._sherpa_vad.flush()
            while not self._sherpa_vad.empty():
                seg = self._sherpa_vad.front
                s_ms = max(0, int(round(seg.start * 1000.0 / 16000.0)))
                e_ms = min(total_ms, int(round((seg.start + len(seg.samples)) * 1000.0 / 16000.0)))
                if e_ms > s_ms:
                    raw_spans.append((s_ms, e_ms))
                self._sherpa_vad.pop()

        # Merge adjacent spans separated by brief pauses (< 240 ms) with pad_ms padding
        merged: List[Tuple[int, int]] = []
        for s_ms, e_ms in raw_spans:
            s_pad = max(0, s_ms - self.pad_ms)
            e_pad = min(total_ms, e_ms + self.pad_ms)
            if merged and s_pad <= merged[-1][1] + 240:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e_pad))
            else:
                merged.append((s_pad, e_pad))

        # Reconstruct smooth frame probability envelope aligned to 32ms frames
        probs = np.full(n_frames, 0.05, dtype=np.float32)
        for s_ms, e_ms in merged:
            f0 = max(0, min(n_frames - 1, int(s_ms // 32)))
            f1 = max(f0 + 1, min(n_frames, int(np.ceil(e_ms / 32.0))))
            probs[f0:f1] = 0.92
        return merged, probs

    def frame_probabilities(self, samples_16k: np.ndarray) -> np.ndarray:
        """Return speech probability per 32ms (512-sample) frame."""
        n = len(samples_16k)
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        if self._sherpa_vad is not None:
            _, probs = self._detect_via_sherpa(samples_16k)
            return probs

        chunk = 512
        ctx_len = 64
        n_frames = int(np.ceil(n / chunk))
        padded = np.pad(samples_16k.astype(np.float32), (0, n_frames * chunk - n))

        if self._ort_session is None:
            frames = padded.reshape(n_frames, chunk)
            rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
            p15 = float(np.percentile(rms, 15))
            snr_lin = rms / max(1e-5, p15 * 1.8)
            return np.clip((snr_lin - 1.0) / 3.0, 0.0, 1.0).astype(np.float32)

        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, ctx_len), dtype=np.float32)
        sr_arr = np.array(16000, dtype=np.int64)
        probs = np.zeros(n_frames, dtype=np.float32)

        for i in range(n_frames):
            frame = padded[i * chunk : (i + 1) * chunk].reshape(1, chunk)
            inp = np.concatenate([context, frame], axis=1)
            out, state = self._ort_session.run(None, {"input": inp, "state": state, "sr": sr_arr})
            probs[i] = float(out[0, 0])
            context = frame[:, -ctx_len:]

        return probs

    def detect_speech_spans(self, samples_16k: np.ndarray) -> Tuple[List[Tuple[int, int]], np.ndarray]:
        """Return merged speech spans [(start_ms, end_ms), ...] and per-frame probabilities."""
        if len(samples_16k) == 0:
            return [], np.zeros(0, dtype=np.float32)

        if self._sherpa_vad is not None:
            return self._detect_via_sherpa(samples_16k)

        probs = self.frame_probabilities(samples_16k)
        total_ms = int(round(len(samples_16k) * 1000.0 / 16000.0))
        if len(probs) == 0:
            return [], probs

        frame_ms = 32  # 512 / 16000
        active = probs >= self.threshold
        raw_spans: List[Tuple[int, int]] = []
        in_speech = False
        start_idx = 0
        for idx, val in enumerate(active):
            if val and not in_speech:
                in_speech = True
                start_idx = idx
            elif not val and in_speech:
                in_speech = False
                raw_spans.append((start_idx * frame_ms, idx * frame_ms))
        if in_speech:
            raw_spans.append((start_idx * frame_ms, min(total_ms, len(probs) * frame_ms)))

        merged: List[Tuple[int, int]] = []
        for s_ms, e_ms in raw_spans:
            if (e_ms - s_ms) < self.min_speech_ms:
                continue
            s_pad = max(0, s_ms - self.pad_ms)
            e_pad = min(total_ms, e_ms + self.pad_ms)
            if merged and s_pad <= merged[-1][1] + 240:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e_pad))
            else:
                merged.append((s_pad, e_pad))

        return merged, probs
