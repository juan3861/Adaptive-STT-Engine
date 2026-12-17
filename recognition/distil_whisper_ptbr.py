"""Lazy Surgical 3rd-Judge Adapter: Distil-Whisper Large-v3 PT-BR INT8 (sherpa-onnx).

Loaded strictly on demand (lazy) ONLY when Parakeet TDT 0.6B PT-BR (CPU) and
Whisper Large-v3-Turbo Q8 (RX 580 Vulkan) disagree on one or more words.
Decodes ONLY a surgical ±1.2s micro-span around the disputed word(s) so a
3-architecture 2-vs-1 vote resolves PT-BR diminutives, idioms, and numbers
('rapidinho', 'segundinhos', '10 MB', 'bagulheira') without slowing the fast path.
"""
from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import sherpa_onnx

from engine.config import EngineConfig
from engine.schemas import TranscriptHypothesis, WordHypothesis
from recognition.base import STTAdapter


class DistilWhisperPTBRAdapter(STTAdapter):
    """On-demand OOM-safe Distil-Whisper Large-v3 PT-BR specialist judge."""

    name = "distil_whisper_large_v3_ptbr_int8"

    def __init__(self, config: EngineConfig, idle_unload_sec: float = 90.0) -> None:
        self.config = config
        self._dir = config.distil_whisper_ptbr_dir
        self._rec: Optional[sherpa_onnx.OfflineRecognizer] = None
        self._lock = threading.Lock()
        self._load_failed_until: float = 0.0
        self._idle_unload_sec = idle_unload_sec
        self._evict_timer: Optional[threading.Timer] = None

    def is_available(self) -> bool:
        return (
            time.monotonic() >= self._load_failed_until
            and self._dir.exists()
            and (self._dir / "encoder.int8.onnx").exists()
            and (self._dir / "decoder.int8.onnx").exists()
            and (self._dir / "tokens.txt").exists()
        )

    def _schedule_idle_unload_locked(self) -> None:
        if self._evict_timer is not None:
            self._evict_timer.cancel()
        if self._idle_unload_sec > 0:
            t = threading.Timer(self._idle_unload_sec, self.unload)
            t.daemon = True
            t.start()
            self._evict_timer = t

    def unload(self) -> None:
        """Release ~1.1 GB ONNX encoder/decoder commit memory after idle TTL."""
        with self._lock:
            if self._evict_timer is not None:
                self._evict_timer.cancel()
                self._evict_timer = None
            if self._rec is not None:
                self._rec = None
                gc.collect()

    def _ensure_loaded(self) -> Optional[sherpa_onnx.OfflineRecognizer]:
        with self._lock:
            if self._rec is not None:
                self._schedule_idle_unload_locked()
                return self._rec
            if not self.is_available():
                return None
            try:
                self._rec = sherpa_onnx.OfflineRecognizer.from_whisper(
                    encoder=str(self._dir / "encoder.int8.onnx"),
                    decoder=str(self._dir / "decoder.int8.onnx"),
                    tokens=str(self._dir / "tokens.txt"),
                    language="pt",
                    task="transcribe",
                    num_threads=min(6, int(self.config.cpu_threads)),
                    provider="cpu",
                )
                self._schedule_idle_unload_locked()
                return self._rec
            except Exception:
                # Backoff 60s under Windows virtual commit pressure instead of permanently disabling
                self._load_failed_until = time.monotonic() + 60.0
                return None

    def transcribe_span_pcm(
        self,
        samples_16k: np.ndarray,
        start_ms: int,
        end_ms: int,
        pad_ms: int = 1200,
    ) -> Optional[TranscriptHypothesis]:
        """Decode ONLY a surgical [start_ms - pad_ms, end_ms + pad_ms] slice (< 30s)."""
        rec = self._ensure_loaded()
        if rec is None or len(samples_16k) < 1600:
            return None

        total_ms = int(round(len(samples_16k) * 1000.0 / 16000.0))
        s_ms = max(0, start_ms - pad_ms)
        e_ms = min(total_ms, end_ms + pad_ms)
        # Keep strictly under 28s for Whisper 30s limit
        if (e_ms - s_ms) > 28000:
            e_ms = s_ms + 28000

        s_i = max(0, int(s_ms * 16))
        e_i = min(len(samples_16k), int(e_ms * 16))
        crop = np.ascontiguousarray(samples_16k[s_i:e_i], dtype=np.float32)
        if len(crop) < 1600:
            return None

        dur = max(0.05, len(crop) / 16000.0)
        with self._lock:
            t0 = time.perf_counter()
            st = rec.create_stream()
            st.accept_waveform(16000, crop.tolist())
            rec.decode_stream(st)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            text = str(st.result.text).strip()
            self._schedule_idle_unload_locked()

        raw_words = [w for w in text.split() if w.strip()]
        step_ms = int(round((e_ms - s_ms) / max(1, len(raw_words))))
        words = [
            WordHypothesis(
                word=w,
                start_ms=s_ms + idx * step_ms,
                end_ms=min(e_ms, s_ms + (idx + 1) * step_ms),
                raw_prob=0.90,
                calibrated_confidence=0.89,
                source=self.name,
            )
            for idx, w in enumerate(raw_words)
        ]
        return TranscriptHypothesis(
            adapter_name=self.name,
            model_id="distil-whisper-large-v3-ptbr-int8",
            backend_device=f"Xeon AVX2 Distil-Whisper-PTBR Surgical ({min(6, int(self.config.cpu_threads))}T)",
            text=text,
            words=words,
            mean_raw_prob=0.90 if words else 0.0,
            dyn_ctx_used=0,
            latency_ms=round(latency_ms, 2),
            rtf=round((latency_ms / 1000.0) / dur, 4),
            prompt_used="",
            fallback_used=False,
        )

    def transcribe(
        self,
        audio_path: Path,
        duration_sec: float,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 1,
        temperature: float = 0.0,
    ) -> TranscriptHypothesis:
        import soundfile as sf

        samples, _ = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1).astype(np.float32)
        res = self.transcribe_span_pcm(samples, 0, int(round(duration_sec * 1000.0)), pad_ms=0)
        if res is not None:
            return res
        return TranscriptHypothesis(
            adapter_name=self.name,
            model_id="distil-whisper-large-v3-ptbr-int8",
            backend_device="unavailable",
            text="",
            words=[],
            mean_raw_prob=0.0,
            latency_ms=0.0,
            rtf=0.0,
            fallback_used=True,
        )
