"""Orthogonal Secondary ASR Adapter: NVIDIA NeMo FastConformer Hybrid Large PT-BR INT8 (sherpa-onnx).

Provides true architectural decorrelation against OpenAI Whisper (Conformer-CTC vs Transformer Seq2Seq),
running purely on Xeon AVX2 CPU threads so RX 580 VRAM remains 100% uncontested.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import sherpa_onnx
import soundfile as sf

from engine.config import EngineConfig
from engine.schemas import TranscriptHypothesis, WordHypothesis
from recognition.base import STTAdapter


def _merge_sentencepiece_tokens(tokens: List[str], timestamps_s: List[float], source: str) -> List[WordHypothesis]:
    """Merge SentencePiece subword tokens (leading space or '▁') into full words with timestamps."""
    words: List[WordHypothesis] = []
    cur_w = ""
    cur_start = 0
    cur_end = 0

    def flush() -> None:
        nonlocal cur_w, cur_start, cur_end
        cleaned = cur_w.strip()
        if cleaned:
            words.append(
                WordHypothesis(
                    word=cleaned,
                    start_ms=cur_start,
                    end_ms=max(cur_start + 40, cur_end),
                    raw_prob=0.64,
                    calibrated_confidence=0.64,
                    source=source,
                )
            )
        cur_w = ""

    for idx, tok in enumerate(tokens):
        ts_ms = int(round((timestamps_s[idx] if idx < len(timestamps_s) else 0.0) * 1000.0))
        starts_new = tok.startswith(" ") or tok.startswith("▁")
        norm_tok = tok.replace("▁", " ")
        if starts_new:
            flush()
            cur_w = norm_tok
            cur_start = ts_ms
            cur_end = ts_ms + 80
        else:
            if not cur_w:
                cur_start = ts_ms
            cur_w += norm_tok
            cur_end = max(cur_end, ts_ms + 80)

    flush()
    return words


class SherpaFastConformerAdapter(STTAdapter):
    """NVIDIA NeMo FastConformer Hybrid Large Portuguese INT8 via sherpa-onnx."""

    name = "sherpa_nemo_fastconformer_pt_int8"

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._recognizer: Optional[sherpa_onnx.OfflineRecognizer] = None
        self._model_file = config.fastconformer_dir / "model.int8.onnx"
        self._tokens_file = config.fastconformer_dir / "tokens.txt"

    def is_available(self) -> bool:
        return self._model_file.exists() and self._tokens_file.exists()

    def _ensure_loaded(self) -> sherpa_onnx.OfflineRecognizer:
        if self._recognizer is None:
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
                model=str(self._model_file),
                tokens=str(self._tokens_file),
                num_threads=min(8, self.config.cpu_threads),
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                debug=False,
                provider="cpu",
            )
        return self._recognizer

    def transcribe(
        self,
        audio_path: Path,
        duration_sec: float,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 1,
        temperature: float = 0.0,
    ) -> TranscriptHypothesis:
        rec = self._ensure_loaded()
        t0 = time.perf_counter()
        samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1).astype(np.float32)

        # Chunk seamlessly at 28s boundaries if audio is long
        chunk_len = sr * 28
        all_words: List[WordHypothesis] = []
        texts: List[str] = []

        for offset in range(0, max(1, len(samples)), chunk_len):
            seg = samples[offset : offset + chunk_len]
            if len(seg) < 400:
                continue
            stream = rec.create_stream()
            stream.accept_waveform(sr, seg.tolist())
            rec.decode_stream(stream)
            res = stream.result
            t_str = str(res.text).strip()
            if t_str:
                texts.append(t_str)
            offset_ms = int(round(offset * 1000.0 / sr))
            seg_words = _merge_sentencepiece_tokens(list(res.tokens), list(res.timestamps), source=self.name)
            for w in seg_words:
                w.start_ms += offset_ms
                w.end_ms += offset_ms
                all_words.append(w)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        full_text = " ".join(texts).strip()
        if not all_words and full_text:
            all_words = [
                WordHypothesis(word=w, raw_prob=0.64, calibrated_confidence=0.64, source=self.name)
                for w in full_text.split()
            ]

        rtf = (latency_ms / 1000.0) / max(0.05, duration_sec)
        return TranscriptHypothesis(
            adapter_name=self.name,
            model_id="stt_pt_fastconformer_hybrid_large_pc-int8",
            backend_device="Xeon E5-2697 v3 AVX2 (sherpa-onnx INT8)",
            text=full_text,
            words=all_words,
            mean_raw_prob=0.64 if all_words else 0.0,
            dyn_ctx_used=0,
            latency_ms=round(latency_ms, 2),
            rtf=round(rtf, 4),
            prompt_used="",
            fallback_used=False,
        )
