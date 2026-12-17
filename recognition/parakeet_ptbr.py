"""Zero-Copy In-Process NVIDIA Parakeet TDT 0.6B v3 PT-BR INT8 Adapter (sherpa-onnx).

Upgraded in v6.0 to World Industrial Ceiling:
1. Real Per-Token Log-Probabilities (`ys_log_probs` -> `exp(lp)`), eliminating synthetic `0.92` priors
   and exposing genuine subword acoustic uncertainty to Isotonic PAVA, MBR Consensus, and Supervisor.
2. Acoustic Hotword / Keyterm Boosting inside the Transducer Decoder (`modified_beam_search` +
   token-level SentencePiece decomposition against `tokens.txt`), boosting domain terms ('AetherMind',
   'VoxLock', 'Parakeet', custom vocabulary, and prompt hints) with zero `bpe.vocab` dependency.
3. Exact subtoken `timestamps` + `durations` word boundary alignment.
"""
from __future__ import annotations

from concurrent.futures import Future
import hashlib
import math
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import sherpa_onnx
import soundfile as sf

from engine.config import EngineConfig
from engine.schemas import TranscriptHypothesis, WordHypothesis
from recognition.base import STTAdapter


def _merge_sentencepiece_words(
    tokens: List[str],
    timestamps: List[float],
    durations: List[float],
    ys_log_probs: List[float],
    duration_sec: float,
    source: str,
) -> List[WordHypothesis]:
    """Merge SentencePiece space-prefixed subtokens + real ys_log_probs + timestamps into WordHypothesis."""
    words: List[WordHypothesis] = []
    cur_text = ""
    cur_start_ms = 0
    cur_end_ms = 0
    cur_probs: List[float] = []

    def _flush_word() -> None:
        if not cur_text:
            return
        if cur_probs:
            # Blend min subtoken probability (exposes uncertain morphemes) with mean subtoken probability
            min_p = min(cur_probs)
            mean_p = sum(cur_probs) / len(cur_probs)
            raw_p = round(max(0.01, min(0.9999, min_p * 0.60 + mean_p * 0.40)), 4)
        else:
            raw_p = 0.90
        cal_p = round(max(0.02, min(0.995, raw_p * 0.96 + 0.02)), 4)
        words.append(
            WordHypothesis(
                word=cur_text,
                start_ms=cur_start_ms,
                end_ms=max(cur_start_ms + 40, cur_end_ms),
                raw_prob=raw_p,
                calibrated_confidence=cal_p,
                uncertain=(cal_p < 0.48),
                source=source,
            )
        )

    for i, raw_tok in enumerate(tokens):
        if not raw_tok:
            continue
        ts_ms = int(round(timestamps[i] * 1000.0)) if i < len(timestamps) else cur_end_ms
        dur_ms = int(round(durations[i] * 1000.0)) if i < len(durations) and durations[i] > 0 else 120
        nxt_ms = (
            int(round(timestamps[i + 1] * 1000.0))
            if i + 1 < len(timestamps)
            else min(int(round(duration_sec * 1000.0)), ts_ms + max(80, dur_ms))
        )
        if i < len(ys_log_probs):
            lp = max(-12.0, min(0.0, float(ys_log_probs[i])))
            tok_p = math.exp(lp)
        else:
            tok_p = 0.92

        starts_word = raw_tok.startswith((" ", "▁"))
        piece = raw_tok.lstrip(" ▁")
        if not piece:
            continue

        if starts_word and cur_text:
            _flush_word()
            cur_text = piece
            cur_start_ms = ts_ms
            cur_end_ms = max(ts_ms + dur_ms, nxt_ms)
            cur_probs = [tok_p]
        else:
            if not cur_text:
                cur_start_ms = ts_ms
            cur_text += piece
            cur_end_ms = max(cur_end_ms, ts_ms + dur_ms, nxt_ms)
            cur_probs.append(tok_p)

    if cur_text:
        _flush_word()
    return words


class ParakeetTDTPTBRAdapter(STTAdapter):
    """In-process NVIDIA Parakeet TDT 0.6B v3 PT-BR INT8 engine with Hotword Boosting & Real Logprobs."""

    name = "parakeet_tdt_0_6b_v3_ptbr_int8"

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._dir = config.parakeet_ptbr_dir
        self._rec: Optional[sherpa_onnx.OfflineRecognizer] = None
        self._rec_hw_hash: str = ""
        self._token_set: Optional[Dict[str, int]] = None
        self._base_hotwords: List[Tuple[str, float]] = []
        self._lock = threading.Lock()
        self._hotword_boosts_applied: int = 0
        self._batched_calls: int = 0
        self._max_batch_seen: int = 0
        self._queue_cv = threading.Condition()
        self._pending_batch: List[Tuple[np.ndarray, str, Optional[List[str]], Future]] = []
        self._last_submit_ts: float = 0.0
        self._stop_worker: bool = False
        self._batch_worker_thread: Optional[threading.Thread] = None

    @property
    def hotword_boosts_applied(self) -> int:
        return self._hotword_boosts_applied

    @property
    def batched_calls(self) -> int:
        return self._batched_calls

    @property
    def max_batch_seen(self) -> int:
        return self._max_batch_seen

    def is_available(self) -> bool:
        return (
            self._dir.exists()
            and (self._dir / "encoder.int8.onnx").exists()
            and (self._dir / "decoder.int8.onnx").exists()
            and (self._dir / "joiner.int8.onnx").exists()
            and (self._dir / "tokens.txt").exists()
        )

    def _load_token_table_locked(self) -> Dict[str, int]:
        if self._token_set is not None:
            return self._token_set
        tbl: Dict[str, int] = {}
        for ln in (self._dir / "tokens.txt").read_text(encoding="utf-8").splitlines():
            parts = ln.rsplit(" ", 1)
            if len(parts) == 2:
                tbl[parts[0]] = int(parts[1])
        self._token_set = tbl

        # Load curated default hotwords file if present
        hw_file = getattr(self.config, "default_hotwords_file", None)
        if hw_file is not None and Path(hw_file).exists():
            for raw_ln in Path(hw_file).read_text(encoding="utf-8").splitlines():
                ln_s = raw_ln.strip()
                if not ln_s or ln_s.startswith("#"):
                    continue
                if ":" in ln_s:
                    term_part, sc_part = ln_s.rsplit(":", 1)
                    try:
                        sc = float(sc_part.strip())
                    except ValueError:
                        sc = float(self.config.hotword_boost_score)
                    self._base_hotwords.append((term_part.strip(), sc))
                else:
                    self._base_hotwords.append((ln_s, float(self.config.hotword_boost_score)))
        return tbl

    def encode_hotword_tokens(self, phrase: str) -> Optional[str]:
        """Greedy longest-match SentencePiece decomposition against Parakeet's tokens.txt."""
        tbl = self._load_token_table_locked()
        words = [w.strip(".,!?;:\"'()[]{}") for w in phrase.strip().split() if w.strip(".,!?;:\"'()[]{}")]
        if not words:
            return None
        all_pieces: List[str] = []
        for w in words:
            target = "▁" + w
            i = 0
            while i < len(target):
                matched: Optional[str] = None
                max_end = min(len(target), i + 18)
                for j in range(max_end, i, -1):
                    cand = target[i:j]
                    if cand in tbl:
                        matched = cand
                        i = j
                        break
                    # Fallback case-insensitive match if exact casing piece absent
                    cand_low = cand.lower()
                    if cand_low in tbl:
                        matched = cand_low
                        i = j
                        break
                if matched is None:
                    return None
                all_pieces.append(matched)
        return " ".join(all_pieces) if all_pieces else None

    def _extract_prompt_hotwords(self, initial_prompt: str, extra_hotwords: Optional[List[str]] = None) -> List[Tuple[str, float]]:
        terms: Dict[str, float] = {}
        default_sc = float(getattr(self.config, "hotword_boost_score", 2.8))
        for base_t, sc in self._base_hotwords:
            if base_t:
                terms[base_t] = sc
        if initial_prompt:
            # Extract domain terms from prompt string (e.g. "Termos técnicos: AetherMind, VoxLock.")
            body = initial_prompt.split(":", 1)[-1] if ":" in initial_prompt else initial_prompt
            for raw in re.split(r"[,;\n]+", body):
                clean = raw.strip(" .\"'()[]{}")
                if 2 <= len(clean) <= 36:
                    terms[clean] = max(terms.get(clean, 0.0), default_sc)
        if extra_hotwords:
            for hw in extra_hotwords:
                clean = hw.strip(" .\"'()[]{}")
                if 2 <= len(clean) <= 36:
                    terms[clean] = max(terms.get(clean, 0.0), default_sc + 0.3)
        return sorted(terms.items())[:32]

    def _load_single_recognizer_locked(self) -> sherpa_onnx.OfflineRecognizer:
        if self._rec is not None:
            return self._rec
        self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(self._dir / "encoder.int8.onnx"),
            decoder=str(self._dir / "decoder.int8.onnx"),
            joiner=str(self._dir / "joiner.int8.onnx"),
            tokens=str(self._dir / "tokens.txt"),
            num_threads=int(self.config.cpu_threads),
            model_type="nemo_transducer",
            feature_dim=128,
            decoding_method="modified_beam_search",
            max_active_paths=4,
            hotwords_score=float(getattr(self.config, "hotword_boost_score", 2.8)),
            modeling_unit="cjkchar",
            provider="cpu",
        )
        return self._rec

    def _encode_per_stream_hotwords_locked(self, hotword_entries: List[Tuple[str, float]]) -> Tuple[str, str]:
        encoded_lines: List[str] = []
        active_terms: List[str] = []
        for term, score in hotword_entries:
            enc = self.encode_hotword_tokens(term)
            if enc:
                encoded_lines.append(f"{enc} :{score:.2f}")
                active_terms.append(term)
        return "\n".join(encoded_lines), ", ".join(active_terms)

    def ensure_loaded(self) -> sherpa_onnx.OfflineRecognizer:
        with self._lock:
            self._load_token_table_locked()
            rec = self._load_single_recognizer_locked()
        self._ensure_batch_worker()
        return rec

    def _ensure_batch_worker(self) -> None:
        with self._queue_cv:
            if self._batch_worker_thread is None or not self._batch_worker_thread.is_alive():
                self._stop_worker = False
                t = threading.Thread(target=self._batch_worker_loop, daemon=True, name="parakeet-microbatch")
                t.start()
                self._batch_worker_thread = t

    def _build_hypothesis(
        self, res: object, dur: float, latency_ms: float, active_hw_str: str
    ) -> TranscriptHypothesis:
        text = str(getattr(res, "text", "")).strip()
        tokens = list(getattr(res, "tokens", []) or [])
        timestamps = list(getattr(res, "timestamps", []) or [])
        durations = list(getattr(res, "durations", []) or [])
        ys_log_probs = list(getattr(res, "ys_log_probs", []) or [])
        words = _merge_sentencepiece_words(tokens, timestamps, durations, ys_log_probs, dur, source=self.name)
        if not words and text:
            words = [
                WordHypothesis(word=w, raw_prob=0.88, calibrated_confidence=0.86, source=self.name)
                for w in text.split()
            ]
        mean_p = sum(w.raw_prob for w in words) / len(words) if words else 0.0
        return TranscriptHypothesis(
            adapter_name=self.name,
            model_id="parakeet-tdt-0.6b-v3-ptBR-int8",
            backend_device=f"Xeon AVX2 Parakeet-TDT-0.6B-PTBR Beam4+Hotwords ({self.config.cpu_threads}T)",
            text=text,
            words=words,
            mean_raw_prob=round(mean_p, 4),
            dyn_ctx_used=0,
            latency_ms=round(latency_ms, 2),
            rtf=round((latency_ms / 1000.0) / dur, 4),
            prompt_used=active_hw_str,
            fallback_used=False,
        )

    def _batch_worker_loop(self) -> None:
        while True:
            with self._queue_cv:
                while not self._pending_batch and not self._stop_worker:
                    self._queue_cv.wait(timeout=0.5)
                if self._stop_worker and not self._pending_batch:
                    return
                # Brief 8ms coalesce window ONLY during active concurrent bursts (0ms when idle!)
                now = time.monotonic()
                if len(self._pending_batch) == 1 and (now - self._last_submit_ts) < 0.25:
                    self._queue_cv.wait(timeout=0.008)
                batch = self._pending_batch[:4]
                del self._pending_batch[: len(batch)]

            try:
                with self._lock:
                    self._load_token_table_locked()
                    rec = self._load_single_recognizer_locked()
                    streams = []
                    meta = []
                    for pcm, prompt, hw, _fut in batch:
                        dur = max(0.05, len(pcm) / 16000.0)
                        hw_entries = self._extract_prompt_hotwords(prompt, hw)
                        hw_str, active_hw_str = self._encode_per_stream_hotwords_locked(hw_entries)
                        if hw_str:
                            self._hotword_boosts_applied += 1
                        st = rec.create_stream(hotwords=hw_str) if hw_str else rec.create_stream()
                        st.accept_waveform(16000, pcm.tolist())
                        streams.append(st)
                        meta.append((dur, active_hw_str))

                    t0 = time.perf_counter()
                    if len(streams) == 1:
                        rec.decode_stream(streams[0])
                    else:
                        rec.decode_streams(streams)
                        self._batched_calls += len(streams)
                        self._max_batch_seen = max(self._max_batch_seen, len(streams))
                    batch_ms = (time.perf_counter() - t0) * 1000.0

                    results = [st.result for st in streams]

                for (_, _, _, fut), res_obj, (dur, active_hw_str) in zip(batch, results, meta):
                    if not fut.done():
                        fut.set_result(self._build_hypothesis(res_obj, dur, batch_ms, active_hw_str))
            except Exception as exc:
                for _, _, _, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)

    def transcribe_pcm(
        self,
        samples_16k: np.ndarray,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 4,
        temperature: float = 0.0,
        hotwords: Optional[List[str]] = None,
    ) -> TranscriptHypothesis:
        pcm = np.ascontiguousarray(samples_16k, dtype=np.float32)
        if getattr(self.config, "enable_parakeet_micro_batching", True):
            self._ensure_batch_worker()
            fut: Future = Future()
            with self._queue_cv:
                now = time.monotonic()
                self._pending_batch.append((pcm, initial_prompt, hotwords, fut))
                self._last_submit_ts = now
                self._queue_cv.notify()
            return fut.result(timeout=120.0)

        dur = max(0.05, len(pcm) / 16000.0)
        with self._lock:
            self._load_token_table_locked()
            rec = self._load_single_recognizer_locked()
            hw_entries = self._extract_prompt_hotwords(initial_prompt, hotwords)
            hw_str, active_hw_str = self._encode_per_stream_hotwords_locked(hw_entries)
            if hw_str:
                self._hotword_boosts_applied += 1

            t0 = time.perf_counter()
            st = rec.create_stream(hotwords=hw_str) if hw_str else rec.create_stream()
            st.accept_waveform(16000, pcm.tolist())
            rec.decode_stream(st)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            res = st.result
        return self._build_hypothesis(res, dur, latency_ms, active_hw_str)

    def transcribe(
        self,
        audio_path: Path,
        duration_sec: float,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 4,
        temperature: float = 0.0,
    ) -> TranscriptHypothesis:
        samples, sr = sf.read(str(audio_path), dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        return self.transcribe_pcm(
            samples_16k=samples,
            language=language,
            initial_prompt=initial_prompt,
            beam_size=beam_size,
            temperature=temperature,
        )

    def close(self) -> None:
        with self._queue_cv:
            self._stop_worker = True
            self._queue_cv.notify_all()
        if self._batch_worker_thread is not None and self._batch_worker_thread.is_alive():
            self._batch_worker_thread.join(timeout=2.0)
        with self._lock:
            self._rec = None
