"""LiveKit Multilingual Semantic Turn Detector Q8 ONNX (Dual-Modality EOT Companion).

Runs `livekit/turn-detector` (`Qwen2.5-0.5B-Pruned` INT8 ONNX + Rust `tokenizers`)
on the streaming partial transcript in `< 35 ms` on Xeon CPU, preventing premature cutoffs
on syntactically incomplete PT-BR utterances while accelerating complete-question commits.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, Optional

import numpy as np
import onnxruntime as ort


@dataclass
class SemanticTurnPrediction:
    probability: float
    threshold: float
    complete: bool
    latency_ms: float
    model_used: str = "livekit-turn-detector-q8-onnx"


class LiveKitSemanticTurnDetector:
    """Thread-safe lazy LiveKit Semantic EOT detector with language-calibrated thresholds."""

    def __init__(self, model_dir: Path, default_language: str = "pt", idle_unload_sec: float = 240.0) -> None:
        self._dir = model_dir
        self._default_lang = default_language
        self._idle_unload_sec = idle_unload_sec
        self._lock = threading.Lock()
        self._sess: Optional[ort.InferenceSession] = None
        self._tok: Any = None
        self._thresholds: Dict[str, float] = {"pt": 0.0069, "en": 0.011}
        self._evict_timer: Optional[threading.Timer] = None
        self._failed_until: float = 0.0

    def is_available(self) -> bool:
        return (
            time.monotonic() >= self._failed_until
            and (self._dir / "onnx" / "model_q8.onnx").exists()
            and (self._dir / "tokenizer.json").exists()
        )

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
                self._tok = None
                gc.collect()

    def _ensure_loaded_locked(self) -> bool:
        if self._sess is not None and self._tok is not None:
            self._schedule_unload_locked()
            return True
        if not self.is_available():
            return False
        try:
            from tokenizers import Tokenizer  # type: ignore

            lang_file = self._dir / "languages.json"
            if lang_file.exists():
                raw_langs = json.loads(lang_file.read_text(encoding="utf-8"))
                for k, v in raw_langs.items():
                    if isinstance(v, dict) and "threshold" in v:
                        self._thresholds[k] = float(v["threshold"])

            self._tok = Tokenizer.from_file(str(self._dir / "tokenizer.json"))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.enable_mem_pattern = False
            opts.enable_cpu_mem_arena = False
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(
                str(self._dir / "onnx" / "model_q8.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._schedule_unload_locked()
            return True
        except Exception:
            self._failed_until = time.monotonic() + 60.0
            self._sess = None
            self._tok = None
            return False

    def predict(self, partial_text: str, language: Optional[str] = None) -> SemanticTurnPrediction:
        txt = partial_text.strip()
        lang = (language or self._default_lang).lower()
        th = float(self._thresholds.get(lang, self._thresholds.get("pt", 0.0069)))
        if not txt:
            return SemanticTurnPrediction(probability=0.0, threshold=th, complete=False, latency_ms=0.0)

        with self._lock:
            if not self._ensure_loaded_locked() or self._sess is None or self._tok is None:
                return SemanticTurnPrediction(probability=1.0, threshold=th, complete=True, latency_ms=0.0, model_used="fallback")
            t0 = time.perf_counter()
            prompt = f"<|im_start|>user\n{txt}"
            ids = self._tok.encode(prompt).ids[-128:]
            input_ids = np.array([ids], dtype=np.int64)
            out = self._sess.run(None, {"input_ids": input_ids})[0]
            prob = float(out[0, -1])
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._schedule_unload_locked()

        return SemanticTurnPrediction(
            probability=round(prob, 6),
            threshold=th,
            complete=(prob >= th),
            latency_ms=lat_ms,
        )
