"""Multi-Speaker Neural Diarization + Enrolled Owner Attribution (v6.0).

Uses native C++ `sherpa_onnx.OfflineSpeakerDiarization` combining:
1. `pyannote/segmentation-3.0` INT8 ONNX (`C:\VoiceRuntime_Models\sie\pyannote_seg3\model.int8.onnx`, 1.47 MB)
2. `NVIDIA NeMo TitaNet-Small` 192-D ONNX (`nemo_en_titanet_small.onnx`)

Automatically matches each diarized speaker cluster against Mestre Ruan's enrolled 192-D TitaNet
voiceprint (`target_voice_titanet_192d.npy`), labeling the matching speaker `"Mestre Ruan"` and
other speakers `"Speaker 1"`, `"Speaker 2"`, ..., and aligns every `WordHypothesis` to its speaker!
Includes 180s idle TTL eviction to keep idle RAM footprint minimal.
"""
from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import sherpa_onnx

from engine.schemas import WordHypothesis


@dataclass
class SpeakerSegment:
    start_ms: int
    end_ms: int
    speaker_label: str
    raw_cluster_id: int
    owner_similarity: Optional[float] = None


class NeuralSpeakerDiarizer:
    """Thread-safe C++ PyAnnote 3.0 + TitaNet 192-D multi-speaker diarizer with idle TTL eviction."""

    def __init__(
        self,
        segmentation_model_path: Path,
        embedding_model_path: Path,
        clustering_threshold: float = 0.48,
        owner_cosine_threshold: float = 0.40,
        idle_unload_sec: float = 180.0,
    ) -> None:
        self._seg_path = segmentation_model_path
        self._emb_path = embedding_model_path
        self._cluster_th = clustering_threshold
        self._owner_th = owner_cosine_threshold
        self._idle_unload_sec = idle_unload_sec
        self._lock = threading.Lock()
        self._sd: Optional[sherpa_onnx.OfflineSpeakerDiarization] = None
        self._evict_timer: Optional[threading.Timer] = None
        self._failed_until: float = 0.0

    def is_available(self) -> bool:
        return (
            time.monotonic() >= self._failed_until
            and self._seg_path.exists()
            and self._emb_path.exists()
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
            if self._sd is not None:
                self._sd = None
                gc.collect()

    def _ensure_loaded_locked(self) -> Optional[sherpa_onnx.OfflineSpeakerDiarization]:
        if self._sd is not None:
            self._schedule_unload_locked()
            return self._sd
        if not self.is_available():
            return None
        try:
            dcfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                        model=str(self._seg_path)
                    ),
                    num_threads=2,
                    provider="cpu",
                ),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self._emb_path),
                    num_threads=2,
                    provider="cpu",
                ),
                clustering=sherpa_onnx.FastClusteringConfig(
                    num_clusters=-1,
                    threshold=float(self._cluster_th),
                ),
                min_duration_on=0.25,
                min_duration_off=0.25,
            )
            self._sd = sherpa_onnx.OfflineSpeakerDiarization(dcfg)
            self._schedule_unload_locked()
            return self._sd
        except Exception:
            self._failed_until = time.monotonic() + 60.0
            return None

    def diarize_and_attribute(
        self,
        samples_16k: np.ndarray,
        words: List[WordHypothesis],
        enrolled_owner_embedding: Optional[np.ndarray] = None,
        extract_embedding_fn: Optional[Callable[[np.ndarray], Optional[np.ndarray]]] = None,
        owner_name: str = "Mestre Ruan",
    ) -> Tuple[List[WordHypothesis], List[Dict[str, Any]]]:
        """Run multi-speaker diarization, identify owner cluster, and tag every word + speaker turn."""
        if len(samples_16k) < 6400:
            return words, []

        with self._lock:
            sd = self._ensure_loaded_locked()
            if sd is None:
                return words, []
            raw_segs = sd.process(np.ascontiguousarray(samples_16k, dtype=np.float32)).sort_by_start_time()
            self._schedule_unload_locked()

        if not raw_segs:
            return words, []

        # Aggregate audio per cluster to test cosine similarity against Mestre Ruan's 192-D voiceprint
        cluster_audio: Dict[int, List[np.ndarray]] = {}
        for s in raw_segs:
            s_i = max(0, int(round(s.start * 16000)))
            e_i = min(len(samples_16k), int(round(s.end * 16000)))
            if e_i - s_i >= 2400:
                cluster_audio.setdefault(int(s.speaker), []).append(samples_16k[s_i:e_i])

        cluster_sims: Dict[int, float] = {}
        owner_cluster: Optional[int] = None
        best_owner_sim = -1.0

        if enrolled_owner_embedding is not None and extract_embedding_fn is not None:
            for cid, chunks in cluster_audio.items():
                joined = np.concatenate(chunks)[: 16000 * 6]
                if len(joined) >= 3200:
                    emb = extract_embedding_fn(joined)
                    if emb is not None:
                        sim = float(np.dot(emb, enrolled_owner_embedding))
                        cluster_sims[cid] = round(sim, 4)
                        if sim >= self._owner_th and sim > best_owner_sim:
                            best_owner_sim = sim
                            owner_cluster = cid

        # Assign human-readable labels: Mestre Ruan + Speaker 1, Speaker 2, ...
        cluster_labels: Dict[int, str] = {}
        guest_idx = 1
        for cid in sorted({int(s.speaker) for s in raw_segs}):
            if cid == owner_cluster:
                cluster_labels[cid] = owner_name
            else:
                cluster_labels[cid] = f"Speaker {guest_idx}"
                guest_idx += 1

        segments: List[SpeakerSegment] = [
            SpeakerSegment(
                start_ms=int(round(s.start * 1000.0)),
                end_ms=int(round(s.end * 1000.0)),
                speaker_label=cluster_labels[int(s.speaker)],
                raw_cluster_id=int(s.speaker),
                owner_similarity=cluster_sims.get(int(s.speaker)),
            )
            for s in raw_segs
        ]

        # Align each WordHypothesis to the diarized segment with maximum temporal overlap (or nearest midpoint)
        attributed_words: List[WordHypothesis] = []
        for w in words:
            wc = w.model_copy(deep=True)
            best_lbl: Optional[str] = None
            best_ov = -1
            w_mid = (wc.start_ms + wc.end_ms) * 0.5
            min_dist = 1e12
            nearest_lbl: Optional[str] = None

            for seg in segments:
                ov = min(wc.end_ms, seg.end_ms) - max(wc.start_ms, seg.start_ms)
                if ov > best_ov and ov > 0:
                    best_ov = ov
                    best_lbl = seg.speaker_label
                seg_mid = (seg.start_ms + seg.end_ms) * 0.5
                dist = abs(w_mid - seg_mid)
                if dist < min_dist:
                    min_dist = dist
                    nearest_lbl = seg.speaker_label

            wc.speaker = best_lbl if best_lbl is not None else nearest_lbl
            attributed_words.append(wc)

        # Build coalesced speaker_turns list
        turns: List[Dict[str, Any]] = []
        for w in attributed_words:
            spk = w.speaker or "Speaker 1"
            if turns and turns[-1]["speaker"] == spk:
                turns[-1]["text"] += " " + w.word
                turns[-1]["end_ms"] = max(turns[-1]["end_ms"], w.end_ms)
            else:
                turns.append(
                    {
                        "speaker": spk,
                        "start_ms": w.start_ms,
                        "end_ms": w.end_ms,
                        "text": w.word,
                    }
                )

        # If no words yet, still expose raw diarized acoustic turns
        if not turns:
            for seg in segments:
                turns.append(
                    {
                        "speaker": seg.speaker_label,
                        "start_ms": seg.start_ms,
                        "end_ms": seg.end_ms,
                        "owner_similarity": seg.owner_similarity,
                        "text": "",
                    }
                )

        return attributed_words, turns
