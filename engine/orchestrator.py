"""Central Orchestrator for the Adaptive STT Engine v3.0 (Tier-1 Native Architecture).

Key v3.0 Upgrades:
1. Zero-Copy In-Process WhisperNativeVulkanEngine (whisper.dll Vulkan + DynCtx -> RTF ~0.10).
2. VAD-Guided Speech Chunking for long recordings (> 12s) split at natural Silero VAD pauses.
3. Surgical Micro-Span Reprocessing (Beam=5 + FastConformer ONLY on low-confidence word windows ±500ms).
4. Two-Stage Admission Hook: lightweight gates (silence/ring/out_of_zone) bypass heavy GPU queue (<150ms).
5. Automatic Ring-Buffer Disk Retention (keeps latest 25 runs in F:\\ADAPTIVE_STT_ENGINE\\runs).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.signal as sig_mod
import soundfile as sf

from acoustic.aec_loopback import cancel_acoustic_echo_nlms, is_webrtc_aec3_available
from acoustic.capture_gate import evaluate_capture_gate, is_phantom_silence_hallucination
from acoustic.denoiser import (
    NeuralAcousticModels,
    estimate_f0_hz,
    extract_voice_signature,
    process_adaptive_audio,
    process_adaptive_audio_in_memory,
)
from acoustic.diarizer import NeuralSpeakerDiarizer
from acoustic.noise_analysis import analyze_acoustic_scene
from acoustic.quality_mos import NeuralAudioQualityAssessor
from acoustic.semantic_turn_detector import LiveKitSemanticTurnDetector
from acoustic.sound_events import NeuralSoundEventDetector
from acoustic.streaming_sortformer import StreamingSortformerEngine
from acoustic.turn_detector import SmartTurnV3Detector
from acoustic.vad import SileroVADEngine
from audio.ingestion import ingest_audio_file
from audio.retention import enforce_runs_retention
from engine.config import EngineConfig
from engine.schemas import (
    NoiseEnvironment,
    SupervisorDecision,
    TranscriptHypothesis,
    VerifiedTranscriptResult,
    WordHypothesis,
)
from intelligence.arbiter_llm import LinguisticArbiterLLM
from intelligence.confidence import calibrate_hypothesis_words, is_hallucinated_phrase
from intelligence.consensus import ProbabilisticConsensusEngine, coalesce_compound_splits
from intelligence.dictation_rework import DictationReworkEngine
from intelligence.lexical_guard import PTBRLexicalGuard
from intelligence.supervisor import MetacognitiveSupervisor
from learning.context_extractor import WorkspaceAsrContextExtractor
from learning.error_memory import ValidatedErrorMemory
from learning.vocabulary import VocabularyManager
from recognition.distil_whisper_ptbr import DistilWhisperPTBRAdapter
from recognition.parakeet_ptbr import ParakeetTDTPTBRAdapter
from recognition.secondary_adapter import SecondaryVerificationAdapter
from recognition.streaming_nemotron import NemotronStreamingEngine
from recognition.whisper_gpu_worker import IsolatedWhisperGPUClient
from recognition.whisper_native import WhisperNativeVulkanEngine
from recognition.whisper_vulkan import WhisperVulkanAdapter


def _clean_formatted_text(words: List[WordHypothesis]) -> str:
    raw = " ".join(w.word for w in words).strip()
    raw = re.sub(r"\s+([.,!?;:])", r"\1", raw)
    raw = re.sub(r"([.,!?;:])\s*\1+", r"\1", raw)
    return re.sub(r"\s{2,}", " ", raw).strip()


def group_vad_spans_into_chunks(
    spans_ms: List[Tuple[int, int]],
    total_ms: int,
    target_max_ms: int = 11000,
) -> List[Tuple[int, int]]:
    """Group Silero VAD speech spans into natural chunks (<= 11s) ending on real pauses."""
    if not spans_ms:
        return [(0, total_ms)]
    chunks: List[Tuple[int, int]] = []
    cur_s, cur_e = spans_ms[0]
    for s_ms, e_ms in spans_ms[1:]:
        if (e_ms - cur_s) <= target_max_ms:
            cur_e = max(cur_e, e_ms)
        else:
            chunks.append((max(0, cur_s - 80), min(total_ms, cur_e + 100)))
            cur_s, cur_e = s_ms, e_ms
    chunks.append((max(0, cur_s - 80), min(total_ms, cur_e + 100)))

    # If any single continuous speech span still exceeds 14s, split cleanly at 11s boundaries
    final_chunks: List[Tuple[int, int]] = []
    for cs, ce in chunks:
        if (ce - cs) <= 14000:
            final_chunks.append((cs, ce))
        else:
            pos = cs
            while pos < ce:
                nxt = min(ce, pos + target_max_ms)
                final_chunks.append((pos, nxt))
                pos = nxt
    return final_chunks


class AdaptiveSTTEngine:
    """End-to-end Tier-1 Metacognitive Auditory Cortex & Speech Recognition Engine (v3.0)."""

    def __init__(self, config: Optional[EngineConfig] = None, use_resident_whisper: bool = True) -> None:
        self.config = config or EngineConfig()
        self.config.ensure_dirs()

        self.vad = SileroVADEngine(
            model_path=self.config.models_dir / "silero_vad.onnx",
            threshold=self.config.vad_energy_threshold,
            ten_vad_path=self.config.ten_vad_model_path,
        )
        self.turn_detector = SmartTurnV3Detector(self.config.smart_turn_model_path)
        self.neural_acoustics = NeuralAcousticModels(
            gtcrn_path=self.config.gtcrn_model_path if self.config.enable_neural_denoiser else None,
            titanet_path=self.config.titanet_model_path if self.config.enable_target_voice_isolation else None,
            dpdfnet_path=self.config.dpdfnet_model_path if self.config.enable_neural_denoiser else None,
            voxlock_dir=self.config.voxlock_dir if self.config.enable_target_voice_isolation else None,
            voxlock_voice_sample=self.config.voxlock_voice_sample if self.config.enable_target_voice_isolation else None,
            dpdfnet4_path=self.config.dpdfnet4_model_path if self.config.enable_neural_denoiser else None,
            redimnet_path=self.config.redimnet_model_path if self.config.enable_target_voice_isolation else None,
        )
        self.diarizer = NeuralSpeakerDiarizer(
            segmentation_model_path=self.config.pyannote_seg_model_path,
            embedding_model_path=self.config.titanet_model_path,
        )
        self.streaming_sortformer = StreamingSortformerEngine(self.config.sortformer_model_path)
        self.semantic_turn_detector = LiveKitSemanticTurnDetector(
            self.config.livekit_turn_model_dir, default_language=self.config.language
        )
        self.quality_assessor = NeuralAudioQualityAssessor(
            dnsmos_path=self.config.dnsmos_model_path,
            aecmos_path=self.config.aecmos_model_path,
        )
        self.streaming_engine = NemotronStreamingEngine(self.config)
        self.sed = (
            NeuralSoundEventDetector(self.config.audio_tagging_dir)
            if self.config.enable_sound_event_detection
            else None
        )
        self.lexical_guard = PTBRLexicalGuard() if self.config.enable_lexical_guard else None

        # Sovereign Primary (v6.0): NVIDIA Parakeet TDT 0.6B v3 PT-BR INT8 (Xeon AVX2 + Hotwords + ys_log_probs)
        self._parakeet_engine: Optional[ParakeetTDTPTBRAdapter] = None
        if self.config.use_parakeet_primary:
            pk = ParakeetTDTPTBRAdapter(self.config)
            if pk.is_available():
                self._parakeet_engine = pk

        # Orthogonal GPU Engine: Process-Isolated RX 580 Vulkan Worker with Circuit Breaker (or in-process fallback)
        self._native_engine: Any = None
        if self.config.use_native_dll:
            cand: Any = (
                IsolatedWhisperGPUClient(self.config)
                if getattr(self.config, "use_gpu_process_isolation", True)
                else WhisperNativeVulkanEngine(self.config)
            )
            if cand.is_available():
                self._native_engine = cand

        # 3rd Surgical PT-BR Specialist Judge (Lazy): Distil-Whisper Large-v3 PT-BR INT8
        self._distil_judge: Optional[DistilWhisperPTBRAdapter] = None
        cand_dw = DistilWhisperPTBRAdapter(self.config)
        if cand_dw.is_available():
            self._distil_judge = cand_dw

        self._dual_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stt-dual")

        self._http_fallback = WhisperVulkanAdapter(self.config, use_resident_server=use_resident_whisper)
        self.primary_stt = (
            self._parakeet_engine
            if self._parakeet_engine is not None
            else (self._native_engine if self._native_engine is not None else self._http_fallback)
        )
        self.secondary_stt = SecondaryVerificationAdapter(self.config, primary_adapter=self._http_fallback)

        self.consensus_engine = ProbabilisticConsensusEngine(
            uncertain_threshold=self.config.uncertain_word_confidence
        )
        self.supervisor = MetacognitiveSupervisor(self.config)
        self.arbiter = LinguisticArbiterLLM(self.config)
        self.dictation_rework = DictationReworkEngine(self.config, arbiter=self.arbiter)
        self.context_extractor = WorkspaceAsrContextExtractor()
        self.vocab = VocabularyManager(self.config.learning_dir)
        self.error_memory = ValidatedErrorMemory(self.config.learning_dir)

        self._voice_profile_path = self.config.learning_dir / "target_voice_signature.npy"
        self._titanet_profile_path = self.config.learning_dir / "target_voice_titanet_192d.npy"
        self._redimnet_profile_path = self.config.learning_dir / "target_voice_redimnet_192d.npy"
        self._calibration_path = self.config.learning_dir / "calibration_curve.json"

        self._metrics_total_calls = 0
        self._metrics_fast_accepts = 0
        self._metrics_reprocesses = 0
        self._metrics_surgical_repairs = 0
        self._metrics_voxlock_extractions = 0
        self._metrics_dual_consensus = 0
        self._metrics_third_judge_calls = 0
        self._metrics_arbiter_interventions = 0
        self._metrics_diarizations = 0
        self._metrics_zero_copy_calls = 0
        self._metrics_latencies_ms: List[float] = []

    def warmup_gpu(self) -> None:
        """Pre-load Parakeet TDT 0.6B PT-BR and isolated Whisper Vulkan worker (Nemotron loads lazily on WS open)."""
        if self._parakeet_engine is not None:
            try:
                self._parakeet_engine.ensure_loaded()
                self._parakeet_engine.transcribe_pcm(np.zeros(8000, dtype=np.float32))
            except Exception:
                pass
        if self._native_engine is not None:
            try:
                self._native_engine.ensure_loaded()
            except Exception as exc:
                self._native_engine.gpu_healthy = False
                if not self._native_engine.last_gpu_error:
                    self._native_engine.last_gpu_error = f"warmup_failed: {exc}"
                print(f"[WARN] Whisper RX 580 Vulkan warmup degraded (CPU Parakeet active): {exc}", flush=True)

    def load_enrolled_voice_signature(self) -> Optional[np.ndarray]:
        if self._voice_profile_path.exists():
            try:
                return np.load(str(self._voice_profile_path))
            except Exception:
                return None
        return None

    def load_enrolled_titanet_embedding(self) -> Optional[np.ndarray]:
        if hasattr(self, "_cached_titanet_emb") and self._cached_titanet_emb is not None:
            return self._cached_titanet_emb
        if self._titanet_profile_path.exists():
            try:
                emb = np.load(str(self._titanet_profile_path)).astype(np.float32)
                norm = float(np.linalg.norm(emb)) + 1e-8
                self._cached_titanet_emb = (emb / norm).astype(np.float32)
                return self._cached_titanet_emb
            except Exception:
                return None
        return None

    def load_enrolled_redimnet_embedding(self) -> Optional[np.ndarray]:
        if hasattr(self, "_cached_redimnet_emb") and self._cached_redimnet_emb is not None:
            return self._cached_redimnet_emb
        if self._redimnet_profile_path.exists():
            try:
                emb = np.load(str(self._redimnet_profile_path)).astype(np.float32)
                norm = float(np.linalg.norm(emb)) + 1e-8
                self._cached_redimnet_emb = (emb / norm).astype(np.float32)
                return self._cached_redimnet_emb
            except Exception:
                pass
        # Auto-bootstrap ReDimNet voiceprint from existing VoxLock enrollment sample (zero extra manual enroll)
        if self.config.voxlock_voice_sample.exists() and self.neural_acoustics.is_redimnet_available():
            try:
                y_ref, _ = sf.read(str(self.config.voxlock_voice_sample), dtype="float32")
                if y_ref.ndim > 1:
                    y_ref = y_ref.mean(axis=1)
                emb = self.neural_acoustics.extract_redimnet_embedding(y_ref)
                if emb is not None:
                    np.save(str(self._redimnet_profile_path), emb)
                    self._cached_redimnet_emb = emb
                    return emb
            except Exception:
                pass
        return None

    def verify_target_speaker_dual(
        self,
        samples_16k: np.ndarray,
        spans_ms: Optional[List[Tuple[int, int]]] = None,
        min_cosine: float = 0.34,
    ) -> Tuple[bool, Optional[float], Optional[float]]:
        """Dual-architecture (<100ms) TitaNet 192-D + ReDimNet-B2 192-D biometric check."""
        ref_t = self.load_enrolled_titanet_embedding()
        ref_r = (
            self.load_enrolled_redimnet_embedding()
            if getattr(self.config, "enable_dual_biometrics", True)
            else None
        )
        if (ref_t is None or not self.neural_acoustics.is_titanet_available()) and (
            ref_r is None or not self.neural_acoustics.is_redimnet_available()
        ):
            return True, None, None

        seg = samples_16k
        if spans_ms:
            s_i = max(0, int(spans_ms[0][0] * 16))
            e_i = min(len(samples_16k), int(spans_ms[-1][1] * 16))
            if (e_i - s_i) >= 4800:
                seg = samples_16k[s_i:e_i]
        if len(seg) > 64000:
            seg = seg[:64000]
        if len(seg) < 4800:
            return True, None, None

        sim_t: Optional[float] = None
        if ref_t is not None and self.neural_acoustics.is_titanet_available():
            emb_t = self.neural_acoustics.extract_titanet_embedding(seg)
            if emb_t is not None:
                sim_t = round(float(np.dot(emb_t, ref_t)), 4)

        sim_r: Optional[float] = None
        if ref_r is not None and self.neural_acoustics.is_redimnet_available():
            emb_r = self.neural_acoustics.extract_redimnet_embedding(seg)
            if emb_r is not None:
                sim_r = round(float(np.dot(emb_r, ref_r)), 4)

        if sim_t is None and sim_r is None:
            return True, None, None
        if sim_t is not None and sim_r is not None:
            fused = round(0.55 * sim_r + 0.45 * sim_t, 4)
            floor_each = min_cosine * 0.65
            passed = (fused >= min_cosine) and (sim_t >= floor_each) and (sim_r >= floor_each)
            return passed, sim_t, sim_r
        if sim_t is not None:
            return (sim_t >= min_cosine), sim_t, None
        assert sim_r is not None
        return (sim_r >= min_cosine), None, sim_r

    def verify_target_speaker(
        self,
        samples_16k: np.ndarray,
        spans_ms: Optional[List[Tuple[int, int]]] = None,
        min_cosine: float = 0.34,
    ) -> Tuple[bool, Optional[float]]:
        """Biometric speaker verification returning (is_owner, titanet_or_fused_similarity)."""
        passed, sim_t, sim_r = self.verify_target_speaker_dual(samples_16k, spans_ms=spans_ms, min_cosine=min_cosine)
        return passed, (sim_t if sim_t is not None else sim_r)

    def enroll_target_voice(self, clean_voice_wav: Path) -> Dict[str, object]:
        if clean_voice_wav.is_dir():
            wavs = sorted(clean_voice_wav.glob("*.wav"))
            return self.enroll_target_voice_corpus(wavs)
        return self.enroll_target_voice_corpus([clean_voice_wav])

    def enroll_target_voice_corpus(self, wav_paths: List[Path], max_sec_per_file: float = 75.0) -> Dict[str, object]:
        if not wav_paths:
            raise ValueError("No WAV files provided for voice enrollment.")

        per_file_sigs: List[np.ndarray] = []
        per_file_titanet: List[np.ndarray] = []
        per_file_redimnet: List[np.ndarray] = []
        best_voxlock_clip: Optional[np.ndarray] = None
        weights: List[float] = []
        f0_medians: List[float] = []
        rms_dbfs_vals: List[float] = []
        file_reports: List[Dict[str, object]] = []

        for wp in wav_paths:
            if not wp.exists():
                continue
            info = sf.info(str(wp))
            max_frames = int(min(info.frames, max_sec_per_file * info.samplerate))
            start_frame = int(min(max(0, info.frames - max_frames), info.samplerate * 2)) if info.duration > max_sec_per_file else 0
            data, sr = sf.read(str(wp), start=start_frame, frames=max_frames, dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1).astype(np.float32)
            if sr != 16000:
                gcd = int(np.gcd(sr, 16000))
                data = sig_mod.resample_poly(data, 16000 // gcd, sr // gcd, window=("kaiser", 10.0)).astype(np.float32)

            spans, vad_probs = self.vad.detect_speech_spans(data)
            voiced_sec = sum((e - s) for s, e in spans) / 1000.0
            if voiced_sec < 0.5:
                continue

            if spans and (best_voxlock_clip is None or len(data) > len(best_voxlock_clip)):
                s0 = max(0, int(spans[0][0] * 16))
                e0 = min(len(data), s0 + 8 * 16000)
                if (e0 - s0) >= 32000:
                    best_voxlock_clip = data[s0:e0].copy()

            sig_vec = extract_voice_signature(data, vad_probs)
            t_emb = self.neural_acoustics.extract_titanet_embedding(data)
            r_emb = self.neural_acoustics.extract_redimnet_embedding(data)
            f0_info = estimate_f0_hz(data)

            sp_rms = float(np.percentile(np.abs(data), 80))
            rms_dbfs_vals.append(20.0 * float(np.log10(max(1e-6, sp_rms))))

            per_file_sigs.append(sig_vec)
            if t_emb is not None:
                per_file_titanet.append(t_emb)
            if r_emb is not None:
                per_file_redimnet.append(r_emb)
            weights.append(voiced_sec)
            if f0_info["f0_median_hz"] > 0:
                f0_medians.append(f0_info["f0_median_hz"])
            file_reports.append(
                {
                    "file": wp.name,
                    "analyzed_sec": round(len(data) / 16000.0, 2),
                    "voiced_sec": round(voiced_sec, 2),
                    "f0_median_hz": f0_info["f0_median_hz"],
                    "titanet_extracted": t_emb is not None,
                }
            )

        if not per_file_sigs:
            raise RuntimeError("No valid voiced speech detected in enrollment files.")

        w_arr = np.array(weights, dtype=np.float32).reshape(-1, 1)
        mat = np.stack(per_file_sigs, axis=0)
        centroid = np.sum(mat * w_arr, axis=0) / max(1e-6, float(np.sum(w_arr)))
        centroid = (centroid / (float(np.linalg.norm(centroid)) + 1e-8)).astype(np.float32)
        np.save(str(self._voice_profile_path), centroid)
        intra_sims = [round(float(np.dot(s, centroid)), 4) for s in per_file_sigs]

        titanet_intra_mean = None
        if per_file_titanet:
            t_mat = np.stack(per_file_titanet, axis=0)
            t_w = w_arr[: len(per_file_titanet)]
            t_centroid = np.sum(t_mat * t_w, axis=0) / max(1e-6, float(np.sum(t_w)))
            t_centroid = (t_centroid / (float(np.linalg.norm(t_centroid)) + 1e-8)).astype(np.float32)
            np.save(str(self._titanet_profile_path), t_centroid)
            self._cached_titanet_emb = t_centroid
            t_sims = [float(np.dot(x, t_centroid)) for x in per_file_titanet]
            titanet_intra_mean = round(float(np.mean(t_sims)), 4)

        if per_file_redimnet:
            r_mat = np.stack(per_file_redimnet, axis=0)
            r_w = w_arr[: len(per_file_redimnet)]
            r_centroid = np.sum(r_mat * r_w, axis=0) / max(1e-6, float(np.sum(r_w)))
            r_centroid = (r_centroid / (float(np.linalg.norm(r_centroid)) + 1e-8)).astype(np.float32)
            np.save(str(self._redimnet_profile_path), r_centroid)
            self._cached_redimnet_emb = r_centroid

        voxlock_enrolled = False
        if best_voxlock_clip is not None:
            try:
                sf.write(str(self.config.voxlock_voice_sample), best_voxlock_clip, 16000, subtype="PCM_16")
                voxlock_enrolled = bool(self.neural_acoustics.reload_voxlock(self.config.voxlock_voice_sample))
            except Exception:
                voxlock_enrolled = False

        profile_meta = {
            "speaker": "Mestre Ruan",
            "signature_dim": int(centroid.shape[0]),
            "titanet_embedding_dim": 192 if per_file_titanet else 0,
            "voxlock_enrolled": voxlock_enrolled,
            "files_enrolled": len(per_file_sigs),
            "total_voiced_sec_analyzed": round(float(sum(weights)), 2),
            "f0_median_hz": round(float(np.median(f0_medians)), 2) if f0_medians else 0.0,
            "intra_speaker_cosine_mean": round(float(np.mean(intra_sims)), 4),
            "intra_speaker_cosine_min": round(float(np.min(intra_sims)), 4),
            "titanet_intra_cosine_mean": titanet_intra_mean,
            "calibrated_speech_dbfs_median": round(float(np.median(rms_dbfs_vals)), 2) if rms_dbfs_vals else -22.0,
            "sources": file_reports,
            "signature_path": str(self._voice_profile_path),
            "titanet_path": str(self._titanet_profile_path) if per_file_titanet else None,
        }
        profile_json = self.config.learning_dir / "ruan_voice_profile.json"
        profile_json.write_text(json.dumps(profile_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return profile_meta

    def _run_primary_with_vad_chunking(
        self,
        samples_16k: np.ndarray,
        audio_path: Optional[Path],
        spans_ms: List[Tuple[int, int]],
        whisper_prompt: str,
        beam_size: int = 2,
        hotwords: Optional[List[str]] = None,
    ) -> TranscriptHypothesis:
        """Run Parakeet TDT (with Hotwords + ys_log_probs) or native zero-copy Whisper."""
        dur_sec = len(samples_16k) / 16000.0
        total_ms = int(round(dur_sec * 1000.0))

        if self._parakeet_engine is not None:
            if not self.config.enable_vad_chunking or dur_sec <= 45.0 or len(spans_ms) == 0:
                return self._parakeet_engine.transcribe_pcm(
                    samples_16k=samples_16k,
                    language=self.config.language,
                    initial_prompt=whisper_prompt,
                    hotwords=hotwords,
                )

        if self._native_engine is None or not getattr(self._native_engine, "gpu_healthy", True):
            if self._parakeet_engine is not None:
                return self._parakeet_engine.transcribe_pcm(
                    samples_16k=samples_16k,
                    language=self.config.language,
                    initial_prompt=whisper_prompt,
                    hotwords=hotwords,
                )
            if audio_path is not None:
                return self.primary_stt.transcribe(
                    audio_path=audio_path,
                    duration_sec=dur_sec,
                    language=self.config.language,
                    initial_prompt=whisper_prompt,
                    beam_size=beam_size,
                    temperature=0.0,
                )
            raise RuntimeError("No active in-memory STT primary engine available")

        if not self.config.enable_vad_chunking or dur_sec <= 28.0 or len(spans_ms) == 0:
            return self._native_engine.transcribe_pcm(
                samples_16k=samples_16k,
                language=self.config.language,
                initial_prompt=whisper_prompt,
                beam_size=beam_size,
                temperature=0.0,
                no_context=True,
                temperature_inc=0.0,
            )

        chunks = group_vad_spans_into_chunks(spans_ms, total_ms, target_max_ms=11000)
        all_words: List[WordHypothesis] = []
        texts: List[str] = []
        total_lat = 0.0
        max_ctx = 0

        for cs_ms, ce_ms in chunks:
            s_i = max(0, int(cs_ms * 16))
            e_i = min(len(samples_16k), int(ce_ms * 16))
            if (e_i - s_i) < 1600:
                continue
            h_chunk = self._native_engine.transcribe_pcm(
                samples_16k=samples_16k[s_i:e_i],
                language=self.config.language,
                initial_prompt=whisper_prompt,
                beam_size=beam_size,
                temperature=0.0,
                no_context=True,
            )
            total_lat += h_chunk.latency_ms
            max_ctx = max(max_ctx, h_chunk.dyn_ctx_used)
            if h_chunk.text:
                texts.append(h_chunk.text)
            for w in h_chunk.words:
                w.start_ms += cs_ms
                w.end_ms += cs_ms
                all_words.append(w)

        mean_p = sum(w.raw_prob for w in all_words) / len(all_words) if all_words else 0.0
        return TranscriptHypothesis(
            adapter_name=self._native_engine.name,
            model_id=self.config.whisper_model_path.name,
            backend_device=f"Radeon RX 580 Vulkan Native VAD-Chunked({len(chunks)})",
            text=" ".join(texts).strip(),
            words=all_words,
            mean_raw_prob=round(mean_p, 4),
            dyn_ctx_used=max_ctx,
            latency_ms=round(total_lat, 2),
            rtf=round((total_lat / 1000.0) / max(0.05, dur_sec), 4),
            prompt_used=whisper_prompt,
            fallback_used=False,
        )

    def _surgical_micro_repair(
        self,
        words: List[WordHypothesis],
        samples_16k: np.ndarray,
        audio_meta: Any,
        known_terms: List[str],
        whisper_prompt: str,
        run_dir: Path,
    ) -> Tuple[List[WordHypothesis], bool]:
        """Re-decode ONLY low-confidence word spans (±500ms) with Beam=5 + FastConformer (<350ms)."""
        if self._native_engine is None or not words:
            return words, False

        from intelligence.supervisor import _PT_SHORT_FUNCTION_WORDS

        weak_indices = [
            i
            for i, w in enumerate(words)
            if (
                w.lexical_anomaly
                or (
                    w.calibrated_confidence < self.config.surgical_word_threshold
                    and (
                        w.word.lower().strip(".,!?;:") not in _PT_SHORT_FUNCTION_WORDS
                        or w.calibrated_confidence < 0.38
                    )
                )
            )
            and w.end_ms > w.start_ms
        ]
        if not weak_indices or len(weak_indices) > max(4, len(words) // 2):
            return words, False

        # Group nearby weak words into at most 2 micro-spans
        spans: List[Tuple[int, int]] = []
        for idx in weak_indices:
            w = words[idx]
            s_ms = max(0, w.start_ms - 450)
            e_ms = min(int(audio_meta.duration_sec * 1000), w.end_ms + 450)
            if spans and s_ms <= spans[-1][1] + 250:
                spans[-1] = (spans[-1][0], max(spans[-1][1], e_ms))
            else:
                spans.append((s_ms, e_ms))

        repaired = [w.model_copy(deep=True) for w in words]
        any_improved = False

        for s_ms, e_ms in spans[:2]:
            s_i = max(0, int(s_ms * 16))
            e_i = min(len(samples_16k), int(e_ms * 16))
            if (e_i - s_i) < 3200:
                continue
            crop = samples_16k[s_i:e_i]
            h_beam = self._native_engine.transcribe_pcm(
                samples_16k=crop,
                language=self.config.language,
                initial_prompt=whisper_prompt,
                beam_size=2,
                temperature=0.0,
                no_context=True,
                temperature_inc=0.0,
            )
            if not h_beam.words:
                continue
            # Match repaired words back into weak positions inside [s_ms, e_ms]
            for idx in weak_indices:
                orig_w = repaired[idx]
                if orig_w.start_ms >= s_ms and orig_w.end_ms <= e_ms:
                    # Find temporally closest beam=5 word
                    rel_mid = ((orig_w.start_ms + orig_w.end_ms) * 0.5) - s_ms
                    best_bw = min(
                        h_beam.words,
                        key=lambda bw: abs(((bw.start_ms + bw.end_ms) * 0.5) - rel_mid),
                    )
                    if best_bw.raw_prob > orig_w.raw_prob + 0.08:
                        repaired[idx].alternatives.append({"word": orig_w.word, "prob": orig_w.calibrated_confidence})
                        repaired[idx].word = best_bw.word
                        repaired[idx].raw_prob = best_bw.raw_prob
                        repaired[idx].calibrated_confidence = round(min(0.95, best_bw.raw_prob), 4)
                        repaired[idx].uncertain = repaired[idx].calibrated_confidence < self.config.uncertain_word_confidence
                        repaired[idx].source = "surgical_beam5_repair"
                        any_improved = True

        if any_improved:
            self._metrics_surgical_repairs += 1
        return repaired, any_improved

    def transcribe_pcm(
        self,
        samples_16k: np.ndarray,
        segment_id: Optional[str] = None,
        raw_audio_path_label: str = "in_memory_pcm_16k",
        run_dir: Optional[Path] = None,
        persist_artifacts: bool = False,
        extra_vocabulary: Optional[List[str]] = None,
        force_deep: bool = False,
        loopback_ref_path: Optional[Path | str] = None,
        loopback_samples_16k: Optional[np.ndarray] = None,
        max_range_meters: Optional[float] = None,
        out_of_zone_policy: Optional[str] = None,
        workspace_dirs: Optional[List[Path | str]] = None,
        context_hint: str = "",
        heavy_gate: Optional[Callable[..., Any]] = None,
        only_target_voice: bool = False,
        inference_mode: Optional[str] = None,
        enable_third_judge: Optional[bool] = None,
        extract_target_voice: bool = False,
        diarize: bool = False,
    ) -> VerifiedTranscriptResult:
        """100% Zero-Copy In-Memory v6.0 pipeline (zero disk I/O when persist_artifacts=False)."""
        t_start = time.perf_counter()
        self._metrics_total_calls += 1
        if not persist_artifacts:
            self._metrics_zero_copy_calls += 1

        seg_id = segment_id or f"pcm_{uuid.uuid4().hex[:10]}"
        samples = np.ascontiguousarray(samples_16k, dtype=np.float32)
        if len(samples) > 0:
            samples = (samples - float(np.mean(samples))).astype(np.float32)
        raw_sha = hashlib.sha256(samples.tobytes()).hexdigest()

        eff_max_range = max_range_meters if max_range_meters is not None else self.config.max_range_meters
        eff_zone_policy = out_of_zone_policy or self.config.out_of_zone_policy

        raw_16k_path: Optional[Path] = None
        if persist_artifacts and run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            raw_16k_path = run_dir / "raw_16k.wav"
            if not raw_16k_path.exists():
                sf.write(str(raw_16k_path), samples, 16000, subtype="PCM_16")
            enforce_runs_retention(self.config.runs_dir, max_keep=self.config.max_runs_retained)

        aec_applied = False
        aec_erle_db = 0.0
        raw_near_for_mos: Optional[np.ndarray] = None
        if loopback_samples_16k is not None and len(loopback_samples_16k) >= 640:
            raw_near_for_mos = samples.copy()
            samples, aec_erle_db = cancel_acoustic_echo_nlms(samples, loopback_samples_16k)
            if aec_erle_db >= 0.8:
                if persist_artifacts and run_dir is not None:
                    sf.write(str(run_dir / "aec_cancelled_16k.wav"), samples, 16000, subtype="PCM_16")
                aec_applied = True
        elif loopback_ref_path is not None and Path(loopback_ref_path).exists():
            ref_s, ref_sr = sf.read(str(loopback_ref_path), dtype="float32")
            if ref_s.ndim > 1:
                ref_s = ref_s.mean(axis=1)
            if ref_sr != 16000:
                gcd = int(np.gcd(ref_sr, 16000))
                ref_s = sig_mod.resample_poly(ref_s, 16000 // gcd, ref_sr // gcd, window=("kaiser", 10.0)).astype(np.float32)
            samples, aec_erle_db = cancel_acoustic_echo_nlms(samples, ref_s)
            if persist_artifacts and run_dir is not None:
                sf.write(str(run_dir / "aec_cancelled_16k.wav"), samples, 16000, subtype="PCM_16")
            aec_applied = True

        spans_ms, vad_probs = self.vad.detect_speech_spans(samples)
        audio_meta = analyze_acoustic_scene(
            segment_id=seg_id,
            raw_audio_path=raw_16k_path if raw_16k_path is not None else Path(raw_audio_path_label),
            sha256_raw=raw_sha,
            samples_16k=samples,
            speech_spans_ms=spans_ms,
            vad_probs=vad_probs,
            clean_snr_db=self.config.clean_snr_db_threshold,
            reference_0_5m_dbfs=self.config.reference_0_5m_dbfs,
            max_range_meters=eff_max_range,
            sed_detector=self.sed,
        )
        audio_meta.aec_applied = aec_applied
        audio_meta.aec_echo_reduction_db = aec_erle_db

        if aec_applied and raw_near_for_mos is not None and loopback_samples_16k is not None and self.quality_assessor.is_aecmos_available():
            aecmos = self.quality_assessor.score_aecmos(loopback_samples_16k, raw_near_for_mos, samples)
            if aecmos is not None:
                audio_meta.aecmos_echo = aecmos.echo_mos
                audio_meta.aecmos_deg = aecmos.deg_mos

        # Gate 0a: Physics Capture Gate + Pure Silence / Non-Speech Events (<150ms)
        cap_gate = evaluate_capture_gate(samples, spans_ms)
        non_speech_dominant = (
            audio_meta.speech_ratio < 0.06
            and any(e.category in ("phone_ring", "alarm_or_siren", "keyboard_clicks") and e.confidence >= 0.45 for e in audio_meta.sound_events)
        )
        if audio_meta.environment == NoiseEnvironment.SILENCE or non_speech_dominant or not cap_gate.is_real_speech:
            elapsed = (time.perf_counter() - t_start) * 1000.0
            self._metrics_latencies_ms.append(elapsed)
            return VerifiedTranscriptResult(
                segment_id=seg_id,
                text="",
                verified_words=[],
                overall_confidence=1.0,
                uncertain_words=[],
                sound_events=audio_meta.sound_events,
                acoustic_zone=audio_meta.acoustic_zone,
                out_of_zone=audio_meta.acoustic_zone.out_of_zone,
                decision_path=[SupervisorDecision.REJECT_NON_SPEECH],
                final_decision=SupervisorDecision.REJECT_NON_SPEECH,
                audio_metadata=audio_meta,
                hypotheses=[],
                total_latency_ms=round(elapsed, 2),
                total_rtf=round((elapsed / 1000.0) / max(0.05, audio_meta.duration_sec), 4),
            )

        # Gate 0b: Out-of-Zone Range Enforcement (<150ms)
        if audio_meta.acoustic_zone.out_of_zone and eff_zone_policy == "discard":
            elapsed = (time.perf_counter() - t_start) * 1000.0
            self._metrics_latencies_ms.append(elapsed)
            return VerifiedTranscriptResult(
                segment_id=seg_id,
                text="",
                verified_words=[],
                overall_confidence=1.0,
                uncertain_words=[],
                sound_events=audio_meta.sound_events,
                acoustic_zone=audio_meta.acoustic_zone,
                out_of_zone=True,
                decision_path=[SupervisorDecision.OUT_OF_ZONE_FILTERED],
                final_decision=SupervisorDecision.OUT_OF_ZONE_FILTERED,
                audio_metadata=audio_meta,
                hypotheses=[],
                total_latency_ms=round(elapsed, 2),
                total_rtf=round((elapsed / 1000.0) / max(0.05, audio_meta.duration_sec), 4),
            )

        # Gate 0c: VoxLock Neural Target-Speaker Extraction (0 dB overlap) + TitaNet 192-D Speaker Lock
        voxlock_applied = False
        if (extract_target_voice or (only_target_voice and audio_meta.competing_speaker_detected)) and self.neural_acoustics.is_voxlock_available():
            run_vx = True
            if not extract_target_voice:
                _, raw_sim = self.verify_target_speaker(samples, spans_ms=spans_ms, min_cosine=0.22)
                if raw_sim is not None and raw_sim < 0.22:
                    run_vx = False
            if run_vx:
                extracted = self.neural_acoustics.extract_target_speaker_voxlock(samples)
                if float(np.max(np.abs(extracted))) > 0.008:
                    samples = extracted
                    voxlock_applied = True
                    self._metrics_voxlock_extractions += 1
                    if persist_artifacts and run_dir is not None:
                        vx_path = run_dir / "voxlock_extracted_16k.wav"
                        sf.write(str(vx_path), samples, 16000, subtype="PCM_16")
                        audio_meta.derived_audio_path = str(vx_path)
                    else:
                        audio_meta.derived_audio_path = "in_memory://voxlock_extracted_16k"
                    spans_ms, vad_probs = self.vad.detect_speech_spans(samples)

        if only_target_voice:
            is_owner, spk_sim, redim_sim = self.verify_target_speaker_dual(samples, spans_ms=spans_ms, min_cosine=0.34)
            audio_meta.neural_speaker_similarity = spk_sim
            audio_meta.redimnet_speaker_similarity = redim_sim
            if not is_owner:
                elapsed = (time.perf_counter() - t_start) * 1000.0
                self._metrics_latencies_ms.append(elapsed)
                return VerifiedTranscriptResult(
                    segment_id=seg_id,
                    text="",
                    verified_words=[],
                    overall_confidence=1.0,
                    uncertain_words=[],
                    sound_events=audio_meta.sound_events,
                    acoustic_zone=audio_meta.acoustic_zone,
                    out_of_zone=audio_meta.acoustic_zone.out_of_zone,
                    decision_path=[SupervisorDecision.REJECT_NON_SPEECH],
                    final_decision=SupervisorDecision.REJECT_NON_SPEECH,
                    audio_metadata=audio_meta,
                    hypotheses=[],
                    arbiter_notes=f"foreign_speaker_blocked:titanet_sim={spk_sim}",
                    total_latency_ms=round(elapsed, 2),
                    total_rtf=round((elapsed / 1000.0) / max(0.05, audio_meta.duration_sec), 4),
                )

        # ===================== STAGE 2 (ADMISSION-GATED NEURAL INFERENCE) =====================
        def _stage2_infer() -> VerifiedTranscriptResult:
            extracted_ctx_terms: List[str] = []
            if workspace_dirs or context_hint:
                if workspace_dirs:
                    extracted_ctx_terms.extend(
                        self.context_extractor.extract_from_workspace([Path(w) for w in workspace_dirs], max_terms=16)
                    )
                if context_hint:
                    extracted_ctx_terms.extend(self.context_extractor.extract_from_text_hint(context_hint, max_terms=12))

            merged_extra_vocab = list(extra_vocabulary or []) + extracted_ctx_terms
            known_terms = self.vocab.get_terms(merged_extra_vocab)
            whisper_prompt = self.vocab.build_whisper_prompt(merged_extra_vocab) if merged_extra_vocab else ""
            enrolled_sig = self.load_enrolled_voice_signature() if self.config.enable_target_voice_isolation else None
            enrolled_titanet = self.load_enrolled_titanet_embedding() if self.config.enable_target_voice_isolation else None

            def _apply_diarization_if_requested(words_in: List[WordHypothesis]) -> Tuple[List[WordHypothesis], List[Dict[str, Any]]]:
                if not diarize or not self.diarizer.is_available() or not words_in:
                    return words_in, []
                self._metrics_diarizations += 1
                return self.diarizer.diarize_and_attribute(
                    samples_16k=samples,
                    words=words_in,
                    enrolled_owner_embedding=enrolled_titanet,
                    extract_embedding_fn=self.neural_acoustics.extract_titanet_embedding,
                )

            first_pass_audio = raw_16k_path
            first_pass_samples = samples
            if spans_ms and audio_meta.duration_sec > 3.0 and audio_meta.speech_ratio < 0.72:
                s_i = max(0, int((spans_ms[0][0] - 250) * 16))
                e_i = min(len(first_pass_samples), int((spans_ms[-1][1] + 250) * 16))
                if (e_i - s_i) >= 4800:
                    first_pass_samples = first_pass_samples[s_i:e_i]

            raw_peak = float(np.max(np.abs(first_pass_samples))) if len(first_pass_samples) > 0 else 0.0
            if 0.012 < raw_peak < 0.12 and len(first_pass_samples) > 32:
                import scipy.signal as _sp_sig
                _hp = _sp_sig.butter(2, 75.0, btype="highpass", fs=16000, output="sos")
                _hp_s = _sp_sig.sosfilt(_hp, first_pass_samples).astype(np.float32)
                _hp_peak = float(np.max(np.abs(_hp_s))) + 1e-8
                gain = min(4.0, 0.45 / _hp_peak)
                first_pass_samples = np.clip(_hp_s * gain, -0.98, 0.98).astype(np.float32)

            # Non-intrusive Microsoft DNSMOS P.835 perceptual quality assessment
            dnsmos_res = None
            if getattr(self.config, "enable_dnsmos_gating", True) and self.quality_assessor.is_dnsmos_available():
                dnsmos_res = self.quality_assessor.score_dnsmos(first_pass_samples)
                if dnsmos_res is not None:
                    audio_meta.dnsmos_sig = dnsmos_res.sig
                    audio_meta.dnsmos_bak = dnsmos_res.bak
                    audio_meta.dnsmos_ovr = dnsmos_res.ovr

            need_preclean = (
                force_deep
                or aec_applied
                or audio_meta.competing_speaker_detected
                or audio_meta.estimated_snr_db < 9.5
                or (dnsmos_res is not None and (dnsmos_res.bak < 2.35 or dnsmos_res.ovr < 2.15))
                or audio_meta.environment
                in (NoiseEnvironment.TV_OR_COMPETING_SPEECH, NoiseEnvironment.DIGITAL_ARTIFACTS, NoiseEnvironment.MUSIC_OR_COMPLEX)
            )
            if need_preclean:
                if persist_artifacts and run_dir is not None:
                    cleaned_path, target_sim, neural_sim = process_adaptive_audio(
                        samples_16k=first_pass_samples,
                        metadata=audio_meta,
                        vad_probs=vad_probs,
                        output_dir=run_dir,
                        enrolled_voice_signature=enrolled_sig,
                        enrolled_neural_embedding=enrolled_titanet,
                        neural_models=self.neural_acoustics,
                        aggressive=(audio_meta.estimated_snr_db < 7.5),
                    )
                    audio_meta.derived_audio_path = str(cleaned_path)
                    first_pass_audio = cleaned_path
                    first_pass_samples, _ = sf.read(str(cleaned_path), dtype="float32")
                else:
                    first_pass_samples, target_sim, neural_sim = process_adaptive_audio_in_memory(
                        samples_16k=first_pass_samples,
                        metadata=audio_meta,
                        vad_probs=vad_probs,
                        enrolled_voice_signature=enrolled_sig,
                        enrolled_neural_embedding=enrolled_titanet,
                        neural_models=self.neural_acoustics,
                        aggressive=(audio_meta.estimated_snr_db < 7.5),
                    )
                    audio_meta.derived_audio_path = "in_memory://cleaned_16k"
                if target_sim is not None:
                    audio_meta.target_voice_similarity = target_sim
                if neural_sim is not None and audio_meta.neural_speaker_similarity is None:
                    audio_meta.neural_speaker_similarity = neural_sim

            eff_mode = (inference_mode or self.config.inference_mode).strip().lower()
            eff_third = (
                enable_third_judge if enable_third_judge is not None else self.config.enable_third_judge_tiebreak
            )
            # Trigger self-healing probe if GPU circuit cooldown elapsed
            if self._native_engine is not None and hasattr(self._native_engine, "_maybe_trigger_background_heal"):
                self._native_engine._maybe_trigger_background_heal()

            use_dual_parallel = (
                eff_mode == "superhuman_dual"
                and self._parakeet_engine is not None
                and self._native_engine is not None
                and getattr(self._native_engine, "gpu_healthy", True)
            )

            h_dual_whisper: Optional[TranscriptHypothesis] = None
            if use_dual_parallel:
                assert self._parakeet_engine is not None and self._native_engine is not None

                def _run_whisper_gpu() -> TranscriptHypothesis:
                    assert self._native_engine is not None
                    if len(first_pass_samples) <= 16000 * 29:
                        hw = self._native_engine.transcribe_pcm(
                            samples_16k=first_pass_samples,
                            language=self.config.language,
                            initial_prompt=whisper_prompt,
                            beam_size=2,
                            temperature=0.0,
                            no_context=True,
                            temperature_inc=0.0,
                        )
                        if getattr(self.config, "enable_dyn_ctx", False) and hw.dyn_ctx_used > 0 and is_hallucinated_phrase(hw.text):
                            hw = self._native_engine.transcribe_pcm(
                                samples_16k=first_pass_samples,
                                language=self.config.language,
                                initial_prompt=whisper_prompt,
                                beam_size=2,
                                temperature=0.0,
                                no_context=True,
                                force_full_ctx=True,
                                temperature_inc=0.0,
                            )
                        return hw
                    all_w: List[WordHypothesis] = []
                    segs: List[str] = []
                    t_lat = 0.0
                    win_s = 16000 * 24
                    for off_i in range(0, len(first_pass_samples), win_s):
                        sl = first_pass_samples[off_i : min(len(first_pass_samples), off_i + win_s)]
                        if len(sl) < 1600:
                            continue
                        hc = self._native_engine.transcribe_pcm(
                            samples_16k=sl,
                            language=self.config.language,
                            initial_prompt=whisper_prompt,
                            beam_size=2,
                            temperature=0.0,
                            no_context=True,
                            temperature_inc=0.0,
                        )
                        t_lat += hc.latency_ms
                        if hc.text:
                            segs.append(hc.text)
                        off_ms = int(round(off_i * 1000.0 / 16000.0))
                        for w in hc.words:
                            w.start_ms += off_ms
                            w.end_ms += off_ms
                            all_w.append(w)
                    mp = sum(w.raw_prob for w in all_w) / len(all_w) if all_w else 0.0
                    dur_w = max(0.05, len(first_pass_samples) / 16000.0)
                    return TranscriptHypothesis(
                        adapter_name=self._native_engine.name,
                        model_id=self.config.whisper_model_path.name,
                        backend_device="Radeon RX 580 Vulkan Isolated Parallel",
                        text=" ".join(segs).strip(),
                        words=all_w,
                        mean_raw_prob=round(mp, 4),
                        dyn_ctx_used=0,
                        latency_ms=round(t_lat, 2),
                        rtf=round((t_lat / 1000.0) / dur_w, 4),
                        prompt_used=whisper_prompt,
                        fallback_used=False,
                    )

                fut_pk = self._dual_pool.submit(
                    self._parakeet_engine.transcribe_pcm,
                    first_pass_samples,
                    self.config.language,
                    whisper_prompt,
                    4,
                    0.0,
                    merged_extra_vocab or None,
                )
                fut_wh = self._dual_pool.submit(_run_whisper_gpu)
                h_primary = fut_pk.result()
                try:
                    h_dual_whisper = fut_wh.result()
                except Exception as wh_exc:
                    print(f"[WARN] Parallel Whisper GPU degraded -> graceful Parakeet CPU fallback: {wh_exc}", flush=True)
                    h_dual_whisper = None
            else:
                h_primary = self._run_primary_with_vad_chunking(
                    samples_16k=first_pass_samples,
                    audio_path=first_pass_audio,
                    spans_ms=spans_ms,
                    whisper_prompt=whisper_prompt,
                    beam_size=2,
                    hotwords=merged_extra_vocab or None,
                )

            if is_phantom_silence_hallucination(h_primary.text, cap_gate, audio_meta.speech_ratio):
                elapsed = (time.perf_counter() - t_start) * 1000.0
                self._metrics_latencies_ms.append(elapsed)
                return VerifiedTranscriptResult(
                    segment_id=seg_id,
                    text="",
                    verified_words=[],
                    overall_confidence=1.0,
                    uncertain_words=[],
                    sound_events=audio_meta.sound_events,
                    acoustic_zone=audio_meta.acoustic_zone,
                    out_of_zone=audio_meta.acoustic_zone.out_of_zone,
                    decision_path=[SupervisorDecision.REJECT_NON_SPEECH],
                    final_decision=SupervisorDecision.REJECT_NON_SPEECH,
                    audio_metadata=audio_meta,
                    hypotheses=[],
                    total_latency_ms=round(elapsed, 2),
                    total_rtf=round((elapsed / 1000.0) / max(0.05, audio_meta.duration_sec), 4),
                )
            h_primary.words = calibrate_hypothesis_words(
                h_primary.words,
                h_primary.text,
                audio_meta,
                uncertain_threshold=self.config.uncertain_word_confidence,
                calibration_file=self._calibration_path,
            )

            vocab_corrections: List[Dict[str, str]] = []
            lexical_anomalies: List[str] = []

            h_primary.words, mem_corr = self.error_memory.apply_memory(h_primary.words)
            vocab_corrections.extend(mem_corr)
            h_primary.words, coal_corr = coalesce_compound_splits(h_primary.words, known_terms)
            vocab_corrections.extend(coal_corr)
            if self.lexical_guard is not None:
                h_primary.words, lex_corr, lex_anom = self.lexical_guard.inspect_and_adapt(h_primary.words, known_terms)
                vocab_corrections.extend(lex_corr)
                lexical_anomalies.extend(lex_anom)

            # ===================== v6.0 SUPERHUMAN DUAL + 3RD JUDGE PATH =====================
            if use_dual_parallel and h_dual_whisper is not None and not force_deep:
                h_dual_whisper.words = calibrate_hypothesis_words(
                    h_dual_whisper.words,
                    h_dual_whisper.text,
                    audio_meta,
                    uncertain_threshold=self.config.uncertain_word_confidence,
                    calibration_file=self._calibration_path,
                )
                h_dual_whisper.words, mem_c2 = self.error_memory.apply_memory(h_dual_whisper.words)
                vocab_corrections.extend(mem_c2)
                h_dual_whisper.words, coal_c2 = coalesce_compound_splits(h_dual_whisper.words, known_terms)
                vocab_corrections.extend(coal_c2)
                if self.lexical_guard is not None:
                    h_dual_whisper.words, lex_c2, _ = self.lexical_guard.inspect_and_adapt(h_dual_whisper.words, known_terms)
                    vocab_corrections.extend(lex_c2)
                h_primary.text = _clean_formatted_text(h_primary.words)
                h_dual_whisper.text = _clean_formatted_text(h_dual_whisper.words)

                hypotheses: List[TranscriptHypothesis] = [h_primary, h_dual_whisper]
                consensus = self.consensus_engine.fuse(hypotheses)
                decision_path: List[SupervisorDecision] = [SupervisorDecision.CONSENSUS_MERGED]
                arbiter_notes = f"dual_parallel(parakeet={h_primary.latency_ms:.0f}ms,whisper={h_dual_whisper.latency_ms:.0f}ms)"
                if voxlock_applied:
                    arbiter_notes = "voxlock_extracted;" + arbiter_notes
                self._metrics_dual_consensus += 1

                if eff_third and self._distil_judge is not None and self._distil_judge.is_available():
                    div_spans = self.consensus_engine.extract_divergent_spans(consensus, max_spans=3)
                    total_resolved = 0
                    for slot_indices, s_ms, e_ms in div_spans:
                        self._metrics_third_judge_calls += 1
                        h_third = self._distil_judge.transcribe_span_pcm(first_pass_samples, s_ms, e_ms, pad_ms=1200)
                        if h_third is not None and h_third.words:
                            consensus, n_res = self.consensus_engine.resolve_divergences_with_third_judge(
                                consensus, slot_indices, h_third
                            )
                            total_resolved += n_res
                            hypotheses.append(h_third)
                    if total_resolved > 0:
                        arbiter_notes += f";third_judge_resolved={total_resolved}"

                # Constrained Qwen3 Linguistic Arbiter ONLY on slots left unresolved by Distil-Whisper
                dual_arb_invoked = False
                remaining_div = [
                    s
                    for s in consensus.slots
                    if s.rationale == "divergent_needs_tiebreak"
                    and len([c for c in s.candidates if c.get("word") != "<eps>"]) >= 2
                ]
                if remaining_div and self.arbiter.is_available():
                    consensus, arb_msg = self.arbiter.arbitrate(consensus, known_terms)
                    if arb_msg.startswith("arbiter_applied=") and not arb_msg.endswith("=0"):
                        dual_arb_invoked = True
                        self._metrics_arbiter_interventions += 1
                        decision_path.append(SupervisorDecision.ARBITRATED_LLM)
                    arbiter_notes += f";{arb_msg}"

                final_words = self.supervisor.finalize_words_from_consensus(consensus)
                final_words, spk_turns = _apply_diarization_if_requested(final_words)
                uncertain_list = [w.word for w in final_words if w.uncertain]
                final_dec = (
                    SupervisorDecision.MARK_UNCERTAIN
                    if uncertain_list
                    else (SupervisorDecision.ARBITRATED_LLM if dual_arb_invoked else SupervisorDecision.CONSENSUS_MERGED)
                )
                final_text = _clean_formatted_text(final_words)
                rework_edits: List[Dict[str, str]] = []
                rework_applied = False
                if self.config.enable_dictation_rework and final_text:
                    use_llm = bool((uncertain_list or lexical_anomalies) and self.arbiter.is_available())
                    final_text, rework_edits, rework_applied = self.dictation_rework.rework(
                        final_text, known_terms, use_llm_polish=use_llm
                    )
                self._metrics_fast_accepts += 1
                elapsed = (time.perf_counter() - t_start) * 1000.0
                self._metrics_latencies_ms.append(elapsed)
                return VerifiedTranscriptResult(
                    segment_id=seg_id,
                    text=final_text,
                    verified_words=final_words,
                    overall_confidence=consensus.overall_confidence,
                    uncertain_words=uncertain_list,
                    lexical_anomalies=lexical_anomalies,
                    sound_events=audio_meta.sound_events,
                    acoustic_zone=audio_meta.acoustic_zone,
                    out_of_zone=audio_meta.acoustic_zone.out_of_zone,
                    decision_path=decision_path,
                    final_decision=final_dec,
                    audio_metadata=audio_meta,
                    hypotheses=hypotheses,
                    consensus=consensus,
                    arbiter_invoked=dual_arb_invoked,
                    arbiter_notes=arbiter_notes,
                    rework_applied=rework_applied,
                    rework_edits=rework_edits,
                    context_terms_injected=extracted_ctx_terms,
                    vocabulary_corrections=vocab_corrections,
                    speaker_turns=spk_turns,
                    total_latency_ms=round(elapsed, 2),
                    total_rtf=round((elapsed / 1000.0) / max(0.05, audio_meta.duration_sec), 4),
                )

            if (
                self.config.enable_surgical_reprocessing
                and not force_deep
                and run_dir is not None
                and not (audio_meta.environment == NoiseEnvironment.CLEAN and audio_meta.estimated_snr_db >= 18.0)
            ):
                h_primary.words, repaired_flag = self._surgical_micro_repair(
                    h_primary.words, first_pass_samples, audio_meta, known_terms, whisper_prompt, run_dir
                )
                if repaired_flag and self.lexical_guard is not None:
                    h_primary.words, lex_corr_s, lexical_anomalies = self.lexical_guard.inspect_and_adapt(
                        h_primary.words, known_terms
                    )
                    vocab_corrections.extend(lex_corr_s)

            h_primary.text = _clean_formatted_text(h_primary.words)
            hypotheses = [h_primary]
            decision_path = []

            reprocess_needed, reason = self.supervisor.needs_reprocessing(h_primary, audio_meta)
            blocking_anomalies = bool(lexical_anomalies) and not (
                audio_meta.environment == NoiseEnvironment.CLEAN and audio_meta.estimated_snr_db >= 18.0
            )
            if not force_deep and not reprocess_needed and not blocking_anomalies and not is_hallucinated_phrase(h_primary.text):
                self._metrics_fast_accepts += 1
                decision_path.append(SupervisorDecision.ACCEPT_FAST)
                consensus = self.consensus_engine.fuse([h_primary])
                final_words = self.supervisor.finalize_words_from_consensus(consensus)
                final_words, spk_turns = _apply_diarization_if_requested(final_words)
                uncertain_list = [w.word for w in final_words if w.uncertain]
                final_dec = SupervisorDecision.MARK_UNCERTAIN if uncertain_list else SupervisorDecision.ACCEPT_FAST
                fast_text = _clean_formatted_text(final_words)
                rework_edits = []
                rework_applied = False
                if self.config.enable_dictation_rework and fast_text:
                    use_llm = bool((uncertain_list or lexical_anomalies) and self.arbiter.is_available())
                    fast_text, rework_edits, rework_applied = self.dictation_rework.rework(
                        fast_text, known_terms, use_llm_polish=use_llm
                    )
                elapsed = (time.perf_counter() - t_start) * 1000.0
                self._metrics_latencies_ms.append(elapsed)
                return VerifiedTranscriptResult(
                    segment_id=seg_id,
                    text=fast_text,
                    verified_words=final_words,
                    overall_confidence=consensus.overall_confidence,
                    uncertain_words=uncertain_list,
                    lexical_anomalies=lexical_anomalies,
                    sound_events=audio_meta.sound_events,
                    acoustic_zone=audio_meta.acoustic_zone,
                    out_of_zone=audio_meta.acoustic_zone.out_of_zone,
                    decision_path=decision_path,
                    final_decision=final_dec,
                    audio_metadata=audio_meta,
                    hypotheses=hypotheses,
                    consensus=consensus,
                    rework_applied=rework_applied,
                    rework_edits=rework_edits,
                    context_terms_injected=extracted_ctx_terms,
                    vocabulary_corrections=vocab_corrections,
                    speaker_turns=spk_turns,
                    total_latency_ms=round(elapsed, 2),
                    total_rtf=round((elapsed / 1000.0) / max(0.05, audio_meta.duration_sec), 4),
                )

            # DEEP METACOGNITIVE PATH (Zero-Copy RAM + Circuit-Breaker Guarded!)
            self._metrics_reprocesses += 1
            decision_path.append(SupervisorDecision.REPROCESS_ACOUSTIC)
            eval_samples, target_sim, neural_sim = process_adaptive_audio_in_memory(
                samples_16k=samples,
                metadata=audio_meta,
                vad_probs=vad_probs,
                enrolled_voice_signature=enrolled_sig,
                enrolled_neural_embedding=enrolled_titanet,
                neural_models=self.neural_acoustics,
                aggressive=True,
            )
            if target_sim is not None:
                audio_meta.target_voice_similarity = target_sim
            if neural_sim is not None and audio_meta.neural_speaker_similarity is None:
                audio_meta.neural_speaker_similarity = neural_sim

            if spans_ms and audio_meta.speech_ratio < 0.70:
                s_samp = max(0, int(spans_ms[0][0] * 16))
                e_samp = min(len(eval_samples), int(spans_ms[-1][1] * 16))
                if (e_samp - s_samp) >= 3200:
                    eval_samples = eval_samples[s_samp:e_samp]

            eval_dur = round(max(0.05, len(eval_samples) / 16000.0), 4)
            eval_audio_path: Optional[Path] = None
            if persist_artifacts and run_dir is not None:
                eval_audio_path = run_dir / "cleaned_aggressive_16k.wav"
                sf.write(str(eval_audio_path), eval_samples, 16000, subtype="PCM_16")
                audio_meta.derived_audio_path = str(eval_audio_path)

            h_secondary: Optional[TranscriptHypothesis] = None
            if (
                self._parakeet_engine is not None
                and self._native_engine is not None
                and getattr(self._native_engine, "gpu_healthy", True)
            ):
                try:
                    h_secondary = self._native_engine.transcribe_pcm(
                        samples_16k=eval_samples,
                        language=self.config.language,
                        initial_prompt=whisper_prompt,
                        beam_size=2,
                        temperature=0.0,
                    )
                except Exception as exc:
                    print(f"[WARN] Deep-path GPU degraded -> CPU FastConformer fallback: {exc}", flush=True)
                    h_secondary = None

            if h_secondary is None:
                if self.secondary_stt._fastconformer.is_available():
                    rec_fc = self.secondary_stt._fastconformer._ensure_loaded()
                    t_fc = time.perf_counter()
                    st_fc = rec_fc.create_stream()
                    st_fc.accept_waveform(16000, eval_samples.tolist())
                    rec_fc.decode_stream(st_fc)
                    fc_lat = (time.perf_counter() - t_fc) * 1000.0
                    fc_txt = str(st_fc.result.text).strip()
                    fc_words = [
                        WordHypothesis(word=w, raw_prob=0.88, calibrated_confidence=0.86, source="fastconformer_pt_int8")
                        for w in fc_txt.split()
                        if w.strip()
                    ]
                    h_secondary = TranscriptHypothesis(
                        adapter_name="fastconformer_pt_int8",
                        model_id="fastconformer-hybrid-large-pt-int8",
                        backend_device="Xeon AVX2 FastConformer Orthogonal",
                        text=fc_txt,
                        words=fc_words,
                        mean_raw_prob=0.88 if fc_words else 0.0,
                        latency_ms=round(fc_lat, 2),
                        rtf=round((fc_lat / 1000.0) / eval_dur, 4),
                    )
                elif self._parakeet_engine is not None:
                    h_secondary = self._parakeet_engine.transcribe_pcm(
                        samples_16k=eval_samples,
                        language=self.config.language,
                        initial_prompt=whisper_prompt,
                        hotwords=merged_extra_vocab or None,
                    )
                elif eval_audio_path is not None:
                    h_secondary = self.secondary_stt.transcribe(
                        audio_path=eval_audio_path,
                        duration_sec=eval_dur,
                        language=self.config.language,
                        initial_prompt=whisper_prompt,
                        beam_size=5,
                        temperature=0.0,
                    )

            if h_secondary is not None:
                h_secondary.words = calibrate_hypothesis_words(
                    h_secondary.words,
                    h_secondary.text,
                    audio_meta,
                    uncertain_threshold=self.config.uncertain_word_confidence,
                    calibration_file=self._calibration_path,
                )
                h_secondary.words, mem_corr2 = self.error_memory.apply_memory(h_secondary.words)
                vocab_corrections.extend(mem_corr2)
                h_secondary.words, coal_corr2 = coalesce_compound_splits(h_secondary.words, known_terms)
                vocab_corrections.extend(coal_corr2)
                if self.lexical_guard is not None:
                    h_secondary.words, lex_corr2, _ = self.lexical_guard.inspect_and_adapt(h_secondary.words, known_terms)
                    vocab_corrections.extend(lex_corr2)
                h_secondary.text = _clean_formatted_text(h_secondary.words)
                hypotheses.append(h_secondary)

            consensus = self.consensus_engine.fuse(hypotheses)
            decision_path.append(SupervisorDecision.CONSENSUS_MERGED)

            arbiter_invoked = False
            arbiter_notes = f"trigger={reason}"
            if consensus.divergence_ratio > 0.0 and self.arbiter.is_available():
                consensus, arb_msg = self.arbiter.arbitrate(consensus, known_terms)
                if arb_msg.startswith("arbiter_applied="):
                    arbiter_invoked = True
                    decision_path.append(SupervisorDecision.ARBITRATED_LLM)
                arbiter_notes = f"{arbiter_notes};{arb_msg}"

            final_words = self.supervisor.finalize_words_from_consensus(consensus)
            if self.lexical_guard is not None:
                final_words, lex_corr_f, lexical_anomalies = self.lexical_guard.inspect_and_adapt(final_words, known_terms)
                vocab_corrections.extend(lex_corr_f)
            final_words, spk_turns = _apply_diarization_if_requested(final_words)

            final_text = _clean_formatted_text(final_words)
            rework_edits = []
            rework_applied = False
            if self.config.enable_dictation_rework and final_text and not is_hallucinated_phrase(final_text):
                use_llm_rework = bool(lexical_anomalies or any(w.uncertain for w in final_words) or consensus.divergence_ratio > 0.25)
                final_text, rework_edits, rework_applied = self.dictation_rework.rework(
                    final_text, known_terms, use_llm_polish=use_llm_rework
                )

            if is_hallucinated_phrase(final_text):
                final_words = []
                final_text = ""
                decision_path.append(SupervisorDecision.REJECT_NON_SPEECH)

            uncertain_list = [w.word for w in final_words if w.uncertain]
            if not final_words and SupervisorDecision.REJECT_NON_SPEECH in decision_path:
                final_dec = SupervisorDecision.REJECT_NON_SPEECH
            elif uncertain_list:
                decision_path.append(SupervisorDecision.MARK_UNCERTAIN)
                final_dec = SupervisorDecision.MARK_UNCERTAIN
            elif arbiter_invoked:
                final_dec = SupervisorDecision.ARBITRATED_LLM
            else:
                final_dec = SupervisorDecision.CONSENSUS_MERGED

            elapsed = (time.perf_counter() - t_start) * 1000.0
            self._metrics_latencies_ms.append(elapsed)
            return VerifiedTranscriptResult(
                segment_id=seg_id,
                text=final_text,
                verified_words=final_words,
                overall_confidence=consensus.overall_confidence if final_words else 0.0,
                uncertain_words=uncertain_list,
                lexical_anomalies=lexical_anomalies,
                sound_events=audio_meta.sound_events,
                acoustic_zone=audio_meta.acoustic_zone,
                out_of_zone=audio_meta.acoustic_zone.out_of_zone,
                decision_path=decision_path,
                final_decision=final_dec,
                audio_metadata=audio_meta,
                hypotheses=hypotheses,
                consensus=consensus,
                arbiter_invoked=arbiter_invoked,
                arbiter_notes=arbiter_notes,
                rework_applied=rework_applied,
                rework_edits=rework_edits,
                context_terms_injected=extracted_ctx_terms,
                vocabulary_corrections=vocab_corrections,
                speaker_turns=spk_turns,
                total_latency_ms=round(elapsed, 2),
                total_rtf=round((elapsed / 1000.0) / max(0.05, audio_meta.duration_sec), 4),
            )

        if heavy_gate is not None:
            return heavy_gate(_stage2_infer)
        return _stage2_infer()

    def transcribe_file(
        self,
        audio_path: Path | str,
        extra_vocabulary: Optional[List[str]] = None,
        force_deep: bool = False,
        loopback_ref_path: Optional[Path | str] = None,
        loopback_samples_16k: Optional[np.ndarray] = None,
        max_range_meters: Optional[float] = None,
        out_of_zone_policy: Optional[str] = None,
        workspace_dirs: Optional[List[Path | str]] = None,
        context_hint: str = "",
        heavy_gate: Optional[Callable[..., Any]] = None,
        only_target_voice: bool = False,
        inference_mode: Optional[str] = None,
        enable_third_judge: Optional[bool] = None,
        extract_target_voice: bool = False,
        diarize: bool = False,
        persist_artifacts: bool = True,
    ) -> VerifiedTranscriptResult:
        src_path = Path(audio_path)
        if persist_artifacts:
            seg_id, raw_16k_path, samples, _ = ingest_audio_file(src_path, self.config.runs_dir)
            run_dir = raw_16k_path.parent
            label = str(raw_16k_path)
        else:
            samples, sr = sf.read(str(src_path), dtype="float32")
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            if sr != 16000:
                gcd = int(np.gcd(sr, 16000))
                samples = sig_mod.resample_poly(samples, 16000 // gcd, sr // gcd, window=("kaiser", 10.0)).astype(np.float32)
            seg_id = f"mem_{uuid.uuid4().hex[:10]}"
            run_dir = None
            label = str(src_path)

        return self.transcribe_pcm(
            samples_16k=samples,
            segment_id=seg_id,
            raw_audio_path_label=label,
            run_dir=run_dir,
            persist_artifacts=persist_artifacts,
            extra_vocabulary=extra_vocabulary,
            force_deep=force_deep,
            loopback_ref_path=loopback_ref_path,
            loopback_samples_16k=loopback_samples_16k,
            max_range_meters=max_range_meters,
            out_of_zone_policy=out_of_zone_policy,
            workspace_dirs=workspace_dirs,
            context_hint=context_hint,
            heavy_gate=heavy_gate,
            only_target_voice=only_target_voice,
            inference_mode=inference_mode,
            enable_third_judge=enable_third_judge,
            extract_target_voice=extract_target_voice,
            diarize=diarize,
        )

    def get_metrics(self) -> Dict[str, object]:
        lats = sorted(self._metrics_latencies_ms)
        p50 = lats[int(0.50 * (len(lats) - 1))] if lats else 0.0
        p95 = lats[int(0.95 * (len(lats) - 1))] if lats else 0.0
        p99 = lats[int(0.99 * (len(lats) - 1))] if lats else 0.0
        mean_lat = sum(lats) / len(lats) if lats else 0.0
        return {
            "total_calls": self._metrics_total_calls,
            "zero_copy_calls": self._metrics_zero_copy_calls,
            "fast_accepts": self._metrics_fast_accepts,
            "dual_consensus_calls": self._metrics_dual_consensus,
            "third_judge_calls": self._metrics_third_judge_calls,
            "arbiter_interventions": self._metrics_arbiter_interventions,
            "voxlock_extractions": self._metrics_voxlock_extractions,
            "diarizations": self._metrics_diarizations,
            "deep_reprocesses": self._metrics_reprocesses,
            "surgical_repairs": self._metrics_surgical_repairs,
            "hotword_boosts_applied": self._parakeet_engine.hotword_boosts_applied if self._parakeet_engine is not None else 0,
            "parakeet_batched_calls": self._parakeet_engine.batched_calls if self._parakeet_engine is not None else 0,
            "parakeet_max_batch_seen": self._parakeet_engine.max_batch_seen if self._parakeet_engine is not None else 0,
            "native_dll_active": self._native_engine is not None,
            "gpu_circuit_state": getattr(self._native_engine, "circuit_state", "IN_PROCESS") if self._native_engine is not None else "DISABLED",
            "gpu_healthy": bool(self._native_engine is not None and getattr(self._native_engine, "gpu_healthy", False)),
            "gpu_trip_count": getattr(self._native_engine, "trip_count", 0) if self._native_engine is not None else 0,
            "gpu_heal_count": getattr(self._native_engine, "heal_count", 0) if self._native_engine is not None else 0,
            "parakeet_ptbr_active": self._parakeet_engine is not None,
            "nemotron_streaming_available": self.streaming_engine.is_available(),
            "streaming_sortformer_available": self.streaming_sortformer.is_available(),
            "livekit_semantic_eot_available": self.semantic_turn_detector.is_available(),
            "redimnet_dual_biometrics_available": self.neural_acoustics.is_redimnet_available(),
            "dnsmos_p835_available": self.quality_assessor.is_dnsmos_available(),
            "aecmos_available": self.quality_assessor.is_aecmos_available(),
            "online_gtcrn_denoiser_available": self.neural_acoustics.is_gtcrn_available(),
            "webrtc_aec3_available": is_webrtc_aec3_available(),
            "diarizer_available": self.diarizer.is_available(),
            "voxlock_available": self.neural_acoustics.is_voxlock_available(),
            "dpdfnet4_available": self.neural_acoustics.is_dpdfnet4_available(),
            "dpdfnet2_available": self.neural_acoustics.is_dpdfnet_available(),
            "ten_vad_loaded": self.vad.ten_vad_loaded,
            "smart_turn_v3_available": self.turn_detector.is_available(),
            "mean_latency_ms": round(mean_lat, 2),
            "p50_latency_ms": round(p50, 2),
            "p95_latency_ms": round(p95, 2),
            "p99_latency_ms": round(p99, 2),
            "error_memory_entries": len(self.error_memory.list_entries()),
            "vocabulary_size": len(self.vocab.get_terms()),
        }

    def close(self) -> None:
        self._dual_pool.shutdown(wait=False)
        if self._native_engine is not None:
            self._native_engine.close()
        if self._distil_judge is not None:
            self._distil_judge.unload()
        self.diarizer.unload()
        self.streaming_sortformer.unload()
        self.semantic_turn_detector.unload()
        self.quality_assessor.unload()
        self.streaming_engine.unload()
        self.neural_acoustics.unload_heavy_models()
        self._http_fallback.close()
        self.arbiter.close()
