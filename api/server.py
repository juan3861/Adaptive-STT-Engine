"""Industrial HTTP, Drop-in OpenAI/Deepgram & True O(N) 160ms Streaming API — Adaptive STT Engine v6.0.

v6.0 World Industrial Ceiling Upgrades:
1. True Cache-Aware O(N) 160ms Streaming (`Nemotron 3.5 ASR Streaming 0.6B INT8` OnlineRecognizer)
   + Prefix-Freeze O(N) fallback + Dual-Pass EOT Rescoring.
2. 100% Zero-Copy In-Memory Hot Path (`stt_engine.transcribe_pcm(..., persist_artifacts=False)` —
   zero temporary WAV writes/reads on `/stream`, `/v1/listen`, `/compare`, `/transcribe`, `/v1/audio/transcriptions`).
3. C++ WebRTC AEC3 10ms frame-by-frame live echo cancellation (`WebRTCAEC3StreamSession`).
4. Multi-Speaker Neural Diarization (`diarize=True` / `diarize=1`) with owner recognition (`Mestre Ruan`).
5. Process-Isolated RX 580 Vulkan Worker telemetry (`gpu_circuit_state`: `CLOSED`/`OPEN`/`HALF_OPEN`).
6. Security & Anti-OOM Backpressure: optional `ADAPTIVE_STT_API_KEY` (`Bearer` / `X-API-Key`),
   configurable CORS, per-session max turn buffer (`45s`), max pending tasks (`2`), max concurrent WS (`16`).
7. Drop-in `POST /v1/audio/transcriptions` (OpenAI Whisper API) & `WS /v1/listen` (Deepgram Streaming API).
8. Industrial Observability: `GET /metrics/prometheus` (`prometheus-client` histograms & gauges).
"""
from __future__ import annotations

import asyncio
import io
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import psutil
import scipy.signal as signal
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, CollectorRegistry, generate_latest
from pydantic import BaseModel, Field

from acoustic.aec_loopback import (
    WebRTCAEC3StreamSession,
    cancel_acoustic_echo_nlms,
    is_webrtc_aec3_available,
    probe_wasapi_loopback_device,
)
from acoustic.capture_gate import SessionCaptureTracker
from acoustic.distance_meter import estimate_acoustic_zone
from acoustic.live_loopback import LiveWasapiLoopbackBuffer
from api.webrtc_transport import WebRTCSTTManager, is_webrtc_transport_available
from audio.opus_codec import OpusFrameDecoder, decode_any_audio_bytes_to_16k, is_opus_available
from engine.config import EngineConfig
from engine.orchestrator import AdaptiveSTTEngine
from engine.schemas import VerifiedTranscriptResult


class TranscribePathRequest(BaseModel):
    file_path: str
    loopback_ref_path: Optional[str] = None
    extra_vocabulary: List[str] = Field(default_factory=list)
    force_deep: bool = False
    max_range_meters: Optional[float] = None
    out_of_zone_policy: Optional[str] = None
    workspace_dirs: List[str] = Field(default_factory=list)
    context_hint: str = ""
    only_target_voice: bool = False
    inference_mode: Optional[str] = None
    enable_third_judge: Optional[bool] = None
    extract_target_voice: bool = False
    diarize: bool = False
    persist_artifacts: bool = False


class FeedbackCorrectionRequest(BaseModel):
    wrong_surface: str
    validated_right: str
    environment: str = "any"
    snr_db: float = 15.0
    add_to_vocabulary: bool = True


class VocabularyUpdateRequest(BaseModel):
    terms: List[str]


class WebRTCOfferRequest(BaseModel):
    sdp: str
    type: str = "offer"
    only_me: bool = False
    mode: Optional[str] = None
    third_judge: bool = True
    aec_live: bool = False
    voxlock: bool = False
    diarize: bool = False
    online_denoise: bool = False
    compare: bool = False


class AdmissionGate:
    """Limits concurrent heavy inferences so parallel requests queue instead of degrading each other."""

    def __init__(self, heavy_slots: int = 2) -> None:
        self.heavy_slots = heavy_slots
        self._sem = threading.Semaphore(heavy_slots)
        self._lock = threading.Lock()
        self.waiting = 0
        self.running = 0
        self.completed = 0
        self.max_wait_ms = 0.0
        self.total_wait_ms = 0.0

    def run(self, fn, *args, **kwargs):
        t0 = time.perf_counter()
        with self._lock:
            self.waiting += 1
        self._sem.acquire()
        wait_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.waiting -= 1
            self.running += 1
            self.max_wait_ms = max(self.max_wait_ms, wait_ms)
            self.total_wait_ms += wait_ms
        try:
            return fn(*args, **kwargs)
        finally:
            self._sem.release()
            with self._lock:
                self.running -= 1
                self.completed += 1

    def stats(self) -> dict:
        with self._lock:
            done = max(1, self.completed)
            return {
                "heavy_slots": self.heavy_slots,
                "waiting": self.waiting,
                "running": self.running,
                "completed": self.completed,
                "max_queue_wait_ms": round(self.max_wait_ms, 2),
                "mean_queue_wait_ms": round(self.total_wait_ms / done, 2),
            }


def _decode_bytes_to_16k_mono(raw_bytes: bytes) -> np.ndarray:
    """Decode WAV/FLAC/OGG/OPUS/WEBM/MP3 bytes directly in RAM (zero disk temp files!) to 16 kHz mono."""
    return decode_any_audio_bytes_to_16k(raw_bytes)


def _longest_common_word_prefix(a: str, b: str) -> str:
    wa = a.strip().split()
    wb = b.strip().split()
    common: List[str] = []
    for x, y in zip(wa, wb):
        if x.lower().strip(".,!?") == y.lower().strip(".,!?"):
            common.append(y)
        else:
            break
    return " ".join(common)


def create_app(config: Optional[EngineConfig] = None, use_resident_whisper: bool = True) -> FastAPI:
    cfg = config or EngineConfig()
    stt_engine = AdaptiveSTTEngine(config=cfg, use_resident_whisper=use_resident_whisper)
    gate = AdmissionGate(heavy_slots=2)
    stream_lane = threading.Lock()
    hp_sos = signal.butter(2, 75.0, btype="highpass", fs=16000, output="sos")
    cached_wasapi_device = probe_wasapi_loopback_device()
    room_tracker = SessionCaptureTracker()
    live_loopback = LiveWasapiLoopbackBuffer(max_seconds=20.0)

    # Dedicated Prometheus registry per app instance (prevents duplicate registration in unit tests)
    prom_reg = CollectorRegistry()
    prom_req_total = Counter("adaptive_stt_requests_total", "Total STT calls", ["endpoint"], registry=prom_reg)
    prom_latency_ms = Histogram(
        "adaptive_stt_latency_ms",
        "End-to-end transcription latency in milliseconds",
        buckets=(50, 120, 250, 500, 1000, 2000, 4000, 8000, 15000),
        registry=prom_reg,
    )
    prom_ttft_ms = Histogram(
        "adaptive_stt_stream_ttft_ms",
        "Streaming first-token latency in milliseconds",
        buckets=(30, 60, 100, 160, 250, 400, 700, 1200),
        registry=prom_reg,
    )
    prom_ws_gauge = Gauge("adaptive_stt_active_ws_sessions", "Active WebSocket streaming sessions", registry=prom_reg)
    prom_webrtc_gauge = Gauge("adaptive_stt_active_webrtc_sessions", "Active WebRTC RTP Opus sessions", registry=prom_reg)
    prom_gpu_state = Gauge("adaptive_stt_gpu_healthy", "1 if RX 580 Vulkan worker is healthy else 0", registry=prom_reg)
    prom_rss_mb = Gauge("adaptive_stt_process_rss_mb", "API process RSS memory in MB", registry=prom_reg)

    api_key_required = os.environ.get("ADAPTIVE_STT_API_KEY", "").strip()
    max_concurrent_ws = int(os.environ.get("ADAPTIVE_STT_MAX_WS", "16"))
    max_turn_samples = int(16000 * float(os.environ.get("ADAPTIVE_STT_MAX_TURN_SEC", "45.0")))

    def _check_ws_auth(ws: WebSocket) -> bool:
        if not api_key_required:
            return True
        tok = (
            ws.query_params.get("token", "")
            or ws.headers.get("x-api-key", "")
            or ws.headers.get("authorization", "").removeprefix("Bearer ").removeprefix("bearer ").strip()
        )
        return tok == api_key_required

    def _stream_o_n_step(
        delta_pcm: np.ndarray,
        buffer_np: np.ndarray,
        step_idx: int,
        cached_events: list,
        only_target_voice: bool,
        session_tracker: SessionCaptureTracker,
        aec_live: bool,
        aec_session: WebRTCAEC3StreamSession,
        nemotron_session: Any,
        frozen_prefix_words: str,
        frozen_samples_offset: int,
        online_gtcrn_session: Any = None,
        sortformer_session: Any = None,
    ):
        """True O(1)-per-chunk streaming decode: AEC3 10ms -> Online GTCRN -> 5-Signal Gate -> Sortformer -> Nemotron 3.5 160ms."""
        clean_delta = delta_pcm
        aec_erle = 0.0
        aec_delay_ms = aec_session.tracked_delay_ms
        if aec_live and live_loopback.is_active and len(delta_pcm) >= 160:
            ref_hist = live_loopback.get_reference_history(len(delta_pcm), lookback_samples=5600)
            if ref_hist is not None:
                clean_delta, aec_erle, aec_delay_ms = aec_session.process_chunk_with_history(delta_pcm, ref_hist)
            else:
                ref = live_loopback.get_recent_reference(len(delta_pcm))
                if ref is not None:
                    clean_delta, aec_erle = aec_session.process_chunk(delta_pcm, ref)

        if online_gtcrn_session is not None and len(clean_delta) >= 256:
            clean_delta = online_gtcrn_session.process_chunk(clean_delta)

        # Rolling <=2.5s window strictly for bounded O(1) VAD/CaptureGate/TitaNet evaluation
        tail_np = buffer_np[-min(len(buffer_np), 16000 * 2 + 8000) :]
        if (aec_erle > 0.0 or online_gtcrn_session is not None) and len(clean_delta) <= len(tail_np):
            tail_np = tail_np.copy()
            tail_np[-len(clean_delta) :] = clean_delta

        hp_tail = signal.sosfilt(hp_sos, tail_np).astype(np.float32) if len(tail_np) > 32 else tail_np
        spans_raw, vad_probs = stt_engine.vad.detect_speech_spans(hp_tail)
        cap = session_tracker.evaluate_turn_chunk(tail_np, spans_raw)
        zone = estimate_acoustic_zone(tail_np, vad_probs, cfg.reference_0_5m_dbfs, cfg.max_range_meters)

        events = cached_events
        if stt_engine.sed and (step_idx % 6 == 0 or not cached_events):
            events = stt_engine.sed.detect_events(hp_tail[-min(len(hp_tail), 16000) :])

        speaker_sim: Optional[float] = None
        if cap.is_real_speech and (
            only_target_voice
            or (
                sortformer_session is not None
                and not sortformer_session.has_owner_bound
                and (step_idx % 2 == 0)
            )
        ):
            _, speaker_sim = stt_engine.verify_target_speaker(tail_np, spans_ms=spans_raw, min_cosine=0.34)
            if only_target_voice and not session_tracker.check_biometric_hysteresis(speaker_sim):
                cap.is_real_speech = False
                cap.reason = f"foreign_voice_blocked:{speaker_sim:.2f}" if speaker_sim is not None else "foreign_voice_blocked"

        streaming_diar_info: Optional[Dict[str, Any]] = None
        if sortformer_session is not None:
            s_res = sortformer_session.accept_chunk(clean_delta)
            if (
                cap.is_real_speech
                and speaker_sim is not None
                and speaker_sim >= 0.45
                and s_res.dominant_speaker_slot is not None
                and not s_res.overlap_detected
            ):
                sortformer_session.bind_owner_slot(s_res.dominant_speaker_slot, "Mestre Ruan")
            streaming_diar_info = {
                "active_speakers": s_res.active_speakers,
                "dominant_speaker": s_res.dominant_speaker_label,
                "overlap_detected": s_res.overlap_detected,
                "slot_max_probs": s_res.slot_max_probs,
                "latency_ms": s_res.latency_ms,
            }

        cur_partial = ""
        stable_text = ""
        step_lat_ms = 0.0
        ttft_ms: Optional[float] = None
        new_frozen_prefix = frozen_prefix_words
        new_frozen_offset = frozen_samples_offset

        if cap.is_real_speech:
            hp_delta = signal.sosfilt(hp_sos, clean_delta).astype(np.float32) if len(clean_delta) > 32 else clean_delta
            peak = float(np.max(np.abs(hp_tail))) + 1e-8
            gain = min(4.0, 0.50 / peak) if peak < 0.35 else 1.0
            asr_delta = np.clip(hp_delta * gain, -0.98, 0.98).astype(np.float32)

            if nemotron_session is not None and stt_engine.streaming_engine.is_available():
                with stream_lane:
                    sres = nemotron_session.accept_chunk(asr_delta, speech_active=True)
                cur_partial = sres.provisional_text
                stable_text = sres.stable_text
                step_lat_ms = sres.step_latency_ms
                ttft_ms = sres.ttft_ms
            elif stt_engine._parakeet_engine is not None:
                unconfirmed_tail = buffer_np[frozen_samples_offset:]
                if len(unconfirmed_tail) > 16000 * 3:
                    trim_extra = len(unconfirmed_tail) - int(16000 * 2.4)
                    new_frozen_offset = frozen_samples_offset + trim_extra
                    unconfirmed_tail = buffer_np[new_frozen_offset:]
                hp_u = signal.sosfilt(hp_sos, unconfirmed_tail).astype(np.float32) if len(unconfirmed_tail) > 32 else unconfirmed_tail
                asr_u = np.clip(hp_u * gain, -0.98, 0.98).astype(np.float32)
                t0 = time.perf_counter()
                with stream_lane:
                    hyp_p = stt_engine._parakeet_engine.transcribe_pcm(asr_u, language=cfg.language)
                step_lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                tail_txt = hyp_p.text.strip()
                cur_partial = f"{new_frozen_prefix} {tail_txt}".strip() if new_frozen_prefix else tail_txt
                if len(cur_partial.split()) >= 2:
                    stable_text = " ".join(cur_partial.split()[:-1])
                ttft_ms = step_lat_ms

        return (
            spans_raw,
            len(tail_np),
            zone,
            events,
            cur_partial,
            stable_text,
            step_lat_ms,
            ttft_ms,
            cap,
            speaker_sim,
            aec_erle,
            aec_delay_ms,
            new_frozen_prefix,
            new_frozen_offset,
            streaming_diar_info,
        )

    def _final_transcribe_zero_copy(
        buffer_np: np.ndarray,
        with_raw_compare: bool = False,
        only_target_voice: bool = False,
        inference_mode: Optional[str] = None,
        enable_third_judge: Optional[bool] = None,
        aec_live: bool = False,
        extract_target_voice: bool = False,
        diarize: bool = False,
    ):
        """100% Zero-Copy In-Memory final EOT transcription (ZERO disk WAV writes!)."""
        ref_samples = live_loopback.get_recent_reference(len(buffer_np)) if (aec_live and live_loopback.is_active) else None
        raw_dict = None
        if with_raw_compare:
            raw_hyp = None
            if stt_engine._native_engine is not None and getattr(stt_engine._native_engine, "gpu_healthy", True):
                try:
                    raw_hyp = gate.run(
                        stt_engine._native_engine.transcribe_pcm,
                        samples_16k=buffer_np,
                        language=cfg.language,
                        initial_prompt="",
                        beam_size=1,
                        temperature=0.0,
                        force_full_ctx=True,
                    )
                except Exception:
                    raw_hyp = None
            if raw_hyp is None and stt_engine._parakeet_engine is not None:
                raw_hyp = gate.run(
                    stt_engine._parakeet_engine.transcribe_pcm,
                    samples_16k=buffer_np,
                    language=cfg.language,
                )
            if raw_hyp is not None:
                raw_dict = {
                    "model": raw_hyp.model_id,
                    "device": raw_hyp.backend_device,
                    "text": raw_hyp.text,
                    "latency_ms": raw_hyp.latency_ms,
                    "rtf": raw_hyp.rtf,
                }

        res = stt_engine.transcribe_pcm(
            samples_16k=buffer_np,
            persist_artifacts=False,
            heavy_gate=gate.run,
            only_target_voice=only_target_voice,
            inference_mode=inference_mode,
            enable_third_judge=enable_third_judge,
            loopback_samples_16k=ref_samples,
            extract_target_voice=extract_target_voice,
            diarize=diarize,
        )
        prom_latency_ms.observe(res.total_latency_ms)
        return res, raw_dict

    active_ws_sessions = {"count": 0, "smart_turn_holds": 0, "backpressure_drops": 0, "last_ttft_ms": None}
    webrtc_manager = WebRTCSTTManager(
        stream_step_fn=_stream_o_n_step,
        final_transcribe_fn=_final_transcribe_zero_copy,
        stt_engine=stt_engine,
        room_tracker=room_tracker,
        live_loopback=live_loopback,
        cfg=cfg,
        prom_webrtc_gauge=prom_webrtc_gauge,
        prom_ttft_hist=prom_ttft_ms,
        max_sessions=8,
        max_turn_samples=max_turn_samples,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.stt_engine = stt_engine
        await asyncio.to_thread(stt_engine.warmup_gpu)
        if use_resident_whisper:
            def _warm_hot_paths() -> None:
                try:
                    if stt_engine._parakeet_engine is not None:
                        stt_engine._parakeet_engine.ensure_loaded()
                    stt_engine.neural_acoustics.extract_redimnet_embedding(np.zeros(16000, dtype=np.float32))
                    if stt_engine.quality_assessor.is_dnsmos_available():
                        stt_engine.quality_assessor.score_dnsmos(np.zeros(16000, dtype=np.float32))
                    if stt_engine.semantic_turn_detector.is_available():
                        stt_engine.semantic_turn_detector.predict("olá", cfg.language)
                    if stt_engine.streaming_sortformer.is_available():
                        sf_s = stt_engine.streaming_sortformer.create_session()
                        sf_s.accept_chunk(np.zeros(8000, dtype=np.float32), flush=True)
                except Exception as exc:
                    print(f"[WARN] Non-fatal ONNX hot-path prewarm notice: {exc}", flush=True)

            await asyncio.to_thread(_warm_hot_paths)
        yield
        await webrtc_manager.close_all()
        live_loopback.stop()
        stt_engine.close()

    app = FastAPI(
        title="ADAPTIVE STT ENGINE v7.0 (Absolute Industrial Brutal Ceiling)",
        version="7.0.0",
        description=(
            "Absolute Industrial Brutal Ceiling: Streaming Sortformer v2.1 4-Spk Overlap + Dual-Modality EOT "
            "(Smart-Turn v3.2 + LiveKit Q8 PT-BR) + Nemotron 3.5 160ms O(N) + Online GTCRN + DNSMOS P.835 & AECMOS + "
            "Dual Biometrics (TitaNet + ReDimNet-B2) + C++ Parakeet Micro-Batching + RX 580 Safe DynCtx + Opus PLC + WebRTC STUN/TURN"
        ),
        lifespan=lifespan,
    )

    cors_env = os.environ.get("ADAPTIVE_STT_CORS_ORIGINS", "*").strip()
    cors_origins = [o.strip() for o in cors_env.split(",") if o.strip()] if cors_env != "*" else ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def optional_api_key_guard(request: Request, call_next):
        if api_key_required and request.url.path not in ("/health", "/metrics/prometheus"):
            tok = (
                request.headers.get("x-api-key", "")
                or request.headers.get("authorization", "").removeprefix("Bearer ").removeprefix("bearer ").strip()
            )
            if tok != api_key_required:
                return JSONResponse(status_code=401, content={"detail": "Unauthorized: invalid or missing API key"})
        return await call_next(request)

    @app.get("/health")
    async def health():
        gpu_ok = bool(stt_engine._native_engine is not None and getattr(stt_engine._native_engine, "gpu_healthy", False))
        prom_gpu_state.set(1.0 if gpu_ok else 0.0)
        return {
            "status": "ok",
            "version": "7.0.0",
            "nemotron_streaming_o_n_active": stt_engine.streaming_engine.is_available(),
            "parakeet_ptbr_active": stt_engine._parakeet_engine is not None,
            "parakeet_hotwords_and_logprobs": stt_engine._parakeet_engine is not None,
            "parakeet_micro_batching_active": bool(
                stt_engine._parakeet_engine is not None and getattr(cfg, "enable_parakeet_micro_batching", True)
            ),
            "native_dll_active": stt_engine._native_engine is not None,
            "gpu_process_isolated": bool(getattr(cfg, "use_gpu_process_isolation", False)),
            "gpu_circuit_state": getattr(stt_engine._native_engine, "circuit_state", "IN_PROCESS") if stt_engine._native_engine is not None else "DISABLED",
            "whisper_gpu_healthy": gpu_ok,
            "whisper_gpu_error": getattr(stt_engine._native_engine, "last_gpu_error", "") if stt_engine._native_engine is not None else "",
            "distil_ptbr_judge_available": stt_engine._distil_judge is not None and stt_engine._distil_judge.is_available(),
            "dual_parallel_consensus": bool(stt_engine._parakeet_engine is not None and gpu_ok),
            "webrtc_aec3_10ms_available": is_webrtc_aec3_available(),
            "diarizer_multi_speaker_available": stt_engine.diarizer.is_available(),
            "streaming_sortformer_available": stt_engine.streaming_sortformer.is_available(),
            "dpdfnet4_available": stt_engine.neural_acoustics.is_dpdfnet4_available(),
            "dpdfnet2_available": stt_engine.neural_acoustics.is_dpdfnet_available(),
            "voxlock_available": stt_engine.neural_acoustics.is_voxlock_available(),
            "titanet_speaker_biometrics_loaded": stt_engine.neural_acoustics.is_titanet_available(),
            "redimnet_dual_biometrics_available": stt_engine.neural_acoustics.is_redimnet_available(),
            "silero_vad_loaded": stt_engine.vad._session is not None,
            "ten_vad_loaded": stt_engine.vad.ten_vad_loaded,
            "smart_turn_v3_available": stt_engine.turn_detector.is_available(),
            "livekit_semantic_eot_available": stt_engine.semantic_turn_detector.is_available(),
            "gtcrn_neural_denoiser_loaded": stt_engine.neural_acoustics.is_gtcrn_available(),
            "online_gtcrn_denoiser_available": stt_engine.neural_acoustics.is_gtcrn_available(),
            "dnsmos_p835_available": stt_engine.quality_assessor.is_dnsmos_available(),
            "aecmos_available": stt_engine.quality_assessor.is_aecmos_available(),
            "zipformer_sed_loaded": stt_engine.sed is not None and stt_engine.sed.is_available(),
            "arbiter_llm_available": stt_engine.arbiter.is_available(),
            "whisper_available": stt_engine.primary_stt.is_available(),
            "fastconformer_orthogonal_available": stt_engine.secondary_stt._fastconformer.is_available(),
            "zero_copy_ram_pipeline": True,
            "openai_v1_compatible": True,
            "deepgram_v1_listen_compatible": True,
            "opus_ws_transport_available": is_opus_available(),
            "opus_plc_available": is_opus_available(),
            "webrtc_rtp_transport_available": is_webrtc_transport_available(),
            "wan_ice_servers_configured": bool(os.environ.get("ADAPTIVE_STT_ICE_SERVERS", "").strip()),
            "active_webrtc_sessions": webrtc_manager.active_count,
            "prometheus_metrics_available": True,
            "auth_required": bool(api_key_required),
            "wasapi_loopback_device": cached_wasapi_device,
            "live_wasapi_aec_active": live_loopback.is_active,
            "live_wasapi_aec_rms_dbfs": live_loopback.last_rms_dbfs,
            "room_noise_floor_dbfs": room_tracker.ema_floor_dbfs,
            "room_calibrated": room_tracker.calibrated,
        }

    @app.get("/capabilities")
    def capabilities():
        return {
            "product": "ADAPTIVE-STT-ENGINE",
            "version": "7.0.0",
            "streaming_pass1_model": "nemotron-3.5-asr-streaming-0.6b-160ms-int8",
            "primary_model": "parakeet-tdt-0.6b-v3-ptBR-int8",
            "orthogonal_gpu_model": cfg.whisper_model_path.name,
            "third_judge_model": "distil-whisper-large-v3-ptbr-int8",
            "diarization_models": [
                "nvidia-streaming-sortformer-4spk-v2.1",
                "pyannote-segmentation-3.0-int8",
                "nemo-titanet-small-192d",
                "redimnet-b2-192d",
            ],
            "eot_models": ["pipecat-smart-turn-v3.2", "livekit-turn-detector-q8-ptbr"],
            "quality_models": ["microsoft-dnsmos-p835", "microsoft-aecmos"],
            "aec_engine": "WebRTC-AEC3-C++-10ms" if is_webrtc_aec3_available() else "NLMS-STFT",
            "denoiser_tier": "Online-GTCRN + DPDFNet4 + VoxLock-INT8",
            "distance_zones_supported_m": [0.5, 1.0, 3.0],
            "features": [
                "true_cache_aware_o_n_160ms_streaming_nemotron_3_5",
                "nvidia_streaming_sortformer_v2_1_real_time_overlap_diarization",
                "dual_modality_eot_smart_turn_plus_livekit_semantic_ptbr",
                "online_frame_by_frame_gtcrn_denoiser",
                "microsoft_dnsmos_p835_and_aecmos_quality_gating",
                "dual_architecture_biometrics_titanet_plus_redimnet_b2",
                "parakeet_cpp_dynamic_micro_batching_decode_streams",
                "safe_dyn_ctx_gpu_plus_constrained_qwen3_arbiter",
                "zero_copy_in_memory_ram_hot_path",
                "parakeet_modified_beam_search_token_hotword_boosting",
                "parakeet_real_ys_log_probs_mbr_consensus",
                "process_isolated_vulkan_gpu_worker_circuit_breaker_self_healing",
                "cpp_webrtc_aec3_10ms_live_echo_cancellation",
                "openai_v1_audio_transcriptions_drop_in",
                "deepgram_v1_listen_streaming_drop_in",
                "opus_ws_compressed_streaming_with_plc",
                "webrtc_rtp_opus_transport_with_stun_turn",
                "prometheus_observability_and_ws_backpressure",
            ],
        }

    @app.post("/calibrate-noise-floor")
    async def calibrate_noise_floor(file: UploadFile = File(...)):
        prom_req_total.labels(endpoint="/calibrate-noise-floor").inc()
        raw_bytes = await file.read()
        samples = await asyncio.to_thread(_decode_bytes_to_16k_mono, raw_bytes)
        return await asyncio.to_thread(room_tracker.calibrate_room_silence, samples)

    @app.post("/aec/toggle")
    def toggle_live_aec(enable: bool = True, device_index: Optional[int] = None):
        if enable:
            ok = live_loopback.start(device_index=device_index)
            return {"active": ok, "device": live_loopback.device_name, "engine": "webrtc_aec3_10ms" if is_webrtc_aec3_available() else "nlms"}
        live_loopback.stop()
        return {"active": False, "device": live_loopback.device_name}

    @app.get("/metrics")
    async def metrics():
        m = stt_engine.get_metrics()
        m["admission_gate"] = gate.stats()
        m["active_ws_sessions"] = active_ws_sessions["count"]
        m["active_webrtc_sessions"] = webrtc_manager.active_count
        m["smart_turn_holds"] = active_ws_sessions["smart_turn_holds"]
        m["backpressure_drops"] = active_ws_sessions["backpressure_drops"]
        m["last_stream_ttft_ms"] = active_ws_sessions["last_ttft_ms"]
        m["room_noise_floor_dbfs"] = room_tracker.ema_floor_dbfs
        m["live_wasapi_aec_active"] = live_loopback.is_active
        m["live_wasapi_aec_rms_dbfs"] = live_loopback.last_rms_dbfs
        m["process_rss_mb"] = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
        return m

    @app.get("/metrics/prometheus")
    def metrics_prometheus():
        prom_ws_gauge.set(active_ws_sessions["count"])
        prom_webrtc_gauge.set(webrtc_manager.active_count)
        gpu_ok = bool(stt_engine._native_engine is not None and getattr(stt_engine._native_engine, "gpu_healthy", False))
        prom_gpu_state.set(1.0 if gpu_ok else 0.0)
        prom_rss_mb.set(psutil.Process().memory_info().rss / (1024 * 1024))
        return Response(content=generate_latest(prom_reg), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/webrtc/offer")
    async def webrtc_offer(req: WebRTCOfferRequest):
        prom_req_total.labels(endpoint="/v1/webrtc/offer").inc()
        if not is_webrtc_transport_available():
            raise HTTPException(status_code=503, detail="WebRTC transport unavailable (`aiortc` not installed).")
        try:
            return await webrtc_manager.handle_offer(
                sdp=req.sdp,
                sdp_type=req.type,
                options={
                    "only_me": req.only_me,
                    "mode": req.mode or cfg.inference_mode,
                    "third_judge": req.third_judge,
                    "aec_live": req.aec_live,
                    "voxlock": req.voxlock,
                    "diarize": req.diarize,
                    "online_denoise": req.online_denoise,
                    "compare": req.compare,
                },
            )
        except RuntimeError as exc:
            if "max_webrtc_sessions_reached" in str(exc):
                raise HTTPException(status_code=429, detail="Maximum concurrent WebRTC sessions reached.")
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/v1/webrtc/sessions")
    def list_webrtc_sessions():
        return {"active_sessions": webrtc_manager.active_count, "sessions": webrtc_manager.list_sessions()}

    @app.delete("/v1/webrtc/sessions/{session_id}")
    async def close_webrtc_session(session_id: str):
        closed = await webrtc_manager.close_session(session_id)
        return {"closed": closed, "session_id": session_id, "active_sessions": webrtc_manager.active_count}

    @app.post("/internal/chaos/trip-gpu")
    def chaos_trip_gpu(request: Request, cooldown_sec: float = 4.0):
        client_host = request.client.host if request.client else ""
        if client_host not in ("127.0.0.1", "::1", "localhost", "testclient"):
            raise HTTPException(status_code=403, detail="Chaos endpoint restricted to localhost.")
        eng = stt_engine._native_engine
        if eng is None or not hasattr(eng, "force_trip_for_test"):
            raise HTTPException(status_code=400, detail="GPU worker does not support chaos circuit trip.")
        eng.force_trip_for_test("chaos_injected_gpu_fault", cooldown_override_sec=cooldown_sec)
        return {
            "tripped": True,
            "gpu_circuit_state": eng.circuit_state,
            "gpu_healthy": eng.gpu_healthy,
            "cooldown_sec": cooldown_sec,
        }

    @app.post("/internal/chaos/heal-gpu")
    def chaos_heal_gpu(request: Request):
        client_host = request.client.host if request.client else ""
        if client_host not in ("127.0.0.1", "::1", "localhost", "testclient"):
            raise HTTPException(status_code=403, detail="Chaos endpoint restricted to localhost.")
        eng = stt_engine._native_engine
        if eng is None or not hasattr(eng, "_maybe_trigger_background_heal"):
            return {"healing": False}
        eng._maybe_trigger_background_heal()
        return {"healing": True, "gpu_circuit_state": eng.circuit_state, "gpu_healthy": eng.gpu_healthy}

    @app.post("/transcribe/path", response_model=VerifiedTranscriptResult)
    def transcribe_by_path(req: TranscribePathRequest):
        prom_req_total.labels(endpoint="/transcribe/path").inc()
        p = Path(req.file_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Audio file not found: {p}")
        res = stt_engine.transcribe_file(
            p,
            extra_vocabulary=req.extra_vocabulary,
            force_deep=req.force_deep,
            loopback_ref_path=req.loopback_ref_path,
            max_range_meters=req.max_range_meters,
            out_of_zone_policy=req.out_of_zone_policy,
            workspace_dirs=req.workspace_dirs or None,
            context_hint=req.context_hint,
            heavy_gate=gate.run,
            only_target_voice=req.only_target_voice,
            inference_mode=req.inference_mode,
            enable_third_judge=req.enable_third_judge,
            extract_target_voice=req.extract_target_voice,
            diarize=req.diarize,
            persist_artifacts=req.persist_artifacts,
        )
        prom_latency_ms.observe(res.total_latency_ms)
        return res

    @app.post("/transcribe", response_model=VerifiedTranscriptResult)
    async def transcribe_upload(
        file: UploadFile = File(...),
        extra_vocabulary: str = Form(default=""),
        force_deep: bool = Form(default=False),
        max_range_meters: float = Form(default=3.0),
        out_of_zone_policy: str = Form(default="tag_passive"),
        only_target_voice: bool = Form(default=False),
        inference_mode: str = Form(default="superhuman_dual"),
        enable_third_judge: bool = Form(default=True),
        extract_target_voice: bool = Form(default=False),
        diarize: bool = Form(default=False),
    ):
        prom_req_total.labels(endpoint="/transcribe").inc()
        raw_bytes = await file.read()
        samples = await asyncio.to_thread(_decode_bytes_to_16k_mono, raw_bytes)
        terms = [t.strip() for t in extra_vocabulary.split(",") if t.strip()]
        res = await asyncio.to_thread(
            stt_engine.transcribe_pcm,
            samples,
            raw_audio_path_label=file.filename or "upload_pcm_16k",
            persist_artifacts=False,
            extra_vocabulary=terms,
            force_deep=force_deep,
            max_range_meters=max_range_meters,
            out_of_zone_policy=out_of_zone_policy,
            heavy_gate=gate.run,
            only_target_voice=only_target_voice,
            inference_mode=inference_mode,
            enable_third_judge=enable_third_judge,
            extract_target_voice=extract_target_voice,
            diarize=diarize,
        )
        prom_latency_ms.observe(res.total_latency_ms)
        return res

    @app.post("/v1/audio/transcriptions")
    async def openai_compatible_transcriptions(
        file: UploadFile = File(...),
        model: str = Form(default="adaptive-stt-v6"),
        language: str = Form(default="pt"),
        prompt: str = Form(default=""),
        response_format: str = Form(default="json"),
        diarize: bool = Form(default=False),
        only_target_voice: bool = Form(default=False),
    ):
        """100% Drop-in OpenAI `/v1/audio/transcriptions` endpoint powered by Adaptive STT Engine v6.0."""
        prom_req_total.labels(endpoint="/v1/audio/transcriptions").inc()
        raw_bytes = await file.read()
        samples = await asyncio.to_thread(_decode_bytes_to_16k_mono, raw_bytes)
        prompt_terms = [t.strip() for t in prompt.replace(";", ",").split(",") if t.strip()] if prompt else []
        inf_mode = "ultra_fast" if "fast" in model.lower() else "superhuman_dual"
        res = await asyncio.to_thread(
            stt_engine.transcribe_pcm,
            samples,
            raw_audio_path_label=file.filename or "openai_v1_upload",
            persist_artifacts=False,
            extra_vocabulary=prompt_terms,
            context_hint=prompt,
            heavy_gate=gate.run,
            only_target_voice=only_target_voice,
            inference_mode=inf_mode,
            diarize=diarize,
        )
        prom_latency_ms.observe(res.total_latency_ms)
        if response_format == "text":
            return PlainTextResponse(res.text)
        if response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": language,
                "duration": res.audio_metadata.duration_sec,
                "text": res.text,
                "words": [
                    {
                        "word": w.word,
                        "start": round(w.start_ms / 1000.0, 3),
                        "end": round(w.end_ms / 1000.0, 3),
                        "probability": w.calibrated_confidence,
                        "speaker": w.speaker,
                    }
                    for w in res.verified_words
                ],
                "speaker_turns": res.speaker_turns,
                "confidence": res.overall_confidence,
                "latency_ms": res.total_latency_ms,
            }
        return {"text": res.text}

    @app.post("/compare")
    async def compare_upload(
        file: UploadFile = File(...),
        extra_vocabulary: str = Form(default=""),
        force_deep: bool = Form(default=False),
        max_range_meters: float = Form(default=3.0),
        only_target_voice: bool = Form(default=False),
        inference_mode: str = Form(default="superhuman_dual"),
        enable_third_judge: bool = Form(default=True),
        extract_target_voice: bool = Form(default=False),
        diarize: bool = Form(default=False),
    ):
        """Zero-Copy RAM comparison: Raw unguarded baseline vs Full Adaptive STT Engine v6.0."""
        prom_req_total.labels(endpoint="/compare").inc()
        raw_bytes = await file.read()
        terms = [t.strip() for t in extra_vocabulary.split(",") if t.strip()]

        def _run_compare():
            samples = _decode_bytes_to_16k_mono(raw_bytes)
            dur = round(len(samples) / 16000.0, 4)

            raw_hyp = None
            if stt_engine._native_engine is not None and getattr(stt_engine._native_engine, "gpu_healthy", True):
                try:
                    raw_hyp = stt_engine._native_engine.transcribe_pcm(
                        samples_16k=samples,
                        language=cfg.language,
                        initial_prompt="",
                        beam_size=1,
                        temperature=0.0,
                        force_full_ctx=True,
                    )
                except Exception:
                    raw_hyp = None
            if raw_hyp is None and stt_engine._parakeet_engine is not None:
                raw_hyp = stt_engine._parakeet_engine.transcribe_pcm(samples_16k=samples, language=cfg.language)

            ada_res = stt_engine.transcribe_pcm(
                samples_16k=samples,
                raw_audio_path_label=file.filename or "compare_in_memory",
                persist_artifacts=False,
                extra_vocabulary=terms,
                force_deep=force_deep,
                max_range_meters=max_range_meters,
                only_target_voice=only_target_voice,
                inference_mode=inference_mode,
                enable_third_judge=enable_third_judge,
                extract_target_voice=extract_target_voice,
                diarize=diarize,
            )
            prom_latency_ms.observe(ada_res.total_latency_ms)
            return {
                "duration_sec": dur,
                "without_system": {
                    "model": raw_hyp.model_id if raw_hyp else "unavailable",
                    "device": raw_hyp.backend_device if raw_hyp else "unavailable",
                    "text": raw_hyp.text if raw_hyp else "",
                    "latency_ms": raw_hyp.latency_ms if raw_hyp else 0.0,
                    "rtf": raw_hyp.rtf if raw_hyp else 0.0,
                },
                "with_system": ada_res.model_dump(),
            }

        return await asyncio.to_thread(gate.run, _run_compare)

    @app.post("/feedback")
    def record_feedback(req: FeedbackCorrectionRequest):
        prom_req_total.labels(endpoint="/feedback").inc()
        accepted = stt_engine.error_memory.record_correction(
            wrong_surface=req.wrong_surface,
            validated_right=req.validated_right,
            environment=req.environment,
            snr_db=req.snr_db,
        )
        if accepted and req.add_to_vocabulary:
            stt_engine.vocab.add_terms([req.validated_right])
        return {
            "accepted": accepted,
            "reason": "stored_in_validated_memory" if accepted else "rejected_insufficient_acoustic_compatibility",
            "entries": stt_engine.error_memory.list_entries(),
        }

    @app.post("/vocabulary")
    def add_vocabulary(req: VocabularyUpdateRequest):
        prom_req_total.labels(endpoint="/vocabulary").inc()
        updated = stt_engine.vocab.add_terms(req.terms)
        return {"vocabulary": updated}

    @app.post("/enroll-voice")
    def enroll_voice(req: TranscribePathRequest):
        prom_req_total.labels(endpoint="/enroll-voice").inc()
        p = Path(req.file_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Audio file not found: {p}")
        return stt_engine.enroll_target_voice(p)

    async def _handle_streaming_ws(ws: WebSocket, deepgram_protocol: bool = False) -> None:
        if not _check_ws_auth(ws):
            await ws.close(code=4401)
            return
        if active_ws_sessions["count"] >= max_concurrent_ws:
            active_ws_sessions["backpressure_drops"] += 1
            await ws.close(code=1013)
            return

        await ws.accept()
        active_ws_sessions["count"] += 1
        prom_req_total.labels(endpoint="/v1/listen" if deepgram_protocol else "/stream").inc()

        compare_mode = ws.query_params.get("compare", "0") in ("1", "true", "yes")
        only_me = ws.query_params.get("only_me", "0") in ("1", "true", "yes")
        inf_mode = ws.query_params.get("mode", cfg.inference_mode)
        third_judge = ws.query_params.get("third_judge", "1") in ("1", "true", "yes")
        aec_live = ws.query_params.get("aec_live", "0") in ("1", "true", "yes")
        voxlock_mode = ws.query_params.get("voxlock", "0") in ("1", "true", "yes")
        diarize_mode = ws.query_params.get("diarize", "0") in ("1", "true", "yes")
        online_denoise_mode = ws.query_params.get("online_denoise", "0") in ("1", "true", "yes")
        encoding = ws.query_params.get("encoding", "pcm16").lower()
        opus_sr = int(ws.query_params.get("sample_rate", "48000"))
        opus_decoder: Optional[OpusFrameDecoder] = None
        if encoding == "opus":
            if not is_opus_available():
                await ws.close(code=4400)
                active_ws_sessions["count"] = max(0, active_ws_sessions["count"] - 1)
                return
            opus_decoder = OpusFrameDecoder(input_sample_rate=opus_sr)
        if aec_live:
            live_loopback.start()

        sess_tracker = SessionCaptureTracker(initial_floor_dbfs=room_tracker.ema_floor_dbfs)
        sess_tracker.calibrated = room_tracker.calibrated
        aec_session = WebRTCAEC3StreamSession(stream_delay_ms=20)
        nemotron_session = stt_engine.streaming_engine.create_session() if stt_engine.streaming_engine.is_available() else None
        online_gtcrn_session = (
            stt_engine.neural_acoustics.create_online_gtcrn_session() if online_denoise_mode else None
        )
        sortformer_session = (
            stt_engine.streaming_sortformer.create_session()
            if (diarize_mode and stt_engine.streaming_sortformer.is_available())
            else None
        )

        pre_roll_samples = int(16000 * 0.45)
        pre_roll = np.zeros(0, dtype=np.float32)
        buffer = np.zeros(0, dtype=np.float32)
        prev_partial = ""
        last_step_samples = 0
        step_samples = 2560  # 160ms native O(1) cache-aware streaming step!
        step_idx = 0
        cached_events: list = []
        has_spoken_in_turn = False
        frozen_prefix_words = ""
        frozen_samples_offset = 0
        ws_send_lock = asyncio.Lock()
        pending_tasks: set[asyncio.Task] = set()

        async def _safe_send(payload: dict) -> None:
            try:
                safe_payload = jsonable_encoder(payload)
                async with ws_send_lock:
                    await ws.send_json(safe_payload)
            except (WebSocketDisconnect, RuntimeError):
                pass
            except Exception as exc:
                print(f"[WARN] WS _safe_send error: {exc}", flush=True)

        async def _dispatch_final(turn_audio: np.ndarray, trigger: str) -> None:
            res, raw_dict = await asyncio.to_thread(
                _final_transcribe_zero_copy,
                turn_audio,
                compare_mode,
                only_me,
                inf_mode,
                third_judge,
                aec_live,
                voxlock_mode,
                diarize_mode,
            )
            if deepgram_protocol:
                dg_words = [
                    {
                        "word": w.word.strip(".,!?;:").lower(),
                        "punctuated_word": w.word,
                        "start": round(w.start_ms / 1000.0, 3),
                        "end": round(w.end_ms / 1000.0, 3),
                        "confidence": w.calibrated_confidence,
                        "speaker": w.speaker or 0,
                    }
                    for w in res.verified_words
                ]
                await _safe_send(
                    {
                        "type": "Results",
                        "is_final": True,
                        "speech_final": True,
                        "duration": res.audio_metadata.duration_sec,
                        "trigger": trigger,
                        "channel": {
                            "alternatives": [
                                {
                                    "transcript": res.text,
                                    "confidence": res.overall_confidence,
                                    "words": dg_words,
                                }
                            ]
                        },
                        "speaker_turns": res.speaker_turns,
                    }
                )
                return

            payload: Dict[str, Any] = {"type": "final", "trigger": trigger, "result": res.model_dump(mode="json")}
            if raw_dict is not None:
                payload["without_system"] = raw_dict
            await _safe_send(payload)

        def _reset_turn_state() -> None:
            nonlocal buffer, pre_roll, prev_partial, last_step_samples, step_idx, has_spoken_in_turn, frozen_prefix_words, frozen_samples_offset
            buffer = np.zeros(0, dtype=np.float32)
            pre_roll = np.zeros(0, dtype=np.float32)
            prev_partial = ""
            last_step_samples = 0
            step_idx = 0
            has_spoken_in_turn = False
            frozen_prefix_words = ""
            frozen_samples_offset = 0
            sess_tracker.end_turn()
            if nemotron_session is not None:
                nemotron_session.reset()
            if sortformer_session is not None:
                sortformer_session.reset()
            if online_gtcrn_session is not None:
                online_gtcrn_session.reset()

        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if "bytes" in msg and msg["bytes"]:
                    if opus_decoder is not None:
                        pcm = opus_decoder.decode_packet(msg["bytes"])
                        if len(pcm) == 0:
                            continue
                    else:
                        pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                    buffer = np.concatenate([buffer, pcm])
                    if not has_spoken_in_turn:
                        pre_roll = np.concatenate([pre_roll, pcm])[-pre_roll_samples:]

                    # Hard anti-OOM turn ceiling (45s): auto-commit cleanly if someone talks non-stop > 45s
                    if len(buffer) >= max_turn_samples:
                        snap = buffer.copy()
                        _reset_turn_state()
                        if len(pending_tasks) < 2:
                            t_task = asyncio.create_task(_dispatch_final(snap, "max_turn_backpressure_flush"))
                            pending_tasks.add(t_task)
                            t_task.add_done_callback(pending_tasks.discard)
                        else:
                            active_ws_sessions["backpressure_drops"] += 1
                        continue

                    if len(buffer) - last_step_samples >= step_samples and len(buffer) >= 2560:
                        delta_pcm = buffer[last_step_samples:].copy()
                        last_step_samples = len(buffer)
                        (
                            spans,
                            tail_len,
                            zone,
                            cached_events,
                            cur_partial,
                            nemotron_stable,
                            step_lat_ms,
                            ttft_ms,
                            cap,
                            spk_sim,
                            aec_erle,
                            aec_delay_ms,
                            frozen_prefix_words,
                            frozen_samples_offset,
                            streaming_diar_info,
                        ) = await asyncio.to_thread(
                            _stream_o_n_step,
                            delta_pcm,
                            buffer,
                            step_idx,
                            cached_events,
                            only_me,
                            sess_tracker,
                            aec_live,
                            aec_session,
                            nemotron_session,
                            frozen_prefix_words,
                            frozen_samples_offset,
                            online_gtcrn_session,
                            sortformer_session,
                        )
                        step_idx += 1

                        if ttft_ms is not None:
                            active_ws_sessions["last_ttft_ms"] = ttft_ms
                            prom_ttft_ms.observe(ttft_ms)

                        stable_prefix = nemotron_stable or (_longest_common_word_prefix(prev_partial, cur_partial) if prev_partial else "")
                        if not stable_prefix and cur_partial:
                            words_c = cur_partial.split()
                            if len(words_c) >= 2:
                                stable_prefix = " ".join(words_c[:-1])
                        if cur_partial:
                            prev_partial = cur_partial

                        if not has_spoken_in_turn and cap.is_real_speech and (bool(cur_partial.strip()) or cap.vad_speech_ms >= 200):
                            has_spoken_in_turn = True
                            if len(buffer) < pre_roll_samples + len(pcm) and len(pre_roll) > 0:
                                buffer = np.concatenate([pre_roll, buffer])
                                last_step_samples = len(buffer)

                        trailing_silence_ms = 0
                        if spans:
                            tail_ms = int(round(tail_len * 1000.0 / 16000.0))
                            trailing_silence_ms = max(0, tail_ms - spans[-1][1])
                        elif has_spoken_in_turn:
                            trailing_silence_ms = 850

                        turn_info = None
                        run_eot_probe = (
                            has_spoken_in_turn
                            and trailing_silence_ms >= 260
                            and stt_engine.turn_detector.is_available()
                            and (trailing_silence_ms >= 550 or (step_idx % 2 == 0))
                        )
                        if run_eot_probe:
                            if cur_partial.strip() and stt_engine.semantic_turn_detector.is_available():
                                tpred, sem_pred = await asyncio.gather(
                                    asyncio.to_thread(stt_engine.turn_detector.predict, buffer),
                                    asyncio.to_thread(stt_engine.semantic_turn_detector.predict, cur_partial, cfg.language),
                                )
                            else:
                                tpred = await asyncio.to_thread(stt_engine.turn_detector.predict, buffer)
                                sem_pred = None
                            sem_ok = True if sem_pred is None else sem_pred.complete
                            if tpred.probability >= 0.58 and sem_ok and trailing_silence_ms >= 260:
                                semantic_eot = True
                                fused_decision = "fused_dual_fast_commit"
                            elif (sem_pred is not None and not sem_pred.complete and trailing_silence_ms < 1900) or (
                                tpred.probability < 0.35 and trailing_silence_ms < 1650
                            ):
                                semantic_eot = False
                                fused_decision = "fused_hold_incomplete"
                                active_ws_sessions["smart_turn_holds"] += 1
                            else:
                                semantic_eot = (
                                    (bool(cur_partial) and cur_partial[-1] in ".?!" and trailing_silence_ms >= 320)
                                    or trailing_silence_ms >= 900
                                )
                                fused_decision = "fused_silence_fallback"
                            turn_info = {
                                "probability": tpred.probability,
                                "complete": tpred.complete,
                                "latency_ms": tpred.latency_ms,
                                "semantic_probability": sem_pred.probability if sem_pred else None,
                                "semantic_complete": sem_pred.complete if sem_pred else None,
                                "fused_decision": fused_decision,
                            }
                        else:
                            semantic_eot = has_spoken_in_turn and (
                                (bool(cur_partial) and cur_partial[-1] in ".?!" and trailing_silence_ms >= 320)
                                or trailing_silence_ms >= 750
                            )

                        if deepgram_protocol:
                            await _safe_send(
                                {
                                    "type": "Results",
                                    "is_final": False,
                                    "speech_final": semantic_eot,
                                    "ttft_ms": ttft_ms,
                                    "step_latency_ms": step_lat_ms,
                                    "streaming_diarization": streaming_diar_info,
                                    "channel": {
                                        "alternatives": [
                                            {
                                                "transcript": cur_partial,
                                                "stable_transcript": stable_prefix,
                                                "confidence": 0.92 if cur_partial else 0.0,
                                            }
                                        ]
                                    },
                                }
                            )
                        else:
                            await _safe_send(
                                {
                                    "type": "partial_stable",
                                    "transport_encoding": encoding,
                                    "stable_text": stable_prefix,
                                    "provisional_text": cur_partial,
                                    "ttft_ms": ttft_ms,
                                    "step_latency_ms": step_lat_ms,
                                    "streaming_o_n": stt_engine.streaming_engine.is_available(),
                                    "streaming_diarization": streaming_diar_info,
                                    "online_gtcrn_active": online_gtcrn_session is not None,
                                    "opus_plc_frames": opus_decoder.plc_frames_generated if opus_decoder is not None else 0,
                                    "zone": zone.model_dump(),
                                    "sound_events": [e.model_dump() for e in cached_events[:3]],
                                    "capture_gate": {
                                        "active": cap.is_real_speech,
                                        "reason": cap.reason,
                                        "active_dbfs": cap.active_rms_dbfs,
                                        "floor_dbfs": cap.noise_floor_dbfs,
                                        "voiced_ms": cap.voiced_ms,
                                        "speaker_sim": spk_sim,
                                        "only_target_voice": only_me,
                                        "aec_erle_db": aec_erle,
                                        "aec_delay_ms": aec_delay_ms,
                                    },
                                    "turn_detector": turn_info,
                                    "semantic_end_of_turn": semantic_eot,
                                }
                            )

                        if semantic_eot and len(buffer) >= 8000:
                            turn_snapshot = buffer.copy()
                            _reset_turn_state()
                            if len(pending_tasks) < 2:
                                t_task = asyncio.create_task(_dispatch_final(turn_snapshot, "semantic_eot"))
                                pending_tasks.add(t_task)
                                t_task.add_done_callback(pending_tasks.discard)
                            else:
                                active_ws_sessions["backpressure_drops"] += 1
                        elif not has_spoken_in_turn and len(buffer) > 16000 * 2.5:
                            buffer = pre_roll.copy()
                            last_step_samples = len(buffer)

                elif "text" in msg and msg["text"]:
                    raw_txt = msg["text"].strip()
                    cmd = raw_txt.lower()
                    # Also accept Deepgram JSON control frames: {"type": "Finalize"} / {"type": "CloseStream"}
                    if raw_txt.startswith("{"):
                        try:
                            import json as _json
                            jcmd = str(_json.loads(raw_txt).get("type", "")).lower()
                            if jcmd in ("finalize", "flush"):
                                cmd = "commit"
                            elif jcmd in ("closestream", "close"):
                                cmd = "close"
                        except Exception:
                            pass

                    if cmd in ("commit", "flush", "end"):
                        had_pending = bool(pending_tasks)
                        if pending_tasks:
                            await asyncio.gather(*list(pending_tasks), return_exceptions=True)
                        if has_spoken_in_turn and len(buffer) >= 800:
                            await _dispatch_final(buffer.copy(), "explicit_commit")
                        elif not had_pending:
                            if len(buffer) >= 800:
                                await _dispatch_final(buffer.copy(), "explicit_commit")
                            elif deepgram_protocol:
                                await _safe_send({"type": "Results", "is_final": True, "speech_final": True, "channel": {"alternatives": [{"transcript": "", "confidence": 1.0, "words": []}]}})
                            else:
                                await _safe_send({"type": "final", "text": "", "confidence": 1.0})
                        _reset_turn_state()
                    elif cmd == "close":
                        if pending_tasks:
                            await asyncio.gather(*list(pending_tasks), return_exceptions=True)
                        break
        except WebSocketDisconnect:
            pass
        finally:
            active_ws_sessions["count"] = max(0, active_ws_sessions["count"] - 1)
            for t in list(pending_tasks):
                if not t.done():
                    t.cancel()

    @app.websocket("/stream")
    async def websocket_stream(ws: WebSocket):
        await _handle_streaming_ws(ws, deepgram_protocol=False)

    @app.websocket("/v1/listen")
    async def websocket_deepgram_v1_listen(ws: WebSocket):
        await _handle_streaming_ws(ws, deepgram_protocol=True)

    return app


app = create_app()
