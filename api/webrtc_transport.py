"""Native WebRTC RTP/SRTP Opus Audio Transport for Adaptive STT Engine v6.0.

Receives DTLS-SRTP Opus audio streams (`POST /v1/webrtc/offer`) via `aiortc`,
resamples RTP frames in RAM to 16 kHz mono float32, drives the exact same
O(1)/chunk 160ms Nemotron + WebRTC AEC3 + Smart Turn v3.2 + Dual-Pass pipeline,
and streams `partial_stable` / `final` JSON events back over a low-latency DataChannel.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from acoustic.aec_loopback import WebRTCAEC3StreamSession
from acoustic.capture_gate import SessionCaptureTracker

try:
    import av  # type: ignore
    from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription  # type: ignore
    from aiortc.mediastreams import MediaStreamError  # type: ignore

    _HAS_AIORTC = True
except Exception:
    av = None  # type: ignore
    RTCConfiguration = None  # type: ignore
    RTCIceServer = None  # type: ignore
    RTCPeerConnection = None  # type: ignore
    RTCSessionDescription = None  # type: ignore
    MediaStreamError = Exception  # type: ignore
    _HAS_AIORTC = False


def is_webrtc_transport_available() -> bool:
    return _HAS_AIORTC


def _build_ice_configuration() -> Any:
    raw = os.environ.get("ADAPTIVE_STT_ICE_SERVERS", "").strip()
    if not raw or not _HAS_AIORTC or RTCConfiguration is None or RTCIceServer is None:
        return None
    try:
        items = json.loads(raw)
        servers = []
        for it in items:
            if isinstance(it, dict) and it.get("urls"):
                servers.append(
                    RTCIceServer(
                        urls=it["urls"],
                        username=it.get("username"),
                        credential=it.get("credential"),
                    )
                )
        return RTCConfiguration(iceServers=servers) if servers else None
    except Exception:
        return None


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


class WebRTCSTTManager:
    """Manages active WebRTC PeerConnections streaming Opus RTP audio to STT v6.0."""

    def __init__(
        self,
        stream_step_fn: Callable[..., Any],
        final_transcribe_fn: Callable[..., Any],
        stt_engine: Any,
        room_tracker: SessionCaptureTracker,
        live_loopback: Any,
        cfg: Any,
        prom_webrtc_gauge: Any = None,
        prom_ttft_hist: Any = None,
        max_sessions: int = 8,
        max_turn_samples: int = 16000 * 45,
    ) -> None:
        self._stream_step_fn = stream_step_fn
        self._final_transcribe_fn = final_transcribe_fn
        self._stt_engine = stt_engine
        self._room_tracker = room_tracker
        self._live_loopback = live_loopback
        self._cfg = cfg
        self._prom_webrtc_gauge = prom_webrtc_gauge
        self._prom_ttft_hist = prom_ttft_hist
        self.max_sessions = max(1, int(max_sessions))
        self.max_turn_samples = int(max_turn_samples)
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._smart_turn_holds = 0
        self._backpressure_drops = 0

    @property
    def active_count(self) -> int:
        return len(self._sessions)

    def _sync_gauge(self) -> None:
        if self._prom_webrtc_gauge is not None:
            self._prom_webrtc_gauge.set(len(self._sessions))

    def list_sessions(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        now = time.time()
        for sid, s in list(self._sessions.items()):
            pc = s["pc"]
            out.append(
                {
                    "session_id": sid,
                    "connection_state": pc.connectionState,
                    "ice_state": pc.iceGatheringState,
                    "age_sec": round(max(0.0, now - s["created_ts"]), 2),
                    "options": s["options"],
                    "stats": dict(s["stats"]),
                }
            )
        return out

    async def close_session(self, session_id: str) -> bool:
        entry = self._sessions.pop(session_id, None)
        if entry is None:
            self._sync_gauge()
            return False
        for t in list(entry["tasks"]):
            if not t.done():
                t.cancel()
        try:
            await entry["pc"].close()
        except Exception:
            pass
        self._sync_gauge()
        return True

    async def close_all(self) -> None:
        for sid in list(self._sessions.keys()):
            await self.close_session(sid)

    async def handle_offer(self, sdp: str, sdp_type: str, options: Dict[str, Any]) -> Dict[str, Any]:
        if not _HAS_AIORTC:
            raise RuntimeError("`aiortc` is not installed on the server.")
        if len(self._sessions) >= self.max_sessions:
            self._backpressure_drops += 1
            raise RuntimeError("max_webrtc_sessions_reached")

        session_id = uuid.uuid4().hex[:12]
        ice_cfg = _build_ice_configuration()
        pc = RTCPeerConnection(configuration=ice_cfg) if ice_cfg is not None else RTCPeerConnection()

        compare_mode = bool(options.get("compare", False))
        only_me = bool(options.get("only_me", False))
        inf_mode = str(options.get("mode") or self._cfg.inference_mode)
        third_judge = bool(options.get("third_judge", True))
        aec_live = bool(options.get("aec_live", False))
        voxlock_mode = bool(options.get("voxlock", False))
        diarize_mode = bool(options.get("diarize", False))
        online_denoise_mode = bool(options.get("online_denoise", False))
        if aec_live:
            self._live_loopback.start()

        sess_tracker = SessionCaptureTracker(initial_floor_dbfs=self._room_tracker.ema_floor_dbfs)
        sess_tracker.calibrated = self._room_tracker.calibrated
        aec_session = WebRTCAEC3StreamSession(stream_delay_ms=20)
        nemotron_session = (
            self._stt_engine.streaming_engine.create_session()
            if self._stt_engine.streaming_engine.is_available()
            else None
        )
        online_gtcrn_session = (
            self._stt_engine.neural_acoustics.create_online_gtcrn_session() if online_denoise_mode else None
        )
        sortformer_session = (
            self._stt_engine.streaming_sortformer.create_session()
            if (diarize_mode and self._stt_engine.streaming_sortformer.is_available())
            else None
        )

        stats: Dict[str, Any] = {"rtp_frames": 0, "audio_sec": 0.0, "partials": 0, "finals": 0}
        tasks: set[asyncio.Task] = set()
        pending_tasks: set[asyncio.Task] = set()

        entry: Dict[str, Any] = {
            "pc": pc,
            "dc": None,
            "created_ts": time.time(),
            "options": dict(options),
            "stats": stats,
            "tasks": tasks,
        }
        self._sessions[session_id] = entry
        self._sync_gauge()

        pre_roll_samples = int(16000 * 0.45)
        pre_roll = np.zeros(0, dtype=np.float32)
        buffer = np.zeros(0, dtype=np.float32)
        prev_partial = ""
        last_step_samples = 0
        step_samples = 2560  # 160ms O(1)/chunk streaming step
        step_idx = 0
        cached_events: list = []
        has_spoken_in_turn = False
        frozen_prefix_words = ""
        frozen_samples_offset = 0
        dc_send_lock = asyncio.Lock()

        async def _send_dc(payload: dict) -> None:
            dc = entry.get("dc")
            if dc is None or getattr(dc, "readyState", "") != "open":
                return
            try:
                async with dc_send_lock:
                    dc.send(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass

        async def _dispatch_final(turn_audio: np.ndarray, trigger: str) -> None:
            res, raw_dict = await asyncio.to_thread(
                self._final_transcribe_fn,
                turn_audio,
                compare_mode,
                only_me,
                inf_mode,
                third_judge,
                aec_live,
                voxlock_mode,
                diarize_mode,
            )
            stats["finals"] += 1
            payload: Dict[str, Any] = {
                "type": "final",
                "trigger": trigger,
                "transport": "webrtc_rtp_opus",
                "result": res.model_dump(),
            }
            if raw_dict is not None:
                payload["without_system"] = raw_dict
            await _send_dc(payload)

        def _reset_turn_state() -> None:
            nonlocal buffer, pre_roll, prev_partial, last_step_samples, step_idx
            nonlocal has_spoken_in_turn, frozen_prefix_words, frozen_samples_offset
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

        async def _handle_control_msg(raw_msg: str) -> None:
            raw_txt = raw_msg.strip()
            cmd = raw_txt.lower()
            if raw_txt.startswith("{"):
                try:
                    jcmd = str(json.loads(raw_txt).get("type", "")).lower()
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
                    else:
                        await _send_dc({"type": "final", "text": "", "confidence": 1.0, "transport": "webrtc_rtp_opus"})
                _reset_turn_state()
            elif cmd == "close":
                if pending_tasks:
                    await asyncio.gather(*list(pending_tasks), return_exceptions=True)
                await self.close_session(session_id)

        async def _consume_audio_track(track: Any) -> None:
            nonlocal buffer, pre_roll, prev_partial, last_step_samples, step_idx, cached_events
            nonlocal has_spoken_in_turn, frozen_prefix_words, frozen_samples_offset
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            try:
                while session_id in self._sessions:
                    try:
                        frame = await track.recv()
                    except MediaStreamError:
                        break
                    except asyncio.CancelledError:
                        raise

                    out_parts = []
                    for rf in resampler.resample(frame):
                        arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                        if len(arr) > 0:
                            out_parts.append(arr)
                    if not out_parts:
                        continue
                    pcm = np.concatenate(out_parts).astype(np.float32)
                    stats["rtp_frames"] += 1
                    stats["audio_sec"] = round(stats["audio_sec"] + len(pcm) / 16000.0, 3)

                    buffer = np.concatenate([buffer, pcm])
                    if not has_spoken_in_turn:
                        pre_roll = np.concatenate([pre_roll, pcm])[-pre_roll_samples:]

                    if len(buffer) >= self.max_turn_samples:
                        snap = buffer.copy()
                        _reset_turn_state()
                        if len(pending_tasks) < 2:
                            t_task = asyncio.create_task(_dispatch_final(snap, "max_turn_backpressure_flush"))
                            pending_tasks.add(t_task)
                            tasks.add(t_task)
                            t_task.add_done_callback(lambda t: (pending_tasks.discard(t), tasks.discard(t)))
                        else:
                            self._backpressure_drops += 1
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
                            self._stream_step_fn,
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

                        if ttft_ms is not None and self._prom_ttft_hist is not None:
                            self._prom_ttft_hist.observe(ttft_ms)

                        stable_prefix = nemotron_stable or (
                            _longest_common_word_prefix(prev_partial, cur_partial) if prev_partial else ""
                        )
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
                        if has_spoken_in_turn and trailing_silence_ms >= 260 and self._stt_engine.turn_detector.is_available():
                            tpred = await asyncio.to_thread(self._stt_engine.turn_detector.predict, buffer)
                            sem_pred = (
                                await asyncio.to_thread(
                                    self._stt_engine.semantic_turn_detector.predict, cur_partial, self._cfg.language
                                )
                                if (cur_partial.strip() and self._stt_engine.semantic_turn_detector.is_available())
                                else None
                            )
                            sem_ok = True if sem_pred is None else sem_pred.complete
                            if tpred.probability >= 0.58 and sem_ok and trailing_silence_ms >= 260:
                                semantic_eot = True
                                fused_decision = "fused_dual_fast_commit"
                            elif (sem_pred is not None and not sem_pred.complete and trailing_silence_ms < 1900) or (
                                tpred.probability < 0.35 and trailing_silence_ms < 1650
                            ):
                                semantic_eot = False
                                fused_decision = "fused_hold_incomplete"
                                self._smart_turn_holds += 1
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

                        stats["partials"] += 1
                        await _send_dc(
                            {
                                "type": "partial_stable",
                                "transport_encoding": "webrtc_rtp_opus",
                                "stable_text": stable_prefix,
                                "provisional_text": cur_partial,
                                "ttft_ms": ttft_ms,
                                "step_latency_ms": step_lat_ms,
                                "streaming_o_n": self._stt_engine.streaming_engine.is_available(),
                                "streaming_diarization": streaming_diar_info,
                                "online_gtcrn_active": online_gtcrn_session is not None,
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
                                tasks.add(t_task)
                                t_task.add_done_callback(lambda t: (pending_tasks.discard(t), tasks.discard(t)))
                            else:
                                self._backpressure_drops += 1
                        elif not has_spoken_in_turn and len(buffer) > 16000 * 2.5:
                            buffer = pre_roll.copy()
                            last_step_samples = len(buffer)
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        @pc.on("datachannel")
        def on_datachannel(channel: Any) -> None:
            entry["dc"] = channel

            def _emit_ready() -> None:
                try:
                    channel.send(
                        json.dumps({"type": "webrtc_ready", "session_id": session_id, "codec": "opus_rtp"})
                    )
                except Exception:
                    pass

            if getattr(channel, "readyState", "") == "open":
                _emit_ready()
            else:
                channel.on("open")(_emit_ready)

            @channel.on("message")
            def on_message(message: Any) -> None:
                if isinstance(message, str):
                    t = asyncio.create_task(_handle_control_msg(message))
                    tasks.add(t)
                    t.add_done_callback(tasks.discard)

        @pc.on("track")
        def on_track(track: Any) -> None:
            if getattr(track, "kind", "") == "audio":
                t = asyncio.create_task(_consume_audio_track(track))
                tasks.add(t)
                t.add_done_callback(tasks.discard)

        @pc.on("connectionstatechange")
        def on_connectionstatechange() -> None:
            if pc.connectionState in ("failed", "closed"):
                t = asyncio.create_task(self.close_session(session_id))
                tasks.add(t)
                t.add_done_callback(tasks.discard)

        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=sdp_type))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        # Wait briefly for ICE gathering completion (bounded at 3.0s for virtual adapters)
        t0 = time.monotonic()
        while pc.iceGatheringState != "complete" and (time.monotonic() - t0) < 3.0:
            await asyncio.sleep(0.05)

        return {
            "session_id": session_id,
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
            "transport": "webrtc_rtp_opus",
            "ice_state": pc.iceGatheringState,
        }
