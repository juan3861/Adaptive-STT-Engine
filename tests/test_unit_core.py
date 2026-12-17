"""Unit tests for Adaptive STT Engine v2.0 (AGI Auditory Cortex)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.signal as signal
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acoustic.aec_loopback import cancel_acoustic_echo_nlms
from acoustic.distance_meter import estimate_acoustic_zone
from acoustic.noise_analysis import analyze_acoustic_scene
from acoustic.sound_events import NeuralSoundEventDetector
from acoustic.vad import SileroVADEngine
from audio.ingestion import ingest_audio_file
from audio.retention import enforce_runs_retention
from engine.config import EngineConfig, compute_dynamic_audio_ctx
from engine.orchestrator import group_vad_spans_into_chunks
from engine.schemas import DistanceZoneLabel, NoiseEnvironment, TranscriptHypothesis, WordHypothesis
from intelligence.confidence import apply_isotonic_curve, fit_and_save_isotonic_knots, is_hallucinated_phrase
from intelligence.consensus import ProbabilisticConsensusEngine, coalesce_compound_splits
from intelligence.dictation_rework import normalize_transcript_text, validate_rework_against_acoustic_gate
from intelligence.lexical_guard import PTBRLexicalGuard
from learning.context_extractor import WorkspaceAsrContextExtractor
from learning.error_memory import ValidatedErrorMemory
from recognition.whisper_vulkan import merge_bpe_tokens_to_words


class TestAdaptiveSTTCoreV2(unittest.TestCase):
    def test_dyn_ctx_scaling(self) -> None:
        self.assertEqual(compute_dynamic_audio_ctx(3.9), 512)
        self.assertEqual(compute_dynamic_audio_ctx(0.5), 512)
        self.assertEqual(compute_dynamic_audio_ctx(15.0), 960)
        self.assertEqual(compute_dynamic_audio_ctx(29.5), 0)

    def test_bpe_token_merge_exposes_low_subtoken_prob(self) -> None:
        tokens = [
            {"text": "[_BEG_]", "p": 0.90, "offsets": {"from": 0, "to": 0}},
            {"text": " A", "p": 0.79, "offsets": {"from": 910, "to": 980}},
            {"text": "eter", "p": 0.37, "offsets": {"from": 980, "to": 1290}},
            {"text": " Mind", "p": 0.87, "offsets": {"from": 1290, "to": 1630}},
            {"text": ".", "p": 0.55, "offsets": {"from": 1630, "to": 1800}},
        ]
        words = merge_bpe_tokens_to_words(tokens)
        self.assertEqual(len(words), 2)
        self.assertLess(words[0].raw_prob, 0.50)

    def test_distance_zone_meter_monotonic_scaling(self) -> None:
        sr = 16000
        # Load real speech sample for realistic envelope & spectrum
        y, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        y_close = (y / (np.max(np.abs(y)) + 1e-8) * 0.65).astype(np.float32)

        # Simulate 3.8m far-field: -18 dB level + exponentially decaying room impulse response (RT60 ~0.45s)
        rng = np.random.default_rng(42)
        rir_len = int(0.35 * sr)
        t_rir = np.arange(rir_len, dtype=np.float32) / sr
        rir = rng.standard_normal(rir_len).astype(np.float32) * np.exp(-t_rir / 0.08)
        rir[0] = 0.35  # Weak direct path vs reverberant tail
        rir /= np.linalg.norm(rir)
        y_far = signal.fftconvolve(y_close * 0.11, rir, mode="full")[: len(y_close)].astype(np.float32)

        cfg = EngineConfig()
        vad = SileroVADEngine(cfg.models_dir / "silero_vad.onnx")
        _, p_close = vad.detect_speech_spans(y_close)
        _, p_far = vad.detect_speech_spans(y_far)

        z_close = estimate_acoustic_zone(y_close, p_close, reference_0_5m_dbfs=-18.0, max_range_meters=3.0)
        z_far = estimate_acoustic_zone(y_far, p_far, reference_0_5m_dbfs=-18.0, max_range_meters=1.5)

        self.assertLess(z_close.estimated_distance_m, 1.0)
        self.assertIn(z_close.zone, (DistanceZoneLabel.CLOSE_0_5M, DistanceZoneLabel.NEAR_1_0M))
        self.assertGreater(z_far.estimated_distance_m, z_close.estimated_distance_m + 1.2)
        self.assertTrue(z_far.out_of_zone)

    def test_sound_event_detector_phone_ring_and_speech(self) -> None:
        cfg = EngineConfig()
        sed = NeuralSoundEventDetector(cfg.audio_tagging_dir)
        self.assertTrue(sed.is_available())

        # Generate classic dual-tone telephone ring cadence (440 + 480 Hz / 880 + 960 Hz)
        sr = 16000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        ring = (0.35 * np.sin(2 * np.pi * 880.0 * t) + 0.35 * np.sin(2 * np.pi * 960.0 * t)).astype(np.float32)
        events_ring = sed.detect_events(ring)
        cats_ring = [e.category for e in events_ring]
        self.assertIn("phone_ring", cats_ring)

        speech_wav, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        events_sp = sed.detect_events(speech_wav)
        self.assertIn("speech", [e.category for e in events_sp])

    def test_nlms_loopback_aec_echo_reduction(self) -> None:
        rng = np.random.default_rng(7)
        n = 16000 * 3
        speaker_music = (0.3 * np.sin(2 * np.pi * 440.0 * (np.arange(n) / 16000.0)) + 0.1 * rng.standard_normal(n)).astype(np.float32)
        # Simulated delayed echo in mic (lag = 320 samples = 20ms)
        mic_echo = np.pad(speaker_music * 0.65, (320, 0))[:n].astype(np.float32)
        cleaned, erle_db = cancel_acoustic_echo_nlms(mic_echo, speaker_music)
        self.assertGreater(erle_db, 8.0)
        self.assertLess(np.sqrt(np.mean(cleaned**2)), np.sqrt(np.mean(mic_echo**2)) * 0.45)

    def test_ptbr_lexical_guard_repairs_corrupted_and_quarantines_gibberish(self) -> None:
        guard = PTBRLexicalGuard()
        words = [
            WordHypothesis(word="arquiteture", raw_prob=0.52, calibrated_confidence=0.52),
            WordHypothesis(word="AetherMind", raw_prob=0.80, calibrated_confidence=0.80),
            WordHypothesis(word="zxqwkj", raw_prob=0.35, calibrated_confidence=0.35),
        ]
        adapted, corrs, anomalies = guard.inspect_and_adapt(words, ["AetherMind", "Voice Runtime"])
        self.assertEqual(adapted[0].word.lower(), "arquitetura")
        self.assertEqual(adapted[1].word, "AetherMind")
        self.assertTrue(adapted[2].lexical_anomaly)
        self.assertTrue(adapted[2].uncertain)
        self.assertIn("zxqwkj", anomalies)
        self.assertGreaterEqual(len(corrs), 1)

    def test_isotonic_pava_monotonicity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_f = Path(td) / "cal.json"
            sample_pairs = [(0.1, 0), (0.2, 0), (0.35, 1), (0.4, 0), (0.55, 1), (0.7, 1), (0.85, 1), (0.95, 1)]
            knots = fit_and_save_isotonic_knots(sample_pairs, out_f)
            ys = [k[1] for k in knots]
            for i in range(len(ys) - 1):
                self.assertLessEqual(ys[i], ys[i + 1])
            self.assertGreater(apply_isotonic_curve(0.9, knots), apply_isotonic_curve(0.2, knots))

    def test_confusion_network_and_error_memory(self) -> None:
        h0 = TranscriptHypothesis(
            adapter_name="whisper",
            model_id="w",
            backend_device="vk",
            text="Abre o barulho projeto",
            words=[
                WordHypothesis(word="Abre", raw_prob=0.95, calibrated_confidence=0.95, source="w"),
                WordHypothesis(word="o", raw_prob=0.92, calibrated_confidence=0.92, source="w"),
                WordHypothesis(word="barulho", raw_prob=0.32, calibrated_confidence=0.32, source="w"),
                WordHypothesis(word="projeto", raw_prob=0.96, calibrated_confidence=0.96, source="w"),
            ],
        )
        h1 = TranscriptHypothesis(
            adapter_name="fastconformer",
            model_id="fc",
            backend_device="cpu",
            text="Abre o projeto",
            words=[
                WordHypothesis(word="Abre", raw_prob=0.90, calibrated_confidence=0.90, source="fc"),
                WordHypothesis(word="o", raw_prob=0.90, calibrated_confidence=0.90, source="fc"),
                WordHypothesis(word="projeto", raw_prob=0.92, calibrated_confidence=0.92, source="fc"),
            ],
        )
        rep = ProbabilisticConsensusEngine().fuse([h0, h1])
        self.assertEqual(rep.merged_text, "Abre o projeto")

        with tempfile.TemporaryDirectory() as td:
            mem = ValidatedErrorMemory(Path(td))
            self.assertTrue(mem.record_correction("azulado", "zoado", "fan_stationary", 12.0))
            self.assertFalse(mem.record_correction("ventilador ligado", "abrir navegador"))

    def test_workspace_asr_context_extractor(self) -> None:
        ext = WorkspaceAsrContextExtractor()
        ws_terms = ext.extract_from_workspace([ROOT / "acoustic", ROOT / "intelligence"], max_terms=15)
        self.assertTrue(any(t.lower() in ("denoiser", "sound", "dictation", "lexical") for t in ws_terms))
        hint_terms = ext.extract_from_text_hint("Vamos abrir o AdaptiveSTTEngine e checar a RX580 via Vulkan.")
        self.assertIn("AdaptiveSTTEngine", hint_terms)
        self.assertIn("RX580", hint_terms)

    def test_dictation_rework_normalization_and_acoustic_gate(self) -> None:
        norm, edits = normalize_transcript_text("não pode passar de dez bebês em trinta segundos de de teste")
        self.assertIn("10 MB", norm)
        self.assertIn("30 segundos", norm)
        self.assertNotIn("de de", norm)
        self.assertGreaterEqual(len(edits), 2)

        # Acoustic gate allows phonetically compatible rework ("arquiteture" -> "arquitetura")
        # and BLOCKS arbitrary LLM word invention ("casa" -> "navio")
        out_ok, _, changed = validate_rework_against_acoustic_gate("A arquiteture da casa", "A arquitetura da navio")
        self.assertTrue(changed)
        self.assertEqual(out_ok, "A arquitetura da casa")

    def test_vad_guided_speech_chunking(self) -> None:
        # 30s recording with 4 speech spans separated by pauses
        spans = [(500, 7500), (8000, 14500), (15200, 22800), (23500, 29500)]
        chunks = group_vad_spans_into_chunks(spans, total_ms=30000, target_max_ms=11000)
        self.assertGreaterEqual(len(chunks), 3)
        for s_ms, e_ms in chunks:
            self.assertGreater(e_ms, s_ms)
            self.assertLessEqual(e_ms - s_ms, 14500)
        self.assertLessEqual(chunks[0][0], 500)
        self.assertGreaterEqual(chunks[-1][1], 29500)

    def test_runs_retention_ring_buffer(self) -> None:
        import os
        import time

        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td)
            # Create 8 run directories with staggered mtimes + 1 non-run file
            (runs_dir / "keep_me.txt").write_text("ok", encoding="utf-8")
            base_t = time.time() - 100
            for i in range(8):
                d = runs_dir / f"20261206_00000{i}_abcd{i}"
                d.mkdir()
                (d / "raw_16k.wav").write_bytes(b"RIFF")
                os.utime(d, (base_t + i * 5, base_t + i * 5))
            removed = enforce_runs_retention(runs_dir, max_keep=3)
            self.assertEqual(removed, 5)
            remaining_dirs = sorted(p.name for p in runs_dir.iterdir() if p.is_dir())
            self.assertEqual(len(remaining_dirs), 3)
            self.assertEqual(remaining_dirs[-1], "20261206_000007_abcd7")
            self.assertTrue((runs_dir / "keep_me.txt").exists())

    def test_tri_architecture_consensus_vote_2v1(self) -> None:
        h_pk = TranscriptHypothesis(
            adapter_name="parakeet_tdt_0_6b_v3_ptbr_int8",
            model_id="parakeet",
            backend_device="cpu",
            text="Tem que ser bem rápido",
            words=[
                WordHypothesis(word="Tem", start_ms=0, end_ms=200, raw_prob=0.92, calibrated_confidence=0.90, source="parakeet_tdt_0_6b_v3_ptbr_int8"),
                WordHypothesis(word="que", start_ms=200, end_ms=350, raw_prob=0.92, calibrated_confidence=0.90, source="parakeet_tdt_0_6b_v3_ptbr_int8"),
                WordHypothesis(word="ser", start_ms=350, end_ms=500, raw_prob=0.92, calibrated_confidence=0.90, source="parakeet_tdt_0_6b_v3_ptbr_int8"),
                WordHypothesis(word="bem", start_ms=500, end_ms=700, raw_prob=0.92, calibrated_confidence=0.90, source="parakeet_tdt_0_6b_v3_ptbr_int8"),
                WordHypothesis(word="rápido", start_ms=700, end_ms=1100, raw_prob=0.92, calibrated_confidence=0.90, source="parakeet_tdt_0_6b_v3_ptbr_int8"),
            ],
        )
        h_wh = TranscriptHypothesis(
            adapter_name="whisper_large_v3_turbo_q8_vulkan",
            model_id="whisper",
            backend_device="vk",
            text="tem que ser bem rapidinho",
            words=[
                WordHypothesis(word="tem", start_ms=0, end_ms=200, raw_prob=0.96, calibrated_confidence=0.95, source="whisper_large_v3_turbo_q8_vulkan"),
                WordHypothesis(word="que", start_ms=200, end_ms=350, raw_prob=0.97, calibrated_confidence=0.96, source="whisper_large_v3_turbo_q8_vulkan"),
                WordHypothesis(word="ser", start_ms=350, end_ms=500, raw_prob=0.95, calibrated_confidence=0.94, source="whisper_large_v3_turbo_q8_vulkan"),
                WordHypothesis(word="bem", start_ms=500, end_ms=700, raw_prob=0.94, calibrated_confidence=0.93, source="whisper_large_v3_turbo_q8_vulkan"),
                WordHypothesis(word="rapidinho", start_ms=700, end_ms=1150, raw_prob=0.91, calibrated_confidence=0.90, source="whisper_large_v3_turbo_q8_vulkan"),
            ],
        )
        h_dw = TranscriptHypothesis(
            adapter_name="distil_whisper_large_v3_ptbr_int8",
            model_id="distil",
            backend_device="cpu",
            text="bem rapidinho",
            words=[
                WordHypothesis(word="bem", start_ms=500, end_ms=700, raw_prob=0.90, calibrated_confidence=0.89, source="distil_whisper_large_v3_ptbr_int8"),
                WordHypothesis(word="rapidinho", start_ms=700, end_ms=1150, raw_prob=0.90, calibrated_confidence=0.89, source="distil_whisper_large_v3_ptbr_int8"),
            ],
        )
        ce = ProbabilisticConsensusEngine()
        rep = ce.fuse([h_pk, h_wh])
        spans = ce.extract_divergent_spans(rep)
        self.assertEqual(len(spans), 1)
        rep2, resolved = ce.resolve_divergences_with_third_judge(rep, spans[0][0], h_dw)
        self.assertEqual(resolved, 1)
        self.assertIn("rapidinho", rep2.merged_text)
        self.assertEqual(rep2.slots[-1].rationale, "tri_arch_vote_2v1_h1")

    def test_session_capture_tracker_ema_and_hysteresis(self) -> None:
        from acoustic.capture_gate import SessionCaptureTracker

        tr = SessionCaptureTracker()
        rng = np.random.default_rng(9)
        room_hiss = (rng.standard_normal(16000 * 2).astype(np.float32)) * 0.002  # ~ -54 dBFS
        cal = tr.calibrate_room_silence(room_hiss)
        self.assertTrue(cal["calibrated"])
        self.assertLess(cal["ema_floor_dbfs"], -45.0)
        # Biometric hysteresis: 0.31 fails to OPEN a turn (<0.36), 0.72 opens, then 0.31 HOLDS (>=0.28)!
        self.assertFalse(tr.check_biometric_hysteresis(0.31))
        self.assertTrue(tr.check_biometric_hysteresis(0.72))
        self.assertTrue(tr.check_biometric_hysteresis(0.31))
        tr.end_turn()
        self.assertFalse(tr.check_biometric_hysteresis(0.31))

    def test_v5_full_ptbr_itn_and_3gram_wal_memory(self) -> None:
        # Full PT-BR ITN: currency R$, compound numbers + %, units, and canonical tech casing
        norm, edits = normalize_transcript_text(
            "custou cinquenta reais e trinta centavos com vinte e cinco por cento no github usando websocket e cento e vinte milissegundos"
        )
        self.assertIn("R$ 50,30", norm)
        self.assertIn("25%", norm)
        self.assertIn("GitHub", norm)
        self.assertIn("WebSocket", norm)
        self.assertIn("120 ms", norm)

        # 3-gram WAL cached error memory
        with tempfile.TemporaryDirectory() as td:
            mem = ValidatedErrorMemory(Path(td))
            self.assertTrue(mem.record_correction("voz run time", "Voice Runtime"))
            ws = [
                WordHypothesis(word="abrir", raw_prob=0.95, calibrated_confidence=0.95),
                WordHypothesis(word="voz", raw_prob=0.72, calibrated_confidence=0.72),
                WordHypothesis(word="run", raw_prob=0.70, calibrated_confidence=0.70),
                WordHypothesis(word="time", raw_prob=0.75, calibrated_confidence=0.75),
            ]
            out, applied = mem.apply_memory(ws)
            self.assertEqual([w.word for w in out], ["abrir", "Voice Runtime"])
            self.assertEqual(len(applied), 1)

    def test_v5_ten_vad_and_smart_turn_v3(self) -> None:
        from acoustic.turn_detector import SmartTurnV3Detector

        cfg = EngineConfig()
        vad = SileroVADEngine(cfg.models_dir / "silero_vad.onnx", ten_vad_path=cfg.ten_vad_model_path)
        self.assertTrue(vad.ten_vad_loaded)
        y, _ = sf.read(str(ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"), dtype="float32")
        ten_spans = vad.detect_ten_vad_spans(y)
        self.assertGreaterEqual(len(ten_spans), 1)

        st = SmartTurnV3Detector(cfg.smart_turn_model_path)
        self.assertTrue(st.is_available())
        pred = st.predict(y)
        self.assertTrue(pred.model_used)
        self.assertGreaterEqual(pred.probability, 0.0)
        self.assertLessEqual(pred.probability, 1.0)
        self.assertLess(pred.latency_ms, 500.0)

    def test_v6_parakeet_hotwords_and_real_ys_log_probs(self) -> None:
        from recognition.parakeet_ptbr import ParakeetTDTPTBRAdapter

        cfg = EngineConfig()
        pk = ParakeetTDTPTBRAdapter(cfg)
        self.assertTrue(pk.is_available())
        enc = pk.encode_hotword_tokens("AetherMind")
        self.assertIsNotNone(enc)
        self.assertIn("▁", enc or "")
        y, _ = sf.read(str(ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"), dtype="float32")
        hyp = pk.transcribe_pcm(y[:48000], initial_prompt="Termos: AetherMind, VoxLock", hotwords=["Parakeet"])
        self.assertGreaterEqual(len(hyp.words), 3)
        probs = [w.raw_prob for w in hyp.words]
        self.assertGreaterEqual(len(set(probs)), 2, f"Expected real dynamic ys_log_probs, got {probs}")
        self.assertIn("AetherMind", hyp.prompt_used)

    def test_v6_webrtc_aec3_10ms_and_nemotron_streaming(self) -> None:
        from acoustic.aec_loopback import WebRTCAEC3StreamSession, is_webrtc_aec3_available
        from recognition.streaming_nemotron import NemotronStreamingEngine

        self.assertTrue(is_webrtc_aec3_available())
        far, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        near = np.pad(far * 0.70, (320, 0))[: len(far)].astype(np.float32)
        sess = WebRTCAEC3StreamSession(stream_delay_ms=20)
        _, erle_db = sess.process_chunk(near, far)
        self.assertGreaterEqual(erle_db, 25.0)

        cfg = EngineConfig()
        nem = NemotronStreamingEngine(cfg)
        self.assertTrue(nem.is_available())
        ns = nem.create_session()
        y, _ = sf.read(str(ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"), dtype="float32")
        last_res = None
        for i in range(0, min(len(y), 16000 * 3), 2560):
            last_res = ns.accept_chunk(y[i : i + 2560])
        assert last_res is not None
        self.assertTrue(last_res.is_cache_aware_o_n)
        self.assertGreaterEqual(len(last_res.provisional_text), 5)
        self.assertIsNotNone(last_res.ttft_ms)
        self.assertLess(float(last_res.ttft_ms or 999.0), 350.0)

    def test_v6_diarizer_and_gpu_circuit_breaker(self) -> None:
        from acoustic.diarizer import NeuralSpeakerDiarizer
        from recognition.whisper_gpu_worker import IsolatedWhisperGPUClient

        cfg = EngineConfig()
        diar = NeuralSpeakerDiarizer(cfg.pyannote_seg_model_path, cfg.titanet_model_path)
        self.assertTrue(diar.is_available())

        gpu = IsolatedWhisperGPUClient(cfg)
        gpu.force_trip_for_test("unit_test_trip", cooldown_override_sec=999.0)
        self.assertEqual(gpu.circuit_state, "OPEN")
        self.assertFalse(gpu.gpu_healthy)
        with self.assertRaises(RuntimeError):
            gpu.transcribe_pcm(np.zeros(8000, dtype=np.float32))
        gpu.close()

    def test_v6_opus_codec_and_ogg_roundtrip(self) -> None:
        from audio.opus_codec import (
            OpusFrameDecoder,
            OpusFrameEncoder,
            decode_any_audio_bytes_to_16k,
            encode_pcm16k_to_ogg_opus,
            is_opus_available,
        )

        self.assertTrue(is_opus_available())
        y, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        y = y[:32000]

        enc = OpusFrameEncoder(sample_rate=48000, bitrate=24000, frame_ms=20)
        pkts = enc.encode_pcm16k(y) + enc.flush()
        self.assertGreater(len(pkts), 20)
        opus_bytes = sum(len(p) for p in pkts)
        comp_ratio = (len(y) * 2) / max(1, opus_bytes)
        self.assertGreaterEqual(comp_ratio, 6.0)

        dec = OpusFrameDecoder(input_sample_rate=48000)
        dec_arr = np.concatenate([dec.decode_packet(p) for p in pkts])
        self.assertGreaterEqual(len(dec_arr), int(len(y) * 0.90))

        ogg_bytes = encode_pcm16k_to_ogg_opus(y, bitrate=24000)
        ogg_decoded = decode_any_audio_bytes_to_16k(ogg_bytes)
        self.assertGreaterEqual(len(ogg_decoded), int(len(y) * 0.95))

    def test_v6_webrtc_aec3_dynamic_delay_140ms_history(self) -> None:
        from acoustic.aec_loopback import WebRTCAEC3StreamSession, is_webrtc_aec3_available

        self.assertTrue(is_webrtc_aec3_available())
        far, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        if far.ndim > 1:
            far = far.mean(axis=1)
        lag = 2240  # 140 ms @ 16 kHz
        near = np.pad(far * 0.60, (lag, 0))[: len(far)].astype(np.float32)

        sess = WebRTCAEC3StreamSession(stream_delay_ms=20)
        cleaned_chunks = []
        for i in range(0, len(near) - 2560, 2560):
            hs = max(0, i + 2560 - (2560 + 5600))
            c, _, _ = sess.process_chunk_with_history(near[i : i + 2560], far[hs : i + 2560])
            cleaned_chunks.append(c)

        cleaned = np.concatenate(cleaned_chunks)
        mic_eval = near[4800 : len(cleaned)]
        cln_eval = cleaned[4800:]
        full_erle = 20.0 * float(
            np.log10((np.sqrt(np.mean(mic_eval**2)) + 1e-7) / (np.sqrt(np.mean(cln_eval**2)) + 1e-7))
        )
        self.assertLessEqual(abs(sess.tracked_delay_ms - 140.0), 15.0)
        self.assertGreaterEqual(full_erle, 25.0)

    def test_v7_streaming_sortformer_v2_1_overlap(self) -> None:
        from acoustic.streaming_sortformer import StreamingSortformerEngine

        cfg = EngineConfig()
        eng = StreamingSortformerEngine(cfg.sortformer_model_path)
        self.assertTrue(eng.is_available())
        y_ruan, _ = sf.read(str(ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"), dtype="float32")
        if y_ruan.ndim > 1:
            y_ruan = y_ruan.mean(axis=1)
        y_ruan = y_ruan / (np.sqrt(np.mean(y_ruan**2)) + 1e-8) * 0.08
        y_smk, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        if y_smk.ndim > 1:
            y_smk = y_smk.mean(axis=1)
        y_smk = y_smk / (np.sqrt(np.mean(y_smk**2)) + 1e-8) * 0.08

        mix = np.concatenate([y_ruan[:32000], np.clip(y_ruan[32000:64000] + y_smk[:32000], -0.95, 0.95)]).astype(np.float32)
        sess = eng.create_session()
        any_overlap = False
        for i in range(0, len(mix), 8000):
            res = sess.accept_chunk(mix[i : i + 8000])
            if res.overlap_detected:
                any_overlap = True
        eng.unload()
        self.assertTrue(any_overlap, "Sortformer v2.1 failed to detect 0 dB overlapping speakers")

    def test_v7_livekit_semantic_turn_detector_ptbr(self) -> None:
        from acoustic.semantic_turn_detector import LiveKitSemanticTurnDetector

        cfg = EngineConfig()
        det = LiveKitSemanticTurnDetector(cfg.livekit_turn_model_dir, default_language="pt")
        self.assertTrue(det.is_available())
        p_done = det.predict("Qual é o horário da reunião de amanhã?", language="pt")
        p_hold = det.predict("Então eu acho que você deveria", language="pt")
        det.unload()
        self.assertTrue(p_done.complete)
        self.assertFalse(p_hold.complete)
        self.assertGreater(p_done.probability, p_hold.probability * 3.0)

    def test_v7_redimnet_dual_biometrics_and_dnsmos_aecmos(self) -> None:
        from acoustic.denoiser import NeuralAcousticModels
        from acoustic.quality_mos import NeuralAudioQualityAssessor

        cfg = EngineConfig()
        na = NeuralAcousticModels(titanet_path=cfg.titanet_model_path, redimnet_path=cfg.redimnet_model_path)
        self.assertTrue(na.is_redimnet_available())
        y_ruan, _ = sf.read(str(ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"), dtype="float32")
        if y_ruan.ndim > 1:
            y_ruan = y_ruan.mean(axis=1)
        y_smk, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        if y_smk.ndim > 1:
            y_smk = y_smk.mean(axis=1)
        e_r = na.extract_redimnet_embedding(y_ruan[:48000])
        e_f = na.extract_redimnet_embedding(y_smk[:48000])
        assert e_r is not None and e_f is not None
        self.assertLess(float(np.dot(e_r, e_f)), 0.25)

        qa = NeuralAudioQualityAssessor(cfg.dnsmos_model_path, cfg.aecmos_model_path)
        self.assertTrue(qa.is_dnsmos_available())
        self.assertTrue(qa.is_aecmos_available())
        d_clean = qa.score_dnsmos(y_smk)
        rng = np.random.default_rng(7)
        d_noisy = qa.score_dnsmos(np.clip(y_smk + 0.08 * rng.standard_normal(len(y_smk)), -0.99, 0.99).astype(np.float32))
        assert d_clean is not None and d_noisy is not None
        self.assertGreater(d_clean.bak, d_noisy.bak + 1.0)
        self.assertGreater(d_clean.ovr, d_noisy.ovr + 1.0)

        ruan_norm = y_ruan[: len(y_smk)] / (np.sqrt(np.mean(y_ruan[: len(y_smk)] ** 2)) + 1e-8) * 0.1
        near_dt = np.clip(y_smk * 0.6 + ruan_norm, -0.99, 0.99).astype(np.float32)
        amos = qa.score_aecmos(y_smk, near_dt, ruan_norm)
        qa.unload()
        assert amos is not None
        self.assertGreaterEqual(amos.echo_mos, 3.5)
        self.assertGreaterEqual(amos.deg_mos, 3.5)

    def test_v7_online_gtcrn_denoiser_session(self) -> None:
        from acoustic.denoiser import NeuralAcousticModels

        cfg = EngineConfig()
        na = NeuralAcousticModels(gtcrn_path=cfg.gtcrn_model_path)
        sess = na.create_online_gtcrn_session()
        assert sess is not None
        y_smk, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        if y_smk.ndim > 1:
            y_smk = y_smk.mean(axis=1)
        rng = np.random.default_rng(42)
        noisy = np.clip(y_smk[:25600] + 0.04 * rng.standard_normal(25600), -0.99, 0.99).astype(np.float32)
        outs = [sess.process_chunk(noisy[i : i + 2560]) for i in range(0, len(noisy), 2560)]
        cleaned = np.concatenate(outs)
        self.assertEqual(len(cleaned), len(noisy))
        # Silent tail noise RMS should drop materially after GTCRN
        self.assertLess(float(np.sqrt(np.mean(cleaned[:2560] ** 2))), float(np.sqrt(np.mean(noisy[:2560] ** 2))))

    def test_v7_opus_plc_packet_loss_concealment(self) -> None:
        from audio.opus_codec import OpusFrameDecoder, OpusFrameEncoder

        y, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        enc = OpusFrameEncoder(sample_rate=48000, bitrate=24000, frame_ms=20)
        pkts = enc.encode_pcm16k(y[:16000]) + enc.flush()
        dec = OpusFrameDecoder(input_sample_rate=48000)
        p0 = dec.decode_packet(pkts[10])
        plc1 = dec.decode_packet(b"__PLC__")
        plc2 = dec.decode_packet(b"\xff\x00corrupt")
        self.assertGreater(len(p0), 160)
        self.assertGreaterEqual(len(plc1), 160)
        self.assertGreaterEqual(len(plc2), 160)
        self.assertGreaterEqual(dec.plc_frames_generated, 2)

    def test_v7_parakeet_micro_batching_concurrent_decode_streams(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from recognition.parakeet_ptbr import ParakeetTDTPTBRAdapter

        cfg = EngineConfig()
        pk = ParakeetTDTPTBRAdapter(cfg)
        y1, _ = sf.read(str(ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"), dtype="float32")
        if y1.ndim > 1:
            y1 = y1.mean(axis=1)
        y2, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
        if y2.ndim > 1:
            y2 = y2.mean(axis=1)

        clips = [y1[:32000], y2, y1[:64000], y2[:48000]]
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(pk.transcribe_pcm, c, "pt", "", 4, 0.0, None) for c in clips]
            hyps = [f.result() for f in futs]
        batched = pk.batched_calls
        pk.close()
        self.assertEqual(len(hyps), 4)
        self.assertTrue(all(len(h.text) > 5 for h in hyps))
        self.assertGreaterEqual(batched, 2)


if __name__ == "__main__":
    unittest.main()
