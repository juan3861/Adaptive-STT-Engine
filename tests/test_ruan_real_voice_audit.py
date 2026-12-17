"""Strict Empirical Audit on Mestre Ruan's Real Voice Corpus & Target Speaker Isolation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.signal as signal
import soundfile as sf

ROOT = Path(r"F:\ADAPTIVE_STT_ENGINE")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acoustic.denoiser import extract_voice_signature
from acoustic.vad import SileroVADEngine
from benchmarks.suite import compute_wer_cer
from engine.config import EngineConfig
from engine.orchestrator import AdaptiveSTTEngine


def main() -> int:
    cfg = EngineConfig()
    profile_json = cfg.learning_dir / "ruan_voice_profile.json"
    sig_npy = cfg.learning_dir / "target_voice_signature.npy"

    assert profile_json.exists(), "ruan_voice_profile.json ausente!"
    assert sig_npy.exists(), "target_voice_signature.npy ausente!"

    profile = json.loads(profile_json.read_text(encoding="utf-8"))
    ruan_centroid = np.load(str(sig_npy))
    assert ruan_centroid.shape == (48,), f"Shape inesperado: {ruan_centroid.shape}"
    assert profile["files_enrolled"] >= 5, f"Esperava >=5 gravações cadastradas, obteve {profile['files_enrolled']}"
    assert profile["intra_speaker_cosine_mean"] >= 0.70, f"Consistência intra-locutor baixa: {profile['intra_speaker_cosine_mean']}"

    # Verify speaker discrimination against synthetic/other voice (smoke_ptbr.wav TTS voice)
    vad = SileroVADEngine(cfg.models_dir / "silero_vad.onnx")
    other_samples, _ = sf.read(str(ROOT / "audio_samples" / "smoke_ptbr.wav"), dtype="float32")
    _, other_probs = vad.detect_speech_spans(other_samples)
    other_sig = extract_voice_signature(other_samples, other_probs)
    inter_sim = round(float(np.dot(ruan_centroid, other_sig)), 4)
    print(f"[VOICEPRINT] Intra-Ruan Cosine={profile['intra_speaker_cosine_mean']} vs Outra-Voz Cosine={inter_sim}")
    assert profile["intra_speaker_cosine_mean"] > inter_sim, "Voiceprint não discriminou Mestre Ruan de outra voz!"

    # Transcribe Mestre Ruan's real 30.56s voice recording end-to-end on Radeon RX 580 Vulkan!
    ruan_30s = Path(r"D:\Minha voz para usar nos modelos de treinamento\minha voz 30 segundos menos de 10 mb.wav")
    assert ruan_30s.exists(), "Arquivo de 30s da voz do Mestre Ruan não encontrado"

    engine = AdaptiveSTTEngine(config=cfg, use_resident_whisper=True)
    try:
        res_full = engine.transcribe_file(ruan_30s, extra_vocabulary=["10 MB", "30 segundos"])
        print(f"[RUAN 30s TRANSCRIPT]: {res_full.text}")
        print(f"[RUAN 30s META]: SNR={res_full.audio_metadata.estimated_snr_db}dB | Conf={res_full.overall_confidence} | RTF={res_full.total_rtf}")
        assert len(res_full.text) > 80, "Transcrição de 30s curta demais!"
        assert "voz" in res_full.text.lower() and "30" in res_full.text.lower(), "Palavras-chave da gravação ausentes!"

        # Combat Test: First 11.5s of Mestre Ruan's real voice mixed with a competing speaker in the background/tail!
        raw_ruan, sr = sf.read(str(ruan_30s), frames=int(11.5 * 48000), dtype="float32")
        if raw_ruan.ndim > 1:
            raw_ruan = raw_ruan.mean(axis=1)
        ruan_16k = signal.resample_poly(raw_ruan, 1, 3).astype(np.float32)

        # Inject competing background TV talk ("Olá eu sou o AetherMind estou falando em português...") during a 3s tail + background
        tv_talk = other_samples.copy()
        rms_ruan = float(np.sqrt(np.mean(ruan_16k**2) + 1e-9))
        tv_scaled = tv_talk / (float(np.sqrt(np.mean(tv_talk**2))) + 1e-9) * (rms_ruan * 0.22)
        mixed = np.concatenate([ruan_16k, tv_scaled])
        # Also add mild TV murmur under Ruan's speech
        pad_tv = np.tile(tv_scaled * 0.55, int(np.ceil(len(mixed) / len(tv_scaled))))[: len(mixed)]
        combat_mix = np.clip(mixed + pad_tv, -0.99, 0.99).astype(np.float32)

        combat_wav = ROOT / "audio_samples" / "ruan_vs_tv_combat.wav"
        sf.write(str(combat_wav), combat_mix, 16000, subtype="PCM_16")

        # Raw Whisper vs Adaptive STT Engine (with Mestre Ruan's enrolled voiceprint!)
        raw_combat = engine.primary_stt.transcribe(combat_wav, duration_sec=len(combat_mix) / 16000.0, language="pt")
        ada_combat = engine.transcribe_file(combat_wav, force_deep=True)

        ref_11s = "Gravando a minha voz pra ver se dá mais ou menos aproximadamente uns 30 segundos. Esses 30 segundos tem que ser bem rapidinho porque"
        m_raw = compute_wer_cer(ref_11s, raw_combat.text)
        m_ada = compute_wer_cer(ref_11s, ada_combat.text)
        assert "português do brasil" not in ada_combat.text.lower(), (
            f"FALHA DE ISOLAMENTO: Voz da TV vazou na transcrição do Mestre Ruan: {ada_combat.text}"
        )
        assert m_ada["false_insertions"] <= 1, (
            f"Adaptive STT inseriu palavras indevidas além da borda inicial: {m_ada['false_insertions']} ({ada_combat.text})"
        )

        report = {
            "voice_profile": profile,
            "inter_speaker_cosine_vs_tts": inter_sim,
            "ruan_30s_transcription": {
                "text": res_full.text,
                "duration_sec": res_full.audio_metadata.duration_sec,
                "estimated_snr_db": res_full.audio_metadata.estimated_snr_db,
                "environment": res_full.audio_metadata.environment.value,
                "overall_confidence": res_full.overall_confidence,
                "uncertain_words": res_full.uncertain_words,
                "latency_ms": res_full.total_latency_ms,
                "rtf": res_full.total_rtf,
            },
            "combat_ruan_vs_tv": {
                "reference": ref_11s,
                "raw_whisper_text": raw_combat.text,
                "raw_whisper_wer": m_raw["wer"],
                "raw_whisper_false_insertions": m_raw["false_insertions"],
                "adaptive_stt_text": ada_combat.text,
                "adaptive_stt_wer": m_ada["wer"],
                "adaptive_stt_false_insertions": m_ada["false_insertions"],
                "target_voice_similarity": ada_combat.audio_metadata.target_voice_similarity,
            },
        }
        out_rep = ROOT / "benchmarks" / "ruan_real_voice_report.json"
        out_rep.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[COMBAT RESULT]:", json.dumps(report["combat_ruan_vs_tv"], ensure_ascii=False, indent=2))
    finally:
        engine.close()

    # Clean up temporary run artifacts older than latest 8 runs to respect F:\ disk space
    runs = sorted(cfg.runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    import shutil
    for old_run in runs[8:]:
        if old_run.is_dir():
            shutil.rmtree(old_run, ignore_errors=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
