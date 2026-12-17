"""Reproducible A/B Benchmark Suite: Raw Whisper Vulkan vs. Adaptive STT Engine (MSRE/AMSR).

Evaluates WER, CER, False Insertions, Confidence, Latency, and RTF across 5 acoustic conditions:
1. Clean Speech PT-BR
2. Stationary Fan Noise (SNR ~7 dB)
3. Background TV / Competing Speech
4. Digital Glitches / Clipping Artifacts
5. Pure Background Noise / Silence (Hallucination & False-Insertion Test)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.signal as signal
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.config import EngineConfig
from engine.orchestrator import AdaptiveSTTEngine
from intelligence.confidence import strip_accents
from recognition.whisper_vulkan import WhisperVulkanAdapter


def _edit_distance(seq1: List[str], seq2: List[str]) -> Tuple[int, int, int, int]:
    """Return (distance, substitutions, deletions, insertions) transforming ref (seq1) -> hyp (seq2)."""
    n, m = len(seq1), len(seq2)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                dele = dp[i - 1][j]
                ins = dp[i][j - 1]
                c_sub = (sub[0] + 1, sub[1] + 1, sub[2], sub[3])
                c_del = (dele[0] + 1, dele[1], dele[2] + 1, dele[3])
                c_ins = (ins[0] + 1, ins[1], ins[2], ins[3] + 1)
                dp[i][j] = min([c_sub, c_del, c_ins], key=lambda x: x[0])
    return dp[n][m]


def compute_wer_cer(reference: str, hypothesis: str) -> Dict[str, float | int]:
    def norm(s: str) -> str:
        cleaned = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in strip_accents(s.lower()))
        return " ".join(cleaned.split())

    ref_norm = norm(reference)
    hyp_norm = norm(hypothesis)

    ref_words = ref_norm.split() if ref_norm else []
    hyp_words = hyp_norm.split() if hyp_norm else []

    if not ref_words:
        # Silence / Non-speech test: every output word is a false insertion!
        return {
            "wer": float(len(hyp_words)) if hyp_words else 0.0,
            "cer": float(len(hyp_norm)) if hyp_norm else 0.0,
            "false_insertions": len(hyp_words),
            "word_errors": len(hyp_words),
            "ref_word_count": 0,
        }

    dist, subs, dels, ins = _edit_distance(ref_words, hyp_words)
    wer = dist / float(len(ref_words))

    c_dist, _, _, _ = _edit_distance(list(ref_norm), list(hyp_norm))
    cer = c_dist / float(max(1, len(ref_norm)))
    return {
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "false_insertions": ins,
        "word_errors": dist,
        "ref_word_count": len(ref_words),
    }


def build_benchmark_scenarios(samples_dir: Path) -> List[Dict[str, object]]:
    """Generate deterministic acoustic stress scenarios from the real PT-BR voice recording."""
    clean_wav = samples_dir / "smoke_ptbr.wav"
    if not clean_wav.exists():
        raise FileNotFoundError(f"Base PT-BR sample missing: {clean_wav}")

    base, sr = sf.read(str(clean_wav), dtype="float32")
    if base.ndim > 1:
        base = base.mean(axis=1)
    rng = np.random.default_rng(20261204)

    ground_truth = "Olá, eu sou o AetherMind. Estou falando em português do Brasil."

    # Scenario 2: Fan Noise (Colored low/mid stationary noise at ~7dB SNR)
    white = rng.standard_normal(len(base)).astype(np.float32)
    b, a = signal.butter(2, [90.0 / 8000.0, 950.0 / 8000.0], btype="bandpass")
    fan = signal.lfilter(b, a, white).astype(np.float32)
    sig_rms = float(np.sqrt(np.mean(base**2) + 1e-9))
    fan = fan / (float(np.sqrt(np.mean(fan**2))) + 1e-9) * (sig_rms * 0.42)
    fan_wav = samples_dir / "bench_fan_noise.wav"
    sf.write(str(fan_wav), np.clip(base + fan, -0.99, 0.99), sr, subtype="PCM_16")

    # Scenario 3: Background TV / Competing distant speech (time-shifted pitch-warped chatter at -14dB)
    secondary_src = Path(r"F:\AetherMind_Apotheosis_Final\.proof\voice_test_longa.wav")
    if secondary_src.exists():
        tv_raw, tv_sr = sf.read(str(secondary_src), dtype="float32")
        if tv_raw.ndim > 1:
            tv_raw = tv_raw.mean(axis=1)
        if tv_sr != sr:
            gcd = int(np.gcd(tv_sr, sr))
            tv_raw = signal.resample_poly(tv_raw, sr // gcd, tv_sr // gcd).astype(np.float32)
        if len(tv_raw) < len(base):
            tv_raw = np.tile(tv_raw, int(np.ceil(len(base) / len(tv_raw))))
        tv_seg = tv_raw[: len(base)]
    else:
        tv_seg = np.roll(base[::-1], 4000)
    # Band-limit TV like a small speaker (350..3200 Hz) and attenuate
    sos_tv = signal.butter(3, [350.0 / 8000.0, 3200.0 / 8000.0], btype="bandpass", output="sos")
    tv_seg = signal.sosfiltfilt(sos_tv, tv_seg).astype(np.float32)
    tv_seg = tv_seg / (float(np.sqrt(np.mean(tv_seg**2))) + 1e-9) * (sig_rms * 0.19)
    tv_wav = samples_dir / "bench_tv_background.wav"
    sf.write(str(tv_wav), np.clip(base + tv_seg, -0.99, 0.99), sr, subtype="PCM_16")

    # Scenario 4: Digital Glitches / Packet Clicks
    glitch = base.copy()
    click_idx = rng.choice(len(glitch), size=max(12, len(glitch) // 900), replace=False)
    glitch[click_idx] = rng.choice([-0.998, 0.998], size=len(click_idx)).astype(np.float32)
    glitch_wav = samples_dir / "bench_digital_glitch.wav"
    sf.write(str(glitch_wav), glitch, sr, subtype="PCM_16")

    # Scenario 5: Non-speech very faint ambient hum (3.0s) -> Hallucination / False-Insertion stress
    hum_len = sr * 3
    t = np.arange(hum_len, dtype=np.float32) / sr
    hum = (0.0004 * np.sin(2 * np.pi * 60.0 * t) + 0.0002 * rng.standard_normal(hum_len)).astype(np.float32)
    silence_wav = samples_dir / "bench_ambient_silence.wav"
    sf.write(str(silence_wav), hum, sr, subtype="PCM_16")

    return [
        {"id": "clean_ptbr", "label": "Voz Limpa PT-BR", "wav": clean_wav, "reference": ground_truth},
        {"id": "fan_noise", "label": "Ventilador ao Fundo", "wav": fan_wav, "reference": ground_truth},
        {"id": "tv_competing", "label": "Televisão / Voz Secundária", "wav": tv_wav, "reference": ground_truth},
        {"id": "digital_glitch", "label": "Ruído / Cliques Digitais", "wav": glitch_wav, "reference": ground_truth},
        {"id": "ambient_silence", "label": "Ambiente Sem Fala (Anti-Alucinação)", "wav": silence_wav, "reference": ""},
    ]


def run_ab_benchmark() -> Dict[str, object]:
    cfg = EngineConfig()
    samples_dir = cfg.project_root / "audio_samples"
    scenarios = build_benchmark_scenarios(samples_dir)

    # Use resident Radeon RX 580 Vulkan server so RTF reflects real runtime (no cold load!)
    engine = AdaptiveSTTEngine(config=cfg, use_resident_whisper=True)
    raw_whisper = engine.primary_stt
    raw_whisper.ensure_resident_server()

    results: List[Dict[str, object]] = []
    try:
        for sc in scenarios:
            wav_path = Path(str(sc["wav"]))
            ref = str(sc["reference"])
            info = sf.info(str(wav_path))
            dur = float(info.duration)

            # A: Baseline Raw Whisper Large-v3-Turbo Q8 (no prompt, no VAD gate, no consensus, no memory)
            raw_hyp = raw_whisper.transcribe(
                audio_path=wav_path,
                duration_sec=dur,
                language="pt",
                initial_prompt="",
                beam_size=1,
                temperature=0.0,
            )
            raw_metrics = compute_wer_cer(ref, raw_hyp.text)

            # B: Adaptive STT Engine (MSRE/AMSR)
            ver_res = engine.transcribe_file(wav_path)
            ada_metrics = compute_wer_cer(ref, ver_res.text)

            results.append(
                {
                    "scenario_id": sc["id"],
                    "scenario_label": sc["label"],
                    "duration_sec": round(dur, 3),
                    "reference": ref,
                    "detected_environment": ver_res.audio_metadata.environment.value,
                    "estimated_snr_db": ver_res.audio_metadata.estimated_snr_db,
                    "raw_whisper": {
                        "text": raw_hyp.text,
                        "wer": raw_metrics["wer"],
                        "cer": raw_metrics["cer"],
                        "false_insertions": raw_metrics["false_insertions"],
                        "latency_ms": raw_hyp.latency_ms,
                        "rtf": raw_hyp.rtf,
                    },
                    "adaptive_stt": {
                        "text": ver_res.text,
                        "wer": ada_metrics["wer"],
                        "cer": ada_metrics["cer"],
                        "false_insertions": ada_metrics["false_insertions"],
                        "overall_confidence": ver_res.overall_confidence,
                        "decision": ver_res.final_decision.value,
                        "latency_ms": ver_res.total_latency_ms,
                        "rtf": ver_res.total_rtf,
                    },
                }
            )
    finally:
        engine.close()

    speech_cases = [r for r in results if r["reference"]]
    raw_mean_wer = round(sum(float(r["raw_whisper"]["wer"]) for r in speech_cases) / len(speech_cases), 4)
    ada_mean_wer = round(sum(float(r["adaptive_stt"]["wer"]) for r in speech_cases) / len(speech_cases), 4)
    raw_false_ins = sum(int(r["raw_whisper"]["false_insertions"]) for r in results)
    ada_false_ins = sum(int(r["adaptive_stt"]["false_insertions"]) for r in results)

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hardware": "Radeon RX 580 Series (Vulkan0) + Intel Xeon E5-2697 v3 (AVX2)",
        "model": cfg.whisper_model_path.name,
        "summary": {
            "raw_mean_wer": raw_mean_wer,
            "adaptive_mean_wer": ada_mean_wer,
            "wer_relative_reduction_pct": round((1.0 - ada_mean_wer / max(1e-6, raw_mean_wer)) * 100.0, 2)
            if raw_mean_wer > 0
            else 0.0,
            "raw_total_false_insertions": raw_false_ins,
            "adaptive_total_false_insertions": ada_false_ins,
        },
        "scenarios": results,
    }

    out_json = cfg.project_root / "benchmarks" / "latest_ab_benchmark.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Benchmark Empírico A/B — ADAPTIVE STT ENGINE vs. Whisper Puro",
        "",
        f"- **Hardware:** `{summary['hardware']}`",
        f"- **Modelo Base:** `{summary['model']}`",
        f"- **WER Médio (Fala):** `{raw_mean_wer * 100:.2f}%` (Whisper Puro) → **`{ada_mean_wer * 100:.2f}%`** (Adaptive STT Engine)",
        f"- **Redução Relativa de WER:** **`{summary['summary']['wer_relative_reduction_pct']}%`**",
        f"- **Falsas Inserções Totais:** `{raw_false_ins}` → **`{ada_false_ins}`**",
        "",
        "| Cenário | Ambiente Detectado | SNR (dB) | WER Whisper Puro | WER Adaptive STT | RTF Whisper | RTF Adaptive | Decisão Supervisor |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        rw = r["raw_whisper"]
        ad = r["adaptive_stt"]
        md_lines.append(
            f"| {r['scenario_label']} | `{r['detected_environment']}` | {r['estimated_snr_db']} | "
            f"{rw['wer']*100:.2f}% | **{ad['wer']*100:.2f}%** | {rw['rtf']} | {ad['rtf']} | `{ad['decision']}` |"
        )
    out_md = cfg.project_root / "benchmarks" / "BENCHMARK_REPORT.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    rep = run_ab_benchmark()
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
