"""Metacognitive Supervisor: Decides fast-accept, acoustic re-evaluation, consensus, or uncertainty."""
from __future__ import annotations

from typing import List, Tuple

from engine.config import EngineConfig
from engine.schemas import (
    AudioMetadata,
    ConsensusReport,
    NoiseEnvironment,
    SupervisorDecision,
    TranscriptHypothesis,
    WordHypothesis,
)


_PT_SHORT_FUNCTION_WORDS = {
    "a", "o", "e", "é", "de", "do", "da", "em", "um", "uma", "no", "na",
    "os", "as", "se", "que", "com", "por", "para", "pra", "mas", "ou",
    "ao", "à", "já", "lá", "me", "te", "lhe", "nos", "dos", "das", "num", "numa",
}


class MetacognitiveSupervisor:
    """Evaluates perception quality and prevents blind acceptance of corrupted or hallucinated speech."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    def needs_reprocessing(self, primary_hyp: TranscriptHypothesis, audio_meta: AudioMetadata) -> Tuple[bool, str]:
        """Decide whether Fast Path is sufficient or Deep Multi-Hypothesis Path is required."""
        if not primary_hyp.words:
            if audio_meta.speech_ratio >= 0.15:
                return True, "empty_transcript_despite_vad_speech"
            return False, "no_speech_tokens"

        if audio_meta.environment in (
            NoiseEnvironment.TV_OR_COMPETING_SPEECH,
            NoiseEnvironment.DIGITAL_ARTIFACTS,
        ):
            return True, f"adverse_environment:{audio_meta.environment.value}"

        if audio_meta.estimated_snr_db < self.config.noisy_snr_db_threshold:
            return True, f"low_snr:{audio_meta.estimated_snr_db}dB"

        mean_conf = sum(w.calibrated_confidence for w in primary_hyp.words) / len(primary_hyp.words)
        if mean_conf < self.config.fast_accept_confidence:
            # On very clean high-SNR speech (>=18 dB), avoid slow acoustic denoising/LLM loops if mean_conf >= 0.72
            if not (audio_meta.environment == NoiseEnvironment.CLEAN and audio_meta.estimated_snr_db >= 18.0 and mean_conf >= 0.72):
                return True, f"mean_conf_below_fast_threshold:{mean_conf:.3f}"

        # On crystal-clear speech (SNR >= 18 dB, env=clean), trust primary beam=2 pass without destructive denoising
        if audio_meta.environment == NoiseEnvironment.CLEAN and audio_meta.estimated_snr_db >= 18.0 and mean_conf >= 0.72:
            return False, "clean_high_snr_fast_accept"

        # Ignore benign BPE dips (~0.40-0.55) on isolated PT-BR function words when mean_conf is high
        content_weak = [
            w for w in primary_hyp.words
            if w.calibrated_confidence < self.config.reprocess_confidence_trigger
            and w.word.lower().strip(".,!?;:") not in _PT_SHORT_FUNCTION_WORDS
        ]
        if content_weak:
            worst = min(w.calibrated_confidence for w in content_weak)
            return True, f"weak_content_word:{worst:.3f}"

        severe_weak = [w for w in primary_hyp.words if w.calibrated_confidence < 0.36]
        if severe_weak:
            return True, f"severe_weak_word:{min(w.calibrated_confidence for w in severe_weak):.3f}"

        return False, "clean_high_confidence"

    def finalize_words_from_consensus(self, consensus: ConsensusReport) -> List[WordHypothesis]:
        verified: List[WordHypothesis] = []
        for s in consensus.slots:
            uncertain = s.calibrated_confidence < self.config.uncertain_word_confidence or s.uncertain
            verified.append(
                WordHypothesis(
                    word=s.chosen_word,
                    start_ms=s.start_ms,
                    end_ms=s.end_ms,
                    raw_prob=s.acoustic_support,
                    calibrated_confidence=s.calibrated_confidence,
                    uncertain=uncertain,
                    alternatives=s.candidates,
                    source=s.rationale,
                )
            )
        return verified
