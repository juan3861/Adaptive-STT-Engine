"""On-demand Secondary Orthogonal STT Adapter for Multi-Hypothesis Consensus (v2.0).

Uses NVIDIA NeMo FastConformer Hybrid Large PT-BR INT8 (sherpa-onnx) as the primary
orthogonal verifier (independent model architecture from OpenAI Whisper!), with automatic
fallback to Whisper resident/CLI alt-pass if FastConformer weights are absent.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from engine.config import EngineConfig
from engine.schemas import TranscriptHypothesis
from recognition.base import STTAdapter
from recognition.sherpa_adapter import SherpaFastConformerAdapter
from recognition.whisper_vulkan import WhisperVulkanAdapter


class SecondaryVerificationAdapter(STTAdapter):
    """Invoked ONLY when the Metacognitive Supervisor detects low confidence, divergence, or noise."""

    name = "secondary_orthogonal_verifier"

    def __init__(self, config: EngineConfig, primary_adapter: Optional[WhisperVulkanAdapter] = None) -> None:
        self.config = config
        self._primary = primary_adapter or WhisperVulkanAdapter(config, use_resident_server=False)
        self._fastconformer = SherpaFastConformerAdapter(config)

    def is_available(self) -> bool:
        return self._fastconformer.is_available() or self._primary.is_available()

    def transcribe(
        self,
        audio_path: Path,
        duration_sec: float,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 5,
        temperature: float = 0.0,
    ) -> TranscriptHypothesis:
        # 1. Preferred Industrial Path: True Orthogonal Architecture (FastConformer CTC PT-BR INT8)
        if self.config.prefer_orthogonal_secondary and self._fastconformer.is_available():
            return self._fastconformer.transcribe(
                audio_path=audio_path,
                duration_sec=duration_sec,
                language=language,
                initial_prompt=initial_prompt,
            )

        # 2. Fallback: Resident Whisper Alt-Pass or CLI DeepBeam
        t0 = time.perf_counter()
        if self._primary._is_server_alive():
            hyp = self._primary._transcribe_via_server(
                audio_path=audio_path,
                duration_sec=duration_sec,
                language=language,
                initial_prompt=initial_prompt,
                temperature=max(0.12, temperature),
            )
            hyp.adapter_name = self.name
            hyp.backend_device = f"{hyp.backend_device} [Denoised+AltPass]"
        else:
            hyp = self._primary.transcribe_cli(
                audio_path=audio_path,
                duration_sec=duration_sec,
                language=language,
                initial_prompt=initial_prompt,
                beam_size=max(3, beam_size),
                temperature=temperature,
            )
            hyp.adapter_name = self.name
            hyp.backend_device = f"{hyp.backend_device} [DeepBeam]"

        for w in hyp.words:
            w.source = self.name
        if hyp.latency_ms <= 0:
            hyp.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hyp
