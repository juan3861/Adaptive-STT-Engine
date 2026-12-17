"""Standardized abstract interface for pluggable STT backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from engine.schemas import TranscriptHypothesis


class STTAdapter(ABC):
    """Decouples the Adaptive STT Engine from any specific ASR implementation."""

    name: str = "base_stt"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if model weights and runtime binary/library are ready."""

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        duration_sec: float,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 1,
        temperature: float = 0.0,
    ) -> TranscriptHypothesis:
        """Transcribe a 16kHz mono WAV file and return token/word probabilities."""

    def close(self) -> None:
        """Release resident servers or GPU buffers if held."""
        return None
