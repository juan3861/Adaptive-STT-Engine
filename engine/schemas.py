"""Canonical Pydantic data contracts for the Adaptive STT Engine v2.0 (AGI Auditory Cortex)."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class NoiseEnvironment(str, Enum):
    CLEAN = "clean"
    FAN_STATIONARY = "fan_stationary"
    TV_OR_COMPETING_SPEECH = "tv_or_competing_speech"
    MUSIC_OR_COMPLEX = "music_or_complex"
    DIGITAL_ARTIFACTS = "digital_artifacts"
    SILENCE = "silence"


class DistanceZoneLabel(str, Enum):
    CLOSE_0_5M = "close_0_5m"
    NEAR_1_0M = "near_1_0m"
    FAR_3_0M = "far_3_0m"
    OUT_OF_RANGE = "out_of_range"


class SupervisorDecision(str, Enum):
    ACCEPT_FAST = "accept_fast"
    REPROCESS_ACOUSTIC = "reprocess_acoustic"
    CONSENSUS_MERGED = "consensus_merged"
    ARBITRATED_LLM = "arbitrated_llm"
    MARK_UNCERTAIN = "mark_uncertain"
    REJECT_NON_SPEECH = "reject_non_speech"
    OUT_OF_ZONE_FILTERED = "out_of_zone_filtered"


class AcousticZoneReport(BaseModel):
    estimated_distance_m: float = 0.8
    zone: DistanceZoneLabel = DistanceZoneLabel.NEAR_1_0M
    drr_db: float = 12.0
    speech_rms_dbfs: float = -20.0
    max_configured_range_m: float = 3.0
    out_of_zone: bool = False


class SoundEvent(BaseModel):
    category: str
    raw_label: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    start_ms: int = 0
    end_ms: int = 0


class AudioMetadata(BaseModel):
    segment_id: str
    raw_audio_path: str
    derived_audio_path: Optional[str] = None
    sha256_raw: str
    sample_rate: int = 16000
    channels: int = 1
    duration_sec: float
    rms_dbfs: float
    peak_dbfs: float
    estimated_snr_db: float
    speech_ratio: float = 1.0
    environment: NoiseEnvironment = NoiseEnvironment.CLEAN
    competing_speaker_detected: bool = False
    target_voice_similarity: Optional[float] = None
    neural_speaker_similarity: Optional[float] = None
    redimnet_speaker_similarity: Optional[float] = None
    dnsmos_sig: Optional[float] = None
    dnsmos_bak: Optional[float] = None
    dnsmos_ovr: Optional[float] = None
    aecmos_echo: Optional[float] = None
    aecmos_deg: Optional[float] = None
    aec_applied: bool = False
    aec_echo_reduction_db: float = 0.0
    acoustic_zone: AcousticZoneReport = Field(default_factory=AcousticZoneReport)
    sound_events: List[SoundEvent] = Field(default_factory=list)
    speech_spans_ms: List[Tuple[int, int]] = Field(default_factory=list)


class WordHypothesis(BaseModel):
    word: str
    start_ms: int = 0
    end_ms: int = 0
    raw_prob: float = Field(default=1.0, ge=0.0, le=1.0)
    calibrated_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    uncertain: bool = False
    lexical_anomaly: bool = False
    speaker: Optional[str] = None
    alternatives: List[Dict[str, Any]] = Field(default_factory=list)
    source: str = "primary"


class TranscriptHypothesis(BaseModel):
    adapter_name: str
    model_id: str
    backend_device: str
    text: str
    words: List[WordHypothesis] = Field(default_factory=list)
    mean_raw_prob: float = 0.0
    dyn_ctx_used: int = 0
    latency_ms: float = 0.0
    rtf: float = 0.0
    prompt_used: str = ""
    fallback_used: bool = False


class ConsensusSlot(BaseModel):
    position: int
    chosen_word: str
    start_ms: int = 0
    end_ms: int = 0
    acoustic_support: float = 1.0
    calibrated_confidence: float = 1.0
    uncertain: bool = False
    lexical_anomaly: bool = False
    candidates: List[Dict[str, Any]] = Field(default_factory=list)
    rationale: str = "unanimous"


class ConsensusReport(BaseModel):
    merged_text: str
    slots: List[ConsensusSlot] = Field(default_factory=list)
    overall_confidence: float = 1.0
    divergence_ratio: float = 0.0
    has_low_confidence_spans: bool = False


class VerifiedTranscriptResult(BaseModel):
    segment_id: str
    text: str
    verified_words: List[WordHypothesis] = Field(default_factory=list)
    overall_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    uncertain_words: List[str] = Field(default_factory=list)
    lexical_anomalies: List[str] = Field(default_factory=list)
    sound_events: List[SoundEvent] = Field(default_factory=list)
    acoustic_zone: AcousticZoneReport = Field(default_factory=AcousticZoneReport)
    out_of_zone: bool = False
    decision_path: List[SupervisorDecision] = Field(default_factory=list)
    final_decision: SupervisorDecision = SupervisorDecision.ACCEPT_FAST
    audio_metadata: AudioMetadata
    hypotheses: List[TranscriptHypothesis] = Field(default_factory=list)
    consensus: Optional[ConsensusReport] = None
    arbiter_invoked: bool = False
    arbiter_notes: str = ""
    rework_applied: bool = False
    rework_edits: List[Dict[str, str]] = Field(default_factory=list)
    context_terms_injected: List[str] = Field(default_factory=list)
    vocabulary_corrections: List[Dict[str, str]] = Field(default_factory=list)
    speaker_turns: List[Dict[str, Any]] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    total_rtf: float = 0.0
