"""Hardware profiles, paths, and metacognitive thresholds for Adaptive STT Engine v2.0."""
from __future__ import annotations

import math
from pathlib import Path
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(r"F:\ADAPTIVE_STT_ENGINE")
DEFAULT_WHISPER_BIN_DIR = PROJECT_ROOT / "bin"
DEFAULT_WHISPER_CLI = DEFAULT_WHISPER_BIN_DIR / "whisper-cli.exe"
DEFAULT_WHISPER_SERVER = DEFAULT_WHISPER_BIN_DIR / "whisper-server.exe"
DEFAULT_WHISPER_MODEL = Path(r"F:\data\models\ggml-large-v3-turbo-q8_0.bin")

DEFAULT_LLAMA_SERVER = Path(r"F:\AetherMind_LLM\bin\llama-server.exe")
_QWEN3_1_7B_PATH = Path(r"C:\VoiceRuntime_Models\llm\Qwen3-1.7B-Q4_K_M.gguf")
DEFAULT_ARBITER_MODEL = (
    _QWEN3_1_7B_PATH if _QWEN3_1_7B_PATH.exists() else Path(r"F:\AetherMind_LLM\models\Qwen3-0.6B-Q8_0.gguf")
)


def compute_dynamic_audio_ctx(duration_sec: float, min_ctx: int = 512, max_ctx: int = 1408) -> int:
    """Compute safe DynCtx (-ac) with >=512 floor and +3.5s padding to prevent Large-v3-Turbo loops."""
    if duration_sec <= 0 or duration_sec >= 22.0:
        return 0
    effective_sec = min(28.0, duration_sec + 3.5)
    raw_frames = int(math.ceil(effective_sec * 50.0))
    aligned = int(math.ceil(raw_frames / 64.0) * 64)
    if aligned >= max_ctx:
        return 0
    return max(min_ctx, aligned)


class EngineConfig(BaseModel):
    """Runtime configuration for the Adaptive STT Engine v2.0 (Industrial & AGI Auditory Cortex)."""

    project_root: Path = Field(default=PROJECT_ROOT)
    runs_dir: Path = Field(default=PROJECT_ROOT / "runs")
    models_dir: Path = Field(default=PROJECT_ROOT / "models")
    learning_dir: Path = Field(default=PROJECT_ROOT / "learning_store")

    # Sovereign Primary STT (v6.0): NVIDIA Parakeet TDT 0.6B v3 PT-BR INT8 (Xeon AVX2 + Hotwords + ys_log_probs)
    parakeet_ptbr_dir: Path = Field(default=Path(r"C:\VoiceRuntime_Models\stt\parakeet-tdt-0.6b-v3-ptBR-int8"))
    use_parakeet_primary: bool = Field(default=True, description="Use Parakeet TDT 0.6B v3 PT-BR as Sovereign Primary")
    default_hotwords_file: Path = Field(default=Path(r"C:\VoiceRuntime_Models\stt\hotwords_ptbr.txt"))
    hotword_boost_score: float = Field(default=2.8, description="Modified beam search boost score for domain keyterms")

    # True Cache-Aware Streaming O(N) Engine (v6.0): NVIDIA Nemotron 3.5 ASR Streaming 0.6B 160ms INT8
    nemotron_streaming_dir: Path = Field(
        default=Path(r"C:\VoiceRuntime_Models\stt\sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11")
    )
    use_gpu_process_isolation: bool = Field(default=True, description="Isolate bin/whisper.dll Vulkan in a dedicated worker process with Circuit Breaker")
    gpu_circuit_cooldown_sec: float = Field(default=90.0, description="Seconds before self-healing probe re-tests RX 580 Vulkan")

    # 3rd Surgical PT-BR Specialist Judge (v4.0, Lazy): Distil-Whisper Large-v3 PT-BR INT8
    distil_whisper_ptbr_dir: Path = Field(default=Path(r"C:\VoiceRuntime_Models\stt\distil-whisper-large-v3-ptbr-sherpa"))
    inference_mode: str = Field(default="superhuman_dual", description="'superhuman_dual' (CPU+GPU parallel) or 'ultra_fast' (Parakeet solo)")
    enable_third_judge_tiebreak: bool = Field(default=True, description="Invoke lazy Distil-Whisper PT-BR ONLY on divergent words")

    # Orthogonal GPU STT: Whisper Large-v3-Turbo Q8 Radeon RX 580 Vulkan
    whisper_cli_path: Path = Field(default=DEFAULT_WHISPER_CLI)
    whisper_server_path: Path = Field(default=DEFAULT_WHISPER_SERVER)
    whisper_model_path: Path = Field(default=DEFAULT_WHISPER_MODEL)
    use_native_dll: bool = Field(default=True, description="Use zero-copy ctypes whisper.dll Vulkan + DynCtx")
    whisper_server_host: str = Field(default="127.0.0.1")
    whisper_server_port: int = Field(default=18090)
    use_vulkan_gpu: bool = Field(default=True)
    gpu_device_id: int = Field(default=0)
    disable_flash_attn: bool = Field(default=True, description="Polaris RX 580 requires -nfa on Vulkan")
    cpu_threads: int = Field(default=8, description="Optimized for Xeon E5-2697 v3")
    enable_dyn_ctx: bool = Field(default=True, description="Safe DynCtx >=512 (+3.5s pad) cuts RX 580 Pass 2 latency with auto full-ctx anti-loop guard")
    enable_parakeet_micro_batching: bool = Field(default=True, description="Batch concurrent Parakeet streams via C++ decode_streams")
    enable_dnsmos_gating: bool = Field(default=True, description="Use Microsoft DNSMOS P.835 (SIG/BAK/OVR) for intelligent pre-clean gating")
    enable_dual_biometrics: bool = Field(default=True, description="Fuse TitaNet 192-D + ReDimNet-B2 192-D for dual-architecture speaker lock")
    language: str = Field(default="pt")

    # Secondary Orthogonal STT: NVIDIA NeMo FastConformer Hybrid Large PT-BR INT8 (sherpa-onnx)
    fastconformer_dir: Path = Field(default=PROJECT_ROOT / "models" / "fastconformer_pt_int8")
    prefer_orthogonal_secondary: bool = Field(default=True)

    # Neural Acoustic Models (ONNX — v7.0 Absolute Industrial Ceiling)
    ten_vad_model_path: Path = Field(default=PROJECT_ROOT / "models" / "ten-vad.onnx")
    smart_turn_model_path: Path = Field(default=PROJECT_ROOT / "models" / "smart-turn-v3.2-cpu.onnx")
    livekit_turn_model_dir: Path = Field(default=Path(r"C:\VoiceRuntime_Models\eot\livekit_turn_detector"))
    titanet_model_path: Path = Field(default=PROJECT_ROOT / "models" / "nemo_en_titanet_small.onnx")
    redimnet_model_path: Path = Field(default=Path(r"C:\VoiceRuntime_Models\sie\redimnet_b2_vox2.onnx"))
    sortformer_model_path: Path = Field(default=Path(r"C:\VoiceRuntime_Models\sie\diar_streaming_sortformer_4spk-v2.1.onnx"))
    dnsmos_model_path: Path = Field(default=Path(r"C:\VoiceRuntime_Models\mos\sig_bak_ovr.onnx"))
    aecmos_model_path: Path = Field(default=Path(r"C:\VoiceRuntime_Models\mos\aecmos_1668423760.onnx"))
    gtcrn_model_path: Path = Field(default=PROJECT_ROOT / "models" / "gtcrn_simple.onnx")
    dpdfnet4_model_path: Path = Field(default=Path(r"C:\VoiceRuntime_Models\denoiser\dpdfnet4.onnx"))
    dpdfnet_model_path: Path = Field(default=PROJECT_ROOT / "models" / "dpdfnet2.onnx")
    pyannote_seg_model_path: Path = Field(default=Path(r"C:\VoiceRuntime_Models\sie\pyannote_seg3\model.int8.onnx"))
    voxlock_dir: Path = Field(default=PROJECT_ROOT / "models" / "sherpa-onnx-voxlock-int8")
    voxlock_voice_sample: Path = Field(default=PROJECT_ROOT / "learning_store" / "ruan_voxlock_enroll_16k.wav")
    audio_tagging_dir: Path = Field(
        default=PROJECT_ROOT / "models" / "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"
    )

    # Linguistic Arbiter (Qwen3-0.6B-Q8_0 via llama-server)
    llama_server_path: Path = Field(default=DEFAULT_LLAMA_SERVER)
    arbiter_model_path: Path = Field(default=DEFAULT_ARBITER_MODEL)
    arbiter_host: str = Field(default="127.0.0.1")
    arbiter_port: int = Field(default=18091)
    enable_llm_arbiter: bool = Field(default=True)

    # Acoustic, Distance Zone (0.5m / 1.0m / 3.0m) & Loopback AEC Settings
    clean_snr_db_threshold: float = Field(default=18.0)
    noisy_snr_db_threshold: float = Field(default=10.0)
    vad_energy_threshold: float = Field(default=0.35)
    enable_target_voice_isolation: bool = Field(default=True)
    enable_neural_denoiser: bool = Field(default=True)
    enable_sound_event_detection: bool = Field(default=True)
    enable_lexical_guard: bool = Field(default=True)
    enable_dictation_rework: bool = Field(default=True)
    enable_workspace_context_asr: bool = Field(default=False, description="Enable only when workspace_dirs/context_hint are explicitly provided")

    # Distance Zone Policy: "tag_passive" marks out_of_zone=True; "discard" drops speech beyond max_range_meters
    reference_0_5m_dbfs: float = Field(default=-22.0, description="Calibrated RMS dBFS at 0.5m for Mestre Ruan mic")
    max_range_meters: float = Field(default=3.0, description="Active pickup radius in meters (0.5, 1.0, 3.0)")
    out_of_zone_policy: str = Field(default="tag_passive")

    # Metacognitive Supervisor thresholds
    fast_accept_confidence: float = Field(default=0.72)
    uncertain_word_confidence: float = Field(default=0.45)
    reprocess_confidence_trigger: float = Field(default=0.58)
    surgical_word_threshold: float = Field(default=0.65)
    enable_surgical_reprocessing: bool = Field(default=True)
    enable_vad_chunking: bool = Field(default=True)
    max_runs_retained: int = Field(default=25)
    min_acoustic_support_for_correction: float = Field(default=0.35)

    def ensure_dirs(self) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.learning_dir.mkdir(parents=True, exist_ok=True)
