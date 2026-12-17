"""Zero-Copy Native In-Process Whisper Vulkan Engine (ctypes -> bin/whisper.dll).

Eliminates:
1. Cold model load overhead (model stays resident in RX 580 VRAM once loaded).
2. Fixed 30s encoder window penalty of whisper-server.exe (passes dynamic audio_ctx per inference!).
3. Disk WAV roundtrip and HTTP multipart serialization (passes float32 PCM directly from RAM!).
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf

from engine.config import EngineConfig, compute_dynamic_audio_ctx
from engine.schemas import TranscriptHypothesis
from recognition.base import STTAdapter
from recognition.whisper_vulkan import merge_bpe_tokens_to_words


WHISPER_SAMPLING_GREEDY = 0
WHISPER_SAMPLING_BEAM_SEARCH = 1


def _deduplicate_word_loops(words: List[Any]) -> List[Any]:
    """Collapse immediately repeated 3+ word hallucination loops (e.g. 'X. X. X.' -> 'X.')."""
    if len(words) < 6:
        return words
    norms = [w.word.lower().strip(".,!?;:") for w in words]
    n = len(words)
    for span in range(3, n // 2 + 1):
        i = 0
        while i + 2 * span <= len(norms):
            if norms[i : i + span] == norms[i + span : i + 2 * span]:
                # Drop repeated copies
                j = i + span
                while j + span <= len(norms) and norms[j : j + span] == norms[i : i + span]:
                    j += span
                words = words[: i + span] + words[j:]
                norms = norms[: i + span] + norms[j:]
            else:
                i += 1
    return words


class WhisperAheads(ctypes.Structure):
    _fields_ = [
        ("n_heads", ctypes.c_size_t),
        ("heads", ctypes.c_void_p),
    ]


class WhisperContextParams(ctypes.Structure):
    _fields_ = [
        ("use_gpu", ctypes.c_bool),
        ("flash_attn", ctypes.c_bool),
        ("gpu_device", ctypes.c_int),
        ("dtw_token_timestamps", ctypes.c_bool),
        ("dtw_aheads_preset", ctypes.c_int),
        ("dtw_n_top", ctypes.c_int),
        ("dtw_aheads", WhisperAheads),
        ("dtw_mem_size", ctypes.c_size_t),
    ]


class WhisperParamsGreedy(ctypes.Structure):
    _fields_ = [("best_of", ctypes.c_int)]


class WhisperParamsBeamSearch(ctypes.Structure):
    _fields_ = [
        ("beam_size", ctypes.c_int),
        ("patience", ctypes.c_float),
    ]


class WhisperVadParams(ctypes.Structure):
    _fields_ = [
        ("threshold", ctypes.c_float),
        ("min_speech_duration_ms", ctypes.c_int),
        ("min_silence_duration_ms", ctypes.c_int),
        ("max_speech_duration_s", ctypes.c_float),
        ("speech_pad_ms", ctypes.c_int),
        ("samples_overlap", ctypes.c_float),
    ]


class WhisperFullParams(ctypes.Structure):
    _fields_ = [
        ("strategy", ctypes.c_int),
        ("n_threads", ctypes.c_int),
        ("n_max_text_ctx", ctypes.c_int),
        ("offset_ms", ctypes.c_int),
        ("duration_ms", ctypes.c_int),
        ("translate", ctypes.c_bool),
        ("no_context", ctypes.c_bool),
        ("no_timestamps", ctypes.c_bool),
        ("single_segment", ctypes.c_bool),
        ("print_special", ctypes.c_bool),
        ("print_progress", ctypes.c_bool),
        ("print_realtime", ctypes.c_bool),
        ("print_timestamps", ctypes.c_bool),
        ("token_timestamps", ctypes.c_bool),
        ("thold_pt", ctypes.c_float),
        ("thold_ptsum", ctypes.c_float),
        ("max_len", ctypes.c_int),
        ("split_on_word", ctypes.c_bool),
        ("max_tokens", ctypes.c_int),
        ("debug_mode", ctypes.c_bool),
        ("audio_ctx", ctypes.c_int),
        ("tdrz_enable", ctypes.c_bool),
        ("suppress_regex", ctypes.c_char_p),
        ("initial_prompt", ctypes.c_char_p),
        ("carry_initial_prompt", ctypes.c_bool),
        ("prompt_tokens", ctypes.c_void_p),
        ("prompt_n_tokens", ctypes.c_int),
        ("language", ctypes.c_char_p),
        ("detect_language", ctypes.c_bool),
        ("suppress_blank", ctypes.c_bool),
        ("suppress_nst", ctypes.c_bool),
        ("temperature", ctypes.c_float),
        ("max_initial_ts", ctypes.c_float),
        ("length_penalty", ctypes.c_float),
        ("temperature_inc", ctypes.c_float),
        ("entropy_thold", ctypes.c_float),
        ("logprob_thold", ctypes.c_float),
        ("no_speech_thold", ctypes.c_float),
        ("greedy", WhisperParamsGreedy),
        ("beam_search", WhisperParamsBeamSearch),
        ("new_segment_callback", ctypes.c_void_p),
        ("new_segment_callback_user_data", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("encoder_begin_callback", ctypes.c_void_p),
        ("encoder_begin_callback_user_data", ctypes.c_void_p),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_user_data", ctypes.c_void_p),
        ("logits_filter_callback", ctypes.c_void_p),
        ("logits_filter_callback_user_data", ctypes.c_void_p),
        ("grammar_rules", ctypes.c_void_p),
        ("n_grammar_rules", ctypes.c_size_t),
        ("i_start_rule", ctypes.c_size_t),
        ("grammar_penalty", ctypes.c_float),
        ("vad", ctypes.c_bool),
        ("vad_model_path", ctypes.c_char_p),
        ("vad_params", WhisperVadParams),
    ]


class WhisperTokenData(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int32),
        ("tid", ctypes.c_int32),
        ("p", ctypes.c_float),
        ("plog", ctypes.c_float),
        ("pt", ctypes.c_float),
        ("ptsum", ctypes.c_float),
        ("t0", ctypes.c_int64),
        ("t1", ctypes.c_int64),
        ("t_dtw", ctypes.c_int64),
        ("vlen", ctypes.c_float),
        ("t_dtw_start", ctypes.c_int64),
    ]


class WhisperNativeVulkanEngine(STTAdapter):
    """In-process ctypes binding to bin/whisper.dll (Radeon RX 580 Vulkan + DynCtx)."""

    name = "whisper_large_v3_turbo_q8_vulkan"

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._dll_dir = config.whisper_cli_path.parent
        self._dll_path = self._dll_dir / "whisper.dll"
        self._lib: Optional[ctypes.CDLL] = None
        self._ctx: Optional[int] = None
        self._eot_token: int = 50257
        self._lock = threading.Lock()
        self._abi_verified = False
        self.gpu_healthy: bool = True
        self.last_gpu_error: str = ""

    def is_available(self) -> bool:
        return self._dll_path.exists() and self.config.whisper_model_path.exists()

    def _release_ctx_locked(self) -> None:
        if self._ctx is not None and self._lib is not None:
            try:
                self._lib.whisper_free(self._ctx)
            except Exception:
                pass
            self._ctx = None

    def _load_library(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        os.add_dll_directory(str(self._dll_dir))
        lib = ctypes.CDLL(str(self._dll_path))

        lib.whisper_context_default_params_by_ref.restype = ctypes.POINTER(WhisperContextParams)
        lib.whisper_context_default_params_by_ref.argtypes = []
        lib.whisper_free_context_params.argtypes = [ctypes.POINTER(WhisperContextParams)]

        lib.whisper_full_default_params_by_ref.restype = ctypes.POINTER(WhisperFullParams)
        lib.whisper_full_default_params_by_ref.argtypes = [ctypes.c_int]
        lib.whisper_free_params.argtypes = [ctypes.POINTER(WhisperFullParams)]

        lib.whisper_init_from_file_with_params.restype = ctypes.c_void_p
        lib.whisper_init_from_file_with_params.argtypes = [ctypes.c_char_p, WhisperContextParams]

        lib.whisper_full.restype = ctypes.c_int
        lib.whisper_full.argtypes = [
            ctypes.c_void_p,
            WhisperFullParams,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]

        lib.whisper_full_n_segments.restype = ctypes.c_int
        lib.whisper_full_n_segments.argtypes = [ctypes.c_void_p]

        lib.whisper_full_get_segment_text.restype = ctypes.c_char_p
        lib.whisper_full_get_segment_text.argtypes = [ctypes.c_void_p, ctypes.c_int]

        lib.whisper_full_n_tokens.restype = ctypes.c_int
        lib.whisper_full_n_tokens.argtypes = [ctypes.c_void_p, ctypes.c_int]

        lib.whisper_full_get_token_text.restype = ctypes.c_char_p
        lib.whisper_full_get_token_text.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]

        lib.whisper_full_get_token_data.restype = WhisperTokenData
        lib.whisper_full_get_token_data.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]

        lib.whisper_token_eot.restype = ctypes.c_int32
        lib.whisper_token_eot.argtypes = [ctypes.c_void_p]

        lib.whisper_free.restype = None
        lib.whisper_free.argtypes = [ctypes.c_void_p]

        # Verify ABI struct sentinel fields before ever calling whisper_full!
        p_ptr = lib.whisper_full_default_params_by_ref(WHISPER_SAMPLING_GREEDY)
        try:
            p = p_ptr.contents
            assert p.n_threads == 4, f"ABI mismatch n_threads={p.n_threads}"
            assert abs(p.thold_pt - 0.01) < 1e-4, f"ABI mismatch thold_pt={p.thold_pt}"
            assert abs(p.entropy_thold - 2.4) < 1e-3, f"ABI mismatch entropy_thold={p.entropy_thold}"
            assert abs(p.logprob_thold - (-1.0)) < 1e-3, f"ABI mismatch logprob_thold={p.logprob_thold}"
            assert abs(p.no_speech_thold - 0.6) < 1e-3, f"ABI mismatch no_speech_thold={p.no_speech_thold}"
            self._abi_verified = True
        finally:
            lib.whisper_free_params(p_ptr)

        self._lib = lib
        return lib

    def ensure_loaded(self) -> None:
        """Load ggml-large-v3-turbo-q8_0.bin once into RX 580 VRAM."""
        with self._lock:
            if self._ctx is not None:
                return
            if not self.gpu_healthy:
                raise RuntimeError(f"whisper_vulkan_degraded: {self.last_gpu_error}")
            lib = self._load_library()
            c_ptr = lib.whisper_context_default_params_by_ref()
            try:
                cparams = c_ptr.contents
                cparams.use_gpu = bool(self.config.use_vulkan_gpu)
                cparams.flash_attn = not bool(self.config.disable_flash_attn)
                cparams.gpu_device = int(self.config.gpu_device_id)
                ctx = lib.whisper_init_from_file_with_params(
                    str(self.config.whisper_model_path).encode("utf-8"),
                    cparams,
                )
            except OSError as exc:
                self.gpu_healthy = False
                self.last_gpu_error = f"vulkan_init_oserror: {exc}"
                raise RuntimeError(self.last_gpu_error) from exc
            finally:
                lib.whisper_free_context_params(c_ptr)
            if not ctx:
                self.gpu_healthy = False
                self.last_gpu_error = "whisper_init_from_file_with_params returned NULL"
                raise RuntimeError(self.last_gpu_error)
            self._ctx = int(ctx)
            self._eot_token = int(lib.whisper_token_eot(self._ctx))

    def transcribe_pcm(
        self,
        samples_16k: np.ndarray,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 1,
        temperature: float = 0.0,
        no_context: bool = True,
        force_full_ctx: bool = False,
        temperature_inc: float = 0.2,
    ) -> TranscriptHypothesis:
        """Zero-copy in-process inference directly from float32 RAM array with DynCtx."""
        self.ensure_loaded()
        assert self._lib is not None and self._ctx is not None

        pcm = np.ascontiguousarray(samples_16k, dtype=np.float32)
        n_samples = int(pcm.shape[0])
        duration_sec = n_samples / 16000.0
        dyn_ctx = (
            0
            if force_full_ctx
            else (compute_dynamic_audio_ctx(duration_sec) if self.config.enable_dyn_ctx else 0)
        )

        strategy = WHISPER_SAMPLING_BEAM_SEARCH if beam_size > 1 else WHISPER_SAMPLING_GREEDY
        lang_bytes = language.encode("utf-8")
        prompt_bytes = initial_prompt.encode("utf-8") if initial_prompt else None

        with self._lock:
            p_ptr = self._lib.whisper_full_default_params_by_ref(strategy)
            try:
                params = p_ptr.contents
                params.n_threads = int(self.config.cpu_threads)
                params.translate = False
                params.no_context = bool(no_context)
                params.no_timestamps = False
                params.single_segment = False
                params.print_special = False
                params.print_progress = False
                params.print_realtime = False
                params.print_timestamps = False
                params.token_timestamps = True
                params.audio_ctx = int(dyn_ctx)
                params.language = lang_bytes
                params.detect_language = False
                params.suppress_blank = True
                params.suppress_nst = True
                params.temperature = float(temperature)
                params.temperature_inc = float(temperature_inc)
                if strategy == WHISPER_SAMPLING_BEAM_SEARCH:
                    params.beam_search.beam_size = int(beam_size)
                else:
                    params.greedy.best_of = 1
                if prompt_bytes is not None:
                    params.initial_prompt = prompt_bytes

                t0 = time.perf_counter()
                try:
                    rc = self._lib.whisper_full(
                        self._ctx,
                        params,
                        pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        n_samples,
                    )
                except OSError as exc:
                    self.gpu_healthy = False
                    self.last_gpu_error = f"vulkan_full_oserror: {exc}"
                    self._release_ctx_locked()
                    raise RuntimeError(self.last_gpu_error) from exc
                latency_ms = (time.perf_counter() - t0) * 1000.0
            finally:
                self._lib.whisper_free_params(p_ptr)

            if rc != 0:
                raise RuntimeError(f"whisper_full failed with code {rc}")

            n_seg = int(self._lib.whisper_full_n_segments(self._ctx))
            seg_texts: List[str] = []
            all_tokens: List[Dict[str, Any]] = []

            for s_idx in range(n_seg):
                raw_s = self._lib.whisper_full_get_segment_text(self._ctx, s_idx)
                if raw_s:
                    seg_texts.append(raw_s.decode("utf-8", errors="replace").strip())
                n_tok = int(self._lib.whisper_full_n_tokens(self._ctx, s_idx))
                for t_idx in range(n_tok):
                    tdata = self._lib.whisper_full_get_token_data(self._ctx, s_idx, t_idx)
                    if tdata.id >= self._eot_token:
                        continue
                    t_raw = self._lib.whisper_full_get_token_text(self._ctx, s_idx, t_idx)
                    if not t_raw:
                        continue
                    t_str = t_raw.decode("utf-8", errors="replace")
                    all_tokens.append(
                        {
                            "text": t_str,
                            "id": int(tdata.id),
                            "p": float(tdata.p),
                            "offsets": {
                                "from": int(tdata.t0 * 10),
                                "to": int(tdata.t1 * 10),
                            },
                        }
                    )

        full_text = " ".join(seg_texts).strip()
        words = merge_bpe_tokens_to_words(all_tokens, source=self.name)
        words = _deduplicate_word_loops(words)
        full_text = " ".join(w.word for w in words).strip() if words else full_text
        mean_p = sum(w.raw_prob for w in words) / len(words) if words else 0.0
        rtf = (latency_ms / 1000.0) / max(0.05, duration_sec)
        dev_label = (
            f"Radeon RX 580 Vulkan Native DynCtx={dyn_ctx}"
            if self.config.use_vulkan_gpu
            else f"Xeon CPU Native DynCtx={dyn_ctx}"
        )
        return TranscriptHypothesis(
            adapter_name=self.name,
            model_id=self.config.whisper_model_path.name,
            backend_device=dev_label,
            text=full_text,
            words=words,
            mean_raw_prob=round(mean_p, 4),
            dyn_ctx_used=dyn_ctx,
            latency_ms=round(latency_ms, 2),
            rtf=round(rtf, 4),
            prompt_used=initial_prompt,
            fallback_used=False,
        )

    def transcribe(
        self,
        audio_path: Path,
        duration_sec: float,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 1,
        temperature: float = 0.0,
    ) -> TranscriptHypothesis:
        samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1).astype(np.float32)
        return self.transcribe_pcm(
            samples_16k=samples,
            language=language,
            initial_prompt=initial_prompt,
            beam_size=beam_size,
            temperature=temperature,
        )

    def close(self) -> None:
        with self._lock:
            if self._lib is not None and self._ctx is not None:
                self._lib.whisper_free(self._ctx)
            self._ctx = None
