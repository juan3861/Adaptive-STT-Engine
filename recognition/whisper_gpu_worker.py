"""Process-Isolated Radeon RX 580 Vulkan GPU Worker with Circuit Breaker & Self-Healing (v6.0).

Isolates `bin/whisper.dll` (`ggml-vulkan.dll`) inside a dedicated spawned child process so that
any native C++ exception (`0xe06d7363`), Vulkan `ErrorOutOfHostMemory`, AMD driver TDR, or IOMMU
fault (`Event ID 15`) NEVER touches or blocks the FastAPI / WebSocket event loop.

Implements a 3-state Industrial Circuit Breaker:
- `CLOSED` (healthy): Zero-disk RAM IPC via `multiprocessing.shared_memory` -> RX 580 Vulkan decode.
- `OPEN` (tripped): Immediately kills wedged child process (freeing 1.3 GB GPU commit) and fast-fails
  in `0.01 ms` so `AdaptiveSTTEngine` runs pure CPU without stalling.
- `HALF_OPEN` (self-healing): After `cooldown_sec` (default 90s), spawns a fresh child probe in the
  background; if healthy, transitions back to `CLOSED` automatically with zero manual intervention!
"""
from __future__ import annotations

import multiprocessing as mp
from multiprocessing import shared_memory
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from engine.config import EngineConfig
from engine.schemas import TranscriptHypothesis
from recognition.base import STTAdapter


def _gpu_worker_loop(conn: Any, cfg_dict: Dict[str, Any]) -> None:
    """Child process entrypoint hosting WhisperNativeVulkanEngine exclusively."""
    try:
        cfg = EngineConfig(**cfg_dict)
        from recognition.whisper_native import WhisperNativeVulkanEngine

        eng = WhisperNativeVulkanEngine(cfg)
        eng.ensure_loaded()
        # Verify real Vulkan shader execution on 0.6s zero buffer
        eng.transcribe_pcm(np.zeros(9600, dtype=np.float32), language=cfg.language)
        conn.send({"status": "ready"})
    except Exception as exc:
        try:
            conn.send({"status": "init_error", "error": str(exc)})
        except Exception:
            pass
        return

    while True:
        try:
            if not conn.poll(0.5):
                continue
            cmd = conn.recv()
        except (EOFError, OSError):
            break

        if not isinstance(cmd, dict):
            continue
        op = cmd.get("op")
        if op == "shutdown":
            try:
                eng.close()
            except Exception:
                pass
            break
        if op == "ping":
            conn.send({"status": "pong"})
            continue
        if op == "transcribe_shm":
            shm_name = cmd["shm_name"]
            n_samples = int(cmd["n_samples"])
            shm = None
            try:
                shm = shared_memory.SharedMemory(name=shm_name)
                arr = np.ndarray((n_samples,), dtype=np.float32, buffer=shm.buf).copy()
                shm.close()
                shm = None
                hyp = eng.transcribe_pcm(
                    samples_16k=arr,
                    language=cmd.get("language", "pt"),
                    initial_prompt=cmd.get("initial_prompt", ""),
                    beam_size=int(cmd.get("beam_size", 2)),
                    temperature=float(cmd.get("temperature", 0.0)),
                    no_context=bool(cmd.get("no_context", True)),
                    force_full_ctx=bool(cmd.get("force_full_ctx", False)),
                    temperature_inc=float(cmd.get("temperature_inc", 0.0)),
                )
                conn.send({"status": "ok", "hypothesis": hyp.model_dump()})
            except Exception as exc:
                if shm is not None:
                    try:
                        shm.close()
                    except Exception:
                        pass
                conn.send({"status": "error", "error": str(exc)})
                break


class IsolatedWhisperGPUClient(STTAdapter):
    """Process-isolated proxy to Whisper RX 580 Vulkan with Circuit Breaker & Self-Healing."""

    name = "whisper_large_v3_turbo_q8_vulkan"

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._ctx = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._proc: Optional[mp.Process] = None
        self._conn: Any = None
        self.circuit_state: str = "CLOSED"  # CLOSED | OPEN | HALF_OPEN
        self.gpu_healthy: bool = True
        self.last_gpu_error: str = ""
        self._opened_at: float = 0.0
        self._cooldown_sec: float = float(getattr(config, "gpu_circuit_cooldown_sec", 90.0))
        self._heal_in_progress: bool = False
        self.trip_count: int = 0
        self.heal_count: int = 0

    def is_available(self) -> bool:
        dll_path = self.config.whisper_cli_path.parent / "whisper.dll"
        return dll_path.exists() and self.config.whisper_model_path.exists()

    def _kill_worker_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._proc is not None:
            try:
                if self._proc.is_alive():
                    self._proc.kill()
                self._proc.join(timeout=2.0)
            except Exception:
                pass
            self._proc = None

    def _trip_circuit_locked(self, err_msg: str) -> None:
        self._kill_worker_locked()
        self.circuit_state = "OPEN"
        self.gpu_healthy = False
        self.last_gpu_error = err_msg
        self._opened_at = time.monotonic()
        self.trip_count += 1

    def _spawn_worker_locked(self, init_timeout: float = 90.0) -> bool:
        self._kill_worker_locked()
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        cfg_dict = self.config.model_dump(mode="json")
        proc = self._ctx.Process(target=_gpu_worker_loop, args=(child_conn, cfg_dict), daemon=True)
        proc.start()
        child_conn.close()

        if not parent_conn.poll(init_timeout):
            self._proc = proc
            self._conn = parent_conn
            self._trip_circuit_locked(f"gpu_worker_init_timeout_{init_timeout}s")
            return False

        try:
            msg = parent_conn.recv()
        except Exception as exc:
            self._proc = proc
            self._conn = parent_conn
            self._trip_circuit_locked(f"gpu_worker_init_eof: {exc}")
            return False

        if msg.get("status") != "ready":
            self._proc = proc
            self._conn = parent_conn
            self._trip_circuit_locked(f"gpu_worker_init_failed: {msg.get('error', 'unknown')}")
            return False

        self._proc = proc
        self._conn = parent_conn
        if self.circuit_state in ("OPEN", "HALF_OPEN"):
            self.heal_count += 1
        self.circuit_state = "CLOSED"
        self.gpu_healthy = True
        self.last_gpu_error = ""
        return True

    def _maybe_trigger_background_heal(self) -> None:
        if self.circuit_state != "OPEN" or self._heal_in_progress:
            return
        if (time.monotonic() - self._opened_at) < self._cooldown_sec:
            return
        self._heal_in_progress = True

        def _probe() -> None:
            try:
                with self._lock:
                    self.circuit_state = "HALF_OPEN"
                    self._spawn_worker_locked(init_timeout=75.0)
            finally:
                self._heal_in_progress = False

        threading.Thread(target=_probe, daemon=True, name="rx580-vulkan-self-heal").start()

    def ensure_loaded(self) -> None:
        with self._lock:
            if self.circuit_state == "OPEN":
                self._maybe_trigger_background_heal()
                raise RuntimeError(f"gpu_circuit_open: {self.last_gpu_error}")
            if self._proc is not None and self._proc.is_alive() and self._conn is not None:
                return
            if not self._spawn_worker_locked(init_timeout=90.0):
                raise RuntimeError(f"gpu_worker_unavailable: {self.last_gpu_error}")

    def force_trip_for_test(self, reason: str = "simulated_gpu_crash", cooldown_override_sec: Optional[float] = None) -> None:
        """Deterministic hook for unit/empirical audit to test Circuit Breaker & Self-Healing."""
        with self._lock:
            if cooldown_override_sec is not None:
                self._cooldown_sec = cooldown_override_sec
            self._trip_circuit_locked(reason)

    def transcribe_pcm(
        self,
        samples_16k: np.ndarray,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 2,
        temperature: float = 0.0,
        no_context: bool = True,
        force_full_ctx: bool = False,
        temperature_inc: float = 0.0,
    ) -> TranscriptHypothesis:
        if self.circuit_state == "OPEN":
            self._maybe_trigger_background_heal()
            raise RuntimeError(f"gpu_circuit_open: {self.last_gpu_error}")

        pcm = np.ascontiguousarray(samples_16k, dtype=np.float32)
        n_samples = int(pcm.shape[0])
        if n_samples == 0:
            return TranscriptHypothesis(
                adapter_name=self.name,
                model_id=self.config.whisper_model_path.name,
                backend_device="RX 580 Vulkan Isolated Worker",
                text="",
                words=[],
            )

        with self._lock:
            if self._proc is None or not self._proc.is_alive() or self._conn is None:
                if not self._spawn_worker_locked(init_timeout=75.0):
                    raise RuntimeError(f"gpu_circuit_open: {self.last_gpu_error}")

            shm = shared_memory.SharedMemory(create=True, size=max(4, pcm.nbytes))
            try:
                shm_arr = np.ndarray((n_samples,), dtype=np.float32, buffer=shm.buf)
                shm_arr[:] = pcm
                self._conn.send(
                    {
                        "op": "transcribe_shm",
                        "shm_name": shm.name,
                        "n_samples": n_samples,
                        "language": language,
                        "initial_prompt": initial_prompt,
                        "beam_size": beam_size,
                        "temperature": temperature,
                        "no_context": no_context,
                        "force_full_ctx": force_full_ctx,
                        "temperature_inc": temperature_inc,
                    }
                )
                timeout_s = max(25.0, (n_samples / 16000.0) * 2.5 + 15.0)
                if not self._conn.poll(timeout_s):
                    self._trip_circuit_locked(f"gpu_worker_decode_timeout_{timeout_s:.0f}s")
                    raise RuntimeError(self.last_gpu_error)
                resp = self._conn.recv()
            except Exception as exc:
                if self.circuit_state != "OPEN":
                    self._trip_circuit_locked(f"gpu_worker_ipc_error: {exc}")
                raise RuntimeError(self.last_gpu_error) from exc
            finally:
                try:
                    shm.close()
                    shm.unlink()
                except Exception:
                    pass

            if resp.get("status") != "ok":
                self._trip_circuit_locked(f"gpu_worker_runtime_error: {resp.get('error', 'unknown')}")
                raise RuntimeError(self.last_gpu_error)

            return TranscriptHypothesis(**resp["hypothesis"])

    def transcribe(
        self,
        audio_path: Path,
        duration_sec: float,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 2,
        temperature: float = 0.0,
    ) -> TranscriptHypothesis:
        import soundfile as sf

        samples, _ = sf.read(str(audio_path), dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        return self.transcribe_pcm(
            samples_16k=samples,
            language=language,
            initial_prompt=initial_prompt,
            beam_size=beam_size,
            temperature=temperature,
        )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.send({"op": "shutdown"})
                except Exception:
                    pass
            self._kill_worker_locked()
