"""Primary STT Adapter: Whisper Large-v3-Turbo Q8 DynCtx on Radeon RX 580 Vulkan."""
from __future__ import annotations

import json
import math
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine.config import EngineConfig, compute_dynamic_audio_ctx
from engine.schemas import TranscriptHypothesis, WordHypothesis
from recognition.base import STTAdapter


PUNCTUATION_CHARS = set(".,!?;:()[]{}\"'")


def merge_bpe_tokens_to_words(tokens: List[Dict[str, Any]], source: str = "whisper_vulkan") -> List[WordHypothesis]:
    """Merge Whisper BPE sub-tokens into full words, preserving minimum/geometric token probability.

    In Whisper BPE, tokens starting with a leading space start a new word, while tokens
    without leading space (e.g. 'eter' after ' A') continue the current word.
    """
    words: List[WordHypothesis] = []
    cur_text = ""
    cur_probs: List[float] = []
    cur_start = 0
    cur_end = 0

    def flush() -> None:
        nonlocal cur_text, cur_probs, cur_start, cur_end
        cleaned = cur_text.strip()
        if not cleaned:
            cur_text = ""
            cur_probs = []
            return
        # Strip trailing punctuation from word surface while keeping core word
        stripped = cleaned.strip(".,!?;:\"'()[]{}")
        final_surface = stripped if stripped else cleaned
        if stripped:
            # Conservative acoustic probability: weighted toward min sub-token prob
            # so a weak sub-token like 'eter' (0.377) exposes uncertainty clearly.
            min_p = min(cur_probs) if cur_probs else 1.0
            geom_p = math.exp(sum(math.log(max(1e-6, p)) for p in cur_probs) / len(cur_probs)) if cur_probs else 1.0
            raw_prob = round(0.65 * min_p + 0.35 * geom_p, 4)
            words.append(
                WordHypothesis(
                    word=cleaned,
                    start_ms=cur_start,
                    end_ms=max(cur_start, cur_end),
                    raw_prob=max(0.0, min(1.0, raw_prob)),
                    calibrated_confidence=max(0.0, min(1.0, raw_prob)),
                    source=source,
                )
            )
        cur_text = ""
        cur_probs = []

    for tok in tokens:
        t_str: str = tok.get("text", "")
        if not t_str or (t_str.startswith("[_") and t_str.endswith("_]")):
            continue
        if t_str.startswith("<|") and t_str.endswith("|>"):
            continue
        prob = float(tok.get("p", tok.get("probability", 0.85)))
        offsets = tok.get("offsets", {})
        t_from = int(offsets.get("from", int(float(tok.get("t0", 0)) * 10)))
        t_to = int(offsets.get("to", int(float(tok.get("t1", 0)) * 10)))

        is_pure_punct = all(ch in PUNCTUATION_CHARS for ch in t_str.strip()) and len(t_str.strip()) > 0
        if t_str.startswith(" "):
            flush()
            cur_text = t_str
            cur_probs = [prob]
            cur_start = t_from
            cur_end = t_to
        elif is_pure_punct:
            # Attach trailing punctuation text without diluting word acoustic prob
            if cur_text:
                cur_text += t_str
                cur_end = max(cur_end, t_to)
        else:
            if not cur_text:
                cur_start = t_from
            cur_text += t_str
            cur_probs.append(prob)
            cur_end = max(cur_end, t_to)

    flush()
    return words


def _build_multipart_body(fields: Dict[str, str], file_field: str, file_path: Path) -> tuple[bytes, str]:
    boundary = f"----AdaptiveSTTBoundary{int(time.time() * 1000000)}"
    chunks: List[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(f"{v}\r\n".encode("utf-8"))

    file_bytes = file_path.read_bytes()
    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'.encode("utf-8")
    )
    chunks.append(b"Content-Type: audio/wav\r\n\r\n")
    chunks.append(file_bytes)
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class WhisperVulkanAdapter(STTAdapter):
    """Whisper Large-v3-Turbo Q8 DynCtx adapter with resident Vulkan server + CLI DynCtx."""

    name = "whisper_large_v3_turbo_q8_vulkan"

    def __init__(self, config: EngineConfig, use_resident_server: bool = True) -> None:
        self.config = config
        self.use_resident_server = use_resident_server
        self._server_proc: Optional[subprocess.Popen[bytes]] = None

    def is_available(self) -> bool:
        return self.config.whisper_cli_path.exists() and self.config.whisper_model_path.exists()

    def _is_server_alive(self) -> bool:
        try:
            with socket.create_connection(
                (self.config.whisper_server_host, self.config.whisper_server_port), timeout=0.4
            ):
                return True
        except OSError:
            return False

    def ensure_resident_server(self) -> bool:
        """Start whisper-server.exe on Radeon RX 580 Vulkan0 so model stays hot in VRAM."""
        if self._is_server_alive():
            return True
        if not self.config.whisper_server_path.exists() or not self.config.whisper_model_path.exists():
            return False

        cmd = [
            str(self.config.whisper_server_path),
            "-m",
            str(self.config.whisper_model_path),
            "-l",
            self.config.language,
            "-t",
            str(self.config.cpu_threads),
            "-bs",
            "1",
            "-bo",
            "1",
            "--host",
            self.config.whisper_server_host,
            "--port",
            str(self.config.whisper_server_port),
        ]
        if self.config.disable_flash_attn:
            cmd.append("-nfa")
        if not self.config.use_vulkan_gpu:
            cmd.append("-ng")

        self._server_proc = subprocess.Popen(
            cmd,
            cwd=str(self.config.whisper_server_path.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.perf_counter() + 18.0
        while time.perf_counter() < deadline:
            if self._server_proc.poll() is not None:
                return False
            if self._is_server_alive():
                return True
            time.sleep(0.2)
        return False

    def _transcribe_via_server(
        self,
        audio_path: Path,
        duration_sec: float,
        language: str,
        initial_prompt: str,
        temperature: float,
    ) -> TranscriptHypothesis:
        t0 = time.perf_counter()
        fields = {
            "response_format": "verbose_json",
            "language": language,
            "temperature": f"{temperature:.2f}",
        }
        if initial_prompt:
            fields["prompt"] = initial_prompt

        body, content_type = _build_multipart_body(fields, "file", audio_path)
        url = f"http://{self.config.whisper_server_host}:{self.config.whisper_server_port}/inference"
        req = urllib.request.Request(url, data=body, headers={"Content-Type": content_type}, method="POST")
        with urllib.request.urlopen(req, timeout=45.0) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = str(payload.get("text", "")).strip()

        all_tokens: List[Dict[str, Any]] = []
        for seg in payload.get("segments", []):
            if "tokens" in seg and isinstance(seg["tokens"], list):
                for tok in seg["tokens"]:
                    if isinstance(tok, dict):
                        all_tokens.append(tok)
            elif "words" in seg and isinstance(seg["words"], list):
                for w in seg["words"]:
                    all_tokens.append(
                        {
                            "text": " " + str(w.get("word", "")).strip(),
                            "p": float(w.get("probability", 0.85)),
                            "offsets": {
                                "from": int(float(w.get("start", 0.0)) * 1000),
                                "to": int(float(w.get("end", 0.0)) * 1000),
                            },
                        }
                    )

        words = merge_bpe_tokens_to_words(all_tokens, source=self.name)
        if not words and text:
            # Fallback word split if verbose_json only returned segment avg_logprob
            avg_lp = -0.25
            segs = payload.get("segments", [])
            if segs and isinstance(segs[0], dict):
                avg_lp = float(segs[0].get("avg_logprob", -0.25))
            est_p = max(0.05, min(0.99, math.exp(avg_lp)))
            words = [
                WordHypothesis(word=w, raw_prob=round(est_p, 4), calibrated_confidence=round(est_p, 4), source=self.name)
                for w in text.split()
            ]

        mean_p = sum(w.raw_prob for w in words) / len(words) if words else 0.0
        rtf = (latency_ms / 1000.0) / max(0.05, duration_sec)
        return TranscriptHypothesis(
            adapter_name=self.name,
            model_id=self.config.whisper_model_path.name,
            backend_device="Radeon RX 580 Vulkan (Resident)" if self.config.use_vulkan_gpu else "Xeon CPU (Resident)",
            text=text,
            words=words,
            mean_raw_prob=round(mean_p, 4),
            dyn_ctx_used=0,
            latency_ms=round(latency_ms, 2),
            rtf=round(rtf, 4),
            prompt_used=initial_prompt,
            fallback_used=False,
        )

    def transcribe_cli(
        self,
        audio_path: Path,
        duration_sec: float,
        language: str = "pt",
        initial_prompt: str = "",
        beam_size: int = 1,
        temperature: float = 0.0,
        force_cpu: bool = False,
    ) -> TranscriptHypothesis:
        """Invoke whisper-cli.exe with DynCtx (-ac) and full token JSON (-ojf)."""
        dyn_ctx = compute_dynamic_audio_ctx(duration_sec) if self.config.enable_dyn_ctx else 0
        self.config.runs_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="astt_", dir=str(self.config.runs_dir)) as tmpdir:
            out_prefix = Path(tmpdir) / "result"
            cmd = [
                str(self.config.whisper_cli_path),
                "-m",
                str(self.config.whisper_model_path),
                "-f",
                str(audio_path),
                "-l",
                language,
                "-t",
                str(self.config.cpu_threads),
                "-bs",
                str(max(1, beam_size)),
                "-bo",
                str(max(1, beam_size)),
                "-tp",
                f"{temperature:.2f}",
                "-ac",
                str(dyn_ctx),
                "-ojf",
                "-of",
                str(out_prefix),
            ]
            if self.config.disable_flash_attn:
                cmd.append("-nfa")
            if force_cpu or not self.config.use_vulkan_gpu:
                cmd.append("-ng")
            if initial_prompt:
                cmd.extend(["--prompt", initial_prompt])

            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                cwd=str(self.config.whisper_cli_path.parent),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            json_file = Path(f"{out_prefix}.json")

            if proc.returncode != 0 or not json_file.exists():
                if not force_cpu and self.config.use_vulkan_gpu:
                    # Automatic hardware resilience: fallback to Xeon AVX2 CPU
                    hyp = self.transcribe_cli(
                        audio_path=audio_path,
                        duration_sec=duration_sec,
                        language=language,
                        initial_prompt=initial_prompt,
                        beam_size=beam_size,
                        temperature=temperature,
                        force_cpu=True,
                    )
                    hyp.fallback_used = True
                    return hyp
                raise RuntimeError(f"whisper-cli failed (code {proc.returncode}): {proc.stderr[-400:]}")

            data = json.loads(json_file.read_text(encoding="utf-8", errors="replace"))

        # Parse pure compute time (excluding cold model load) from stderr timings if available
        compute_ms = wall_ms
        load_ms = 0.0
        for line in (proc.stderr or "").splitlines():
            if "load time =" in line:
                try:
                    load_ms = float(line.split("load time =")[1].split("ms")[0].strip())
                except ValueError:
                    pass
        if load_ms > 0 and wall_ms > load_ms:
            compute_ms = max(25.0, wall_ms - load_ms)

        segments = data.get("transcription", [])
        full_text = " ".join(str(s.get("text", "")).strip() for s in segments).strip()
        all_tokens: List[Dict[str, Any]] = []
        for s in segments:
            all_tokens.extend(s.get("tokens", []))

        words = merge_bpe_tokens_to_words(all_tokens, source=self.name)
        mean_p = sum(w.raw_prob for w in words) / len(words) if words else 0.0
        rtf = (compute_ms / 1000.0) / max(0.05, duration_sec)
        device_label = "Xeon E5-2697 v3 CPU" if (force_cpu or not self.config.use_vulkan_gpu) else "Radeon RX 580 Vulkan DynCtx"
        return TranscriptHypothesis(
            adapter_name=self.name,
            model_id=self.config.whisper_model_path.name,
            backend_device=device_label,
            text=full_text,
            words=words,
            mean_raw_prob=round(mean_p, 4),
            dyn_ctx_used=dyn_ctx,
            latency_ms=round(compute_ms, 2),
            rtf=round(rtf, 4),
            prompt_used=initial_prompt,
            fallback_used=force_cpu,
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
        if self.use_resident_server and beam_size == 1 and self.ensure_resident_server():
            try:
                return self._transcribe_via_server(audio_path, duration_sec, language, initial_prompt, temperature)
            except Exception:
                pass
        return self.transcribe_cli(
            audio_path=audio_path,
            duration_sec=duration_sec,
            language=language,
            initial_prompt=initial_prompt,
            beam_size=beam_size,
            temperature=temperature,
        )

    def close(self) -> None:
        if self._server_proc is not None and self._server_proc.poll() is None:
            self._server_proc.terminate()
            try:
                self._server_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._server_proc.kill()
        self._server_proc = None
