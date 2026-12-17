"""Linguistic Arbiter powered by local tiny LLM (Qwen3-0.6B-Q8_0 via llama-server).

Golden Rule Enforcement:
The LLM NEVER receives permission to invent free-form words. It is given ONLY the
divergent Confusion Network slots and their acoustically observed candidates, and a
post-LLM mechanical gate rejects any candidate without real acoustic support.
"""
from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

from engine.config import EngineConfig
from engine.schemas import ConsensusReport
from intelligence.confidence import acoustic_word_compatibility


class LinguisticArbiterLLM:
    """On-demand lightweight contextual referee using Qwen3-0.6B-Q8_0 on CPU threads."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def is_available(self) -> bool:
        return (
            self.config.enable_llm_arbiter
            and self.config.llama_server_path.exists()
            and self.config.arbiter_model_path.exists()
        )

    def _is_alive(self) -> bool:
        try:
            with socket.create_connection((self.config.arbiter_host, self.config.arbiter_port), timeout=0.35):
                return True
        except OSError:
            return False

    def ensure_server(self) -> bool:
        if self._is_alive():
            return True
        if not self.is_available():
            return False

        # Run Qwen3-0.6B on 6 Xeon CPU threads (-ngl 0) so RX 580 VRAM stays 100% dedicated to Whisper!
        cmd = [
            str(self.config.llama_server_path),
            "-m",
            str(self.config.arbiter_model_path),
            "--host",
            self.config.arbiter_host,
            "--port",
            str(self.config.arbiter_port),
            "-ngl",
            "0",
            "-t",
            "6",
            "-c",
            "1024",
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.config.llama_server_path.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.perf_counter() + 15.0
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                return False
            if self._is_alive():
                return True
            time.sleep(0.2)
        return False

    def arbitrate(self, consensus: ConsensusReport, known_vocab: List[str]) -> Tuple[ConsensusReport, str]:
        """Arbitrate ONLY divergent slots where >=2 real acoustic candidates compete."""
        divergent_slots = [
            s
            for s in consensus.slots
            if len([c for c in s.candidates if c.get("word") != "<eps>"]) >= 2
            and s.rationale in ("divergent_hypothesis", "acoustic_evidence_tiebreak", "divergent_needs_tiebreak")
        ]
        if not divergent_slots or not self.ensure_server():
            return consensus, "arbiter_not_needed_or_unavailable"

        # Build compact constrained prompt
        context_preview = consensus.merged_text
        slot_specs = []
        for s in divergent_slots:
            opts = [str(c["word"]) for c in s.candidates if c.get("word") != "<eps>"]
            slot_specs.append({"position": s.position, "options": opts})

        sys_prompt = (
            "/no_think\nVocê é um árbitro linguístico estrito de reconhecimento de voz em português. "
            "Escolha APENAS entre as opções fornecidas em cada posição com base na coerência gramatical, "
            "ou responda UNCERTAIN se nenhuma fizer sentido. Nunca invente palavras fora da lista. "
            'Responda somente JSON no formato: {"choices": {"0": "palavra"}}'
        )
        user_prompt = json.dumps(
            {
                "transcript_draft": context_preview,
                "domain_terms": known_vocab[:25],
                "ambiguous_slots": slot_specs,
            },
            ensure_ascii=False,
        )

        payload = json.dumps(
            {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 160,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")

        url = f"http://{self.config.arbiter_host}:{self.config.arbiter_port}/v1/chat/completions"
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8", errors="replace"))
            content = raw_resp["choices"][0]["message"]["content"]
            # Strip optional <think>...</think> tags if emitted
            if "</think>" in content:
                content = content.split("</think>", 1)[1].strip()
            parsed = json.loads(content)
            choices: Dict[str, str] = parsed.get("choices", {})
        except Exception as exc:
            return consensus, f"arbiter_error:{type(exc).__name__}"

        applied = 0
        updated = consensus.model_copy(deep=True)
        slot_by_pos = {s.position: s for s in updated.slots}

        for pos_str, picked in choices.items():
            try:
                pos_idx = int(pos_str)
            except ValueError:
                continue
            slot = slot_by_pos.get(pos_idx)
            if slot is None:
                continue
            if picked == "UNCERTAIN":
                slot.uncertain = True
                slot.rationale = "llm_marked_uncertain"
                continue

            # MECHANICAL POST-LLM ACOUSTIC GATE:
            # Picked word MUST match one of the acoustic candidates (compatibility >= 0.85)
            # AND possess raw acoustic support >= min_acoustic_support_for_correction!
            valid_cand = None
            for cand in slot.candidates:
                cw = str(cand.get("word", ""))
                if cw == "<eps>":
                    continue
                if acoustic_word_compatibility(picked, cw) >= 0.85:
                    if float(cand.get("raw_prob", 0.0)) >= self.config.min_acoustic_support_for_correction:
                        valid_cand = cand
                        break

            if valid_cand is not None:
                slot.chosen_word = str(valid_cand["word"])
                slot.acoustic_support = float(valid_cand.get("raw_prob", slot.acoustic_support))
                slot.calibrated_confidence = round(
                    min(0.95, max(slot.calibrated_confidence, float(valid_cand.get("confidence", 0.6)) + 0.05)), 4
                )
                slot.uncertain = slot.calibrated_confidence < self.config.uncertain_word_confidence
                slot.rationale = "llm_arbitrated_with_acoustic_proof"
                applied += 1

        updated.merged_text = " ".join(s.chosen_word for s in updated.slots)
        if updated.slots:
            updated.overall_confidence = round(
                sum(s.calibrated_confidence for s in updated.slots) / len(updated.slots), 4
            )
        updated.has_low_confidence_spans = any(s.uncertain for s in updated.slots)
        return updated, f"arbiter_applied={applied}"

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
