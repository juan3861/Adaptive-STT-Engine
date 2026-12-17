"""Domain & Personal Vocabulary Manager for Context-Aware ASR Biasing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List


DEFAULT_DOMAIN_VOCABULARY = [
    "AetherMind",
    "Voice Runtime",
    "Adaptive STT Engine",
    "Whisper",
    "Vulkan",
    "Radeon RX 580",
    "DynCtx",
    "Silero VAD",
    "DeepFilterNet",
    "Sol",
    "Ruan",
]


class VocabularyManager:
    """Persists custom domain terms and builds compact initial prompts for Whisper."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.vocab_file = self.store_dir / "custom_vocabulary.json"
        if not self.vocab_file.exists():
            self._save(DEFAULT_DOMAIN_VOCABULARY)

    def _save(self, terms: List[str]) -> None:
        deduped: List[str] = []
        seen = set()
        for t in terms:
            clean = t.strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                deduped.append(clean)
        self.vocab_file.write_text(json.dumps({"terms": deduped}, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_terms(self, extra_terms: List[str] | None = None) -> List[str]:
        try:
            data = json.loads(self.vocab_file.read_text(encoding="utf-8"))
            base = list(data.get("terms", DEFAULT_DOMAIN_VOCABULARY))
        except Exception:
            base = list(DEFAULT_DOMAIN_VOCABULARY)
        if extra_terms:
            seen = {t.lower() for t in base}
            for et in extra_terms:
                if et.strip() and et.strip().lower() not in seen:
                    base.append(et.strip())
                    seen.add(et.strip().lower())
        return base

    def add_terms(self, new_terms: List[str]) -> List[str]:
        merged = self.get_terms(new_terms)
        self._save(merged)
        return merged

    def build_whisper_prompt(self, extra_terms: List[str] | None = None, max_chars: int = 240) -> str:
        """Build a concise PT-BR glossary prompt that biases BPE decoding without causing prompt-echo."""
        terms = self.get_terms(extra_terms)
        if not terms:
            return ""
        joined = ", ".join(terms)
        if len(joined) > max_chars:
            joined = joined[:max_chars].rsplit(",", 1)[0]
        return f"Vocabulário técnico: {joined}."
