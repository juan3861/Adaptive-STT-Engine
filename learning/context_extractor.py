"""Dynamic Workspace & Conversation ASR Context Extractor (inspired by Antigravity extractAsrContext).

Extracts active file names, module identifiers, and recent technical terms from a target
workspace directory or text hint to bias Whisper decoding and PTBRLexicalGuard dynamically.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Set


STOPWORDS_CODE = {
    "init", "main", "test", "tests", "utils", "config", "common", "base", "index",
    "readme", "license", "cache", "pycache", "build", "dist", "node_modules", "runs",
    "models", "audio", "samples", "data", "json", "yaml", "toml", "true", "false",
}


class WorkspaceAsrContextExtractor:
    """Extracts high-signal technical vocabulary from workspace paths and text hints."""

    def extract_from_workspace(self, workspace_dirs: Iterable[Path], max_terms: int = 24) -> List[str]:
        candidates: List[str] = []
        seen: Set[str] = set()

        def add_term(t: str) -> None:
            clean = t.strip("._- ")
            if len(clean) < 3 or clean.lower() in STOPWORDS_CODE:
                return
            if clean.lower() not in seen:
                seen.add(clean.lower())
                candidates.append(clean)

        for root in workspace_dirs:
            if not root.exists() or not root.is_dir():
                continue
            for item in root.iterdir():
                if item.name.startswith(".") or item.name in STOPWORDS_CODE:
                    continue
                stem = item.stem
                # Split snake_case / kebab-case into readable tech terms and also keep CamelCase
                if "_" in stem or "-" in stem:
                    for part in re.split(r"[_-]+", stem):
                        add_term(part)
                else:
                    add_term(stem)
                if len(candidates) >= max_terms:
                    return candidates[:max_terms]
        return candidates[:max_terms]

    def extract_from_text_hint(self, text_hint: str, max_terms: int = 16) -> List[str]:
        if not text_hint:
            return []
        tokens = re.findall(r"[A-Za-zÀ-ÿ0-9_.-]{3,}", text_hint)
        out: List[str] = []
        seen: Set[str] = set()
        for tok in tokens:
            # Prioritize CamelCase, uppercase acronyms, or dotted/underscored tech symbols
            is_tech = (
                any(c.isupper() for c in tok[1:])
                or tok.isupper()
                or "_" in tok
                or "." in tok
                or any(c.isdigit() for c in tok)
            )
            if is_tech and tok.lower() not in seen:
                seen.add(tok.lower())
                out.append(tok)
            if len(out) >= max_terms:
                break
        return out
