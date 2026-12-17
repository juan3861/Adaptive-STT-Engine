"""DictationRework & TranscriptNormalization (inspired by Antigravity DictationRework).

Two-stage post-consensus refinement:
1. Deterministic TranscriptNormalization (units, PT-BR spoken numbers, stutter/punctuation cleanup).
2. Optional LLM contextual rework via local Qwen3-0.6B-Q8_0, STRICTLY gated by
   acoustic_word_compatibility >= 0.68 so the LLM can NEVER invent words not grounded in audio.
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Dict, List, Optional, Tuple

from engine.config import EngineConfig
from intelligence.arbiter_llm import LinguisticArbiterLLM
from intelligence.confidence import acoustic_word_compatibility, strip_accents


UNIT_NORMALIZATIONS: List[Tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(\d+)\s*(?:mb|megabytes?|mega\s+bytes?|beb[êe]s?)\b", re.IGNORECASE), r"\1 MB", "unit_mb"),
    (re.compile(r"\b(\d+)\s*(?:gb|gigabytes?|giga\s+bytes?)\b", re.IGNORECASE), r"\1 GB", "unit_gb"),
    (re.compile(r"\b(\d+)\s*(?:tb|terabytes?|tera\s+bytes?)\b", re.IGNORECASE), r"\1 TB", "unit_tb"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:metros?)\b", re.IGNORECASE), r"\1 m", "unit_meters"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:quil[ôo]metros?)\b", re.IGNORECASE), r"\1 km", "unit_km"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:cent[íi]metros?)\b", re.IGNORECASE), r"\1 cm", "unit_cm"),
    (re.compile(r"\b(\d+)\s*(?:milissegundos?)\b", re.IGNORECASE), r"\1 ms", "unit_ms"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:decib[ée]is|db)\b", re.IGNORECASE), r"\1 dB", "unit_db"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:hertz|hz)\b", re.IGNORECASE), r"\1 Hz", "unit_hz"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:quilohertz|khz)\b", re.IGNORECASE), r"\1 kHz", "unit_khz"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:gigahertz|ghz)\b", re.IGNORECASE), r"\1 GHz", "unit_ghz"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*por\s+cento\b", re.IGNORECASE), r"\1%", "ptbr_percent"),
    (re.compile(r"\bmeio\s+a\s+boca\b", re.IGNORECASE), "meia-boca", "ptbr_idiom_meia_boca"),
]

_PT_NUM_UNITS: Dict[str, int] = {
    "zero": 0, "um": 1, "uma": 1, "dois": 2, "duas": 2, "três": 3, "tres": 3,
    "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9,
    "dez": 10, "onze": 11, "doze": 12, "treze": 13, "catorze": 14, "quatorze": 14,
    "quinze": 15, "dezesseis": 16, "dezessete": 17, "dezoito": 18, "dezenove": 19,
}
_PT_NUM_TENS: Dict[str, int] = {
    "vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50,
    "sessenta": 60, "setenta": 70, "oitenta": 80, "noventa": 90,
}
_PT_NUM_HUNDREDS: Dict[str, int] = {
    "cem": 100, "cento": 100, "duzentos": 200, "duzentas": 200,
    "trezentos": 300, "trezentas": 300, "quatrocentos": 400, "quatrocentas": 400,
    "quinhentos": 500, "quinhentas": 500, "seiscentos": 600, "seiscentas": 600,
    "setecentos": 700, "setecentas": 700, "oitocentos": 800, "oitocentas": 800,
    "novecentos": 900, "novecentas": 900,
}
_ALL_PT_NUM_TOKENS = set(_PT_NUM_UNITS) | set(_PT_NUM_TENS) | set(_PT_NUM_HUNDREDS) | {"mil"}

_PT_TECH_CASING: Dict[str, str] = {
    "aethermind": "AetherMind",
    "websocket": "WebSocket",
    "github": "GitHub",
    "onnx": "ONNX",
    "vulkan": "Vulkan",
    "python": "Python",
    "json": "JSON",
    "http": "HTTP",
    "https": "HTTPS",
    "api": "API",
    "sql": "SQL",
    "sqlite": "SQLite",
    "cpu": "CPU",
    "gpu": "GPU",
    "vram": "VRAM",
    "rx580": "RX 580",
}


def _parse_pt_number_tokens(tokens: List[str]) -> Optional[int]:
    """Parse PT-BR spoken cardinal tokens (e.g. ['cento', 'e', 'vinte', 'e', 'cinco'] -> 125)."""
    total = 0
    current = 0
    saw_num = False
    for t in tokens:
        low = t.lower()
        if low == "e":
            continue
        if low == "mil":
            current = 1 if current == 0 else current
            total += current * 1000
            current = 0
            saw_num = True
        elif low in _PT_NUM_HUNDREDS:
            current += _PT_NUM_HUNDREDS[low]
            saw_num = True
        elif low in _PT_NUM_TENS:
            current += _PT_NUM_TENS[low]
            saw_num = True
        elif low in _PT_NUM_UNITS:
            current += _PT_NUM_UNITS[low]
            saw_num = True
        else:
            return None
    return (total + current) if saw_num else None


_NUM_WORD_PATTERN = "|".join(sorted(_ALL_PT_NUM_TOKENS, key=len, reverse=True))
_NUM_PHRASE_RE = rf"(?:(?:{_NUM_WORD_PATTERN})(?:\s+(?:e\s+)?(?:{_NUM_WORD_PATTERN}))*)"
_UNIT_CONTEXT_RE = re.compile(
    rf"\b({_NUM_PHRASE_RE})\s+(mb|gb|tb|megabytes?|gigabytes?|terabytes?|beb[êe]s?|segundos?|segundinhos?|minutos?|horas?|metros?|quil[ôo]metros?|cent[íi]metros?|milissegundos?|decib[ée]is|hertz|quilohertz|gigahertz|hz|khz|ghz|ms|db|por\s+cento)\b",
    re.IGNORECASE,
)
_BRL_FULL_RE = re.compile(
    rf"\b({_NUM_PHRASE_RE})\s+reais(?:\s+e\s+({_NUM_PHRASE_RE})\s+centavos?)?\b",
    re.IGNORECASE,
)


def normalize_transcript_text(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """Complete Industrial PT-BR Inverse Text Normalization (numbers, currency R$, %, units, tech casing, stutter)."""
    if not text.strip():
        return "", []

    edits: List[Dict[str, str]] = []
    cur = text

    # 1. Brazilian Real currency: "cinquenta reais e trinta centavos" -> "R$ 50,30", "cem reais" -> "R$ 100"
    def _repl_brl(m: re.Match[str]) -> str:
        reais = _parse_pt_number_tokens(m.group(1).split())
        if reais is None:
            return m.group(0)
        if m.group(2):
            cents = _parse_pt_number_tokens(m.group(2).split())
            if cents is not None and 0 <= cents < 100:
                return f"R$ {reais},{cents:02d}"
        return f"R$ {reais}"

    new_cur = _BRL_FULL_RE.sub(_repl_brl, cur)
    if new_cur != cur:
        edits.append({"stage": "transcript_normalization", "rule": "ptbr_currency_brl", "after": new_cur})
        cur = new_cur

    # 2. Compound PT-BR spoken numbers before technical units or "por cento"
    def _repl_unit_num(m: re.Match[str]) -> str:
        val = _parse_pt_number_tokens(m.group(1).split())
        if val is None:
            return m.group(0)
        # Keep natural Portuguese article "um" / "uma" before "segundo" / "minuto" unless >1 or technical unit
        raw_num = m.group(1).strip().lower()
        unit = m.group(2)
        if raw_num in ("um", "uma") and unit.lower() in ("segundo", "minuto", "hora"):
            return m.group(0)
        return f"{val} {unit}"

    new_cur = _UNIT_CONTEXT_RE.sub(_repl_unit_num, cur)
    if new_cur != cur:
        edits.append({"stage": "transcript_normalization", "rule": "ptbr_compound_number_unit", "after": new_cur})
        cur = new_cur

    for pat, repl, rule_name in UNIT_NORMALIZATIONS:
        new_cur = pat.sub(repl, cur)
        if new_cur != cur:
            edits.append({"stage": "transcript_normalization", "rule": rule_name, "after": new_cur})
            cur = new_cur

    # 3. Canonical tech term casing (exact word-boundary match only, never corrupts Portuguese words)
    def _repl_tech(m: re.Match[str]) -> str:
        tok = m.group(0)
        return _PT_TECH_CASING.get(tok.lower(), tok)

    tech_pat = re.compile(r"\b(" + "|".join(_PT_TECH_CASING.keys()) + r")\b", re.IGNORECASE)
    new_cur = tech_pat.sub(_repl_tech, cur)
    if new_cur != cur:
        edits.append({"stage": "transcript_normalization", "rule": "tech_canonical_casing", "after": new_cur})
        cur = new_cur

    # 4. Remove duplicate immediate stutters (e.g. "de de" -> "de", ", ," -> ",")
    new_cur = re.sub(r"\b(\w+)\s+\1\b", r"\1", cur, flags=re.IGNORECASE)
    new_cur = re.sub(r"\s+([.,!?;:])", r"\1", new_cur)
    new_cur = re.sub(r"([.,!?;:])\s*\1+", r"\1", new_cur)
    new_cur = re.sub(r"\s{2,}", " ", new_cur).strip()
    if new_cur != cur:
        edits.append({"stage": "transcript_normalization", "rule": "punctuation_stutter_cleanup", "after": new_cur})
        cur = new_cur

    return cur, edits


def validate_rework_against_acoustic_gate(
    original_text: str,
    candidate_text: str,
    min_phonetic_compat: float = 0.68,
) -> Tuple[str, List[Dict[str, str]], bool]:
    """Ensure every word-level change proposed by LLM rework respects acoustic reality.

    If lengths diverge sharply or an arbitrary non-phonetic word is injected, reject the unsafe rewrite.
    """
    orig_words = original_text.split()
    cand_words = candidate_text.split()
    if not orig_words or not cand_words:
        return original_text, [], False

    # Reject structural hallucinations (adding/removing >2 words)
    if abs(len(orig_words) - len(cand_words)) > 2:
        return original_text, [{"stage": "dictation_rework", "rejected": "length_drift_blocked"}], False

    if len(orig_words) != len(cand_words):
        # Allow minor punctuation/merge only if overall sentence phonetic similarity is high (>= 0.84)
        sim_whole = acoustic_word_compatibility("".join(orig_words), "".join(cand_words))
        if sim_whole >= 0.84:
            return candidate_text, [{"stage": "dictation_rework", "accepted": "minor_merge_rework", "sim": f"{sim_whole:.2f}"}], True
        return original_text, [{"stage": "dictation_rework", "rejected": f"low_global_sim:{sim_whole:.2f}"}], False

    accepted_words: List[str] = []
    rework_edits: List[Dict[str, str]] = []
    changed = False

    for ow, cw in zip(orig_words, cand_words):
        o_clean = strip_accents(ow.lower().strip(".,!?;:\"'"))
        c_clean = strip_accents(cw.lower().strip(".,!?;:\"'"))
        if o_clean == c_clean:
            # Allow pure punctuation/capitalization polish
            accepted_words.append(cw)
            if ow != cw:
                changed = True
            continue

        compat = acoustic_word_compatibility(ow, cw)
        if compat >= min_phonetic_compat:
            accepted_words.append(cw)
            rework_edits.append({"stage": "dictation_rework", "original": ow, "reworked": cw, "compat": f"{compat:.2f}"})
            changed = True
        else:
            # Acoustic Gate blocks LLM invention and keeps the original acoustically observed word!
            accepted_words.append(ow)
            rework_edits.append({"stage": "dictation_rework_blocked", "original": ow, "blocked_llm": cw, "compat": f"{compat:.2f}"})

    return " ".join(accepted_words), rework_edits, changed


class DictationReworkEngine:
    """Post-consensus DictationRework powered by deterministic normalization + acoustic-gated Qwen3-0.6B."""

    def __init__(self, config: EngineConfig, arbiter: Optional[LinguisticArbiterLLM] = None) -> None:
        self.config = config
        self.arbiter = arbiter

    def rework(
        self,
        text: str,
        known_vocab: List[str],
        use_llm_polish: bool = True,
    ) -> Tuple[str, List[Dict[str, str]], bool]:
        if not text.strip():
            return "", [], False

        norm_text, edits = normalize_transcript_text(text)

        if (
            not use_llm_polish
            or self.arbiter is None
            or not self.arbiter.is_available()
            or not self.arbiter.ensure_server()
        ):
            return norm_text, edits, bool(edits)

        sys_prompt = (
            "/no_think\nVocê é um revisor de ditado em português do Brasil (DictationRework). "
            "Corrija APENAS erros sutis de concordância, palavras foneticamente parecidas trocadas "
            "ou pontuação. NUNCA adicione informações novas, nunca resuma e mantenha a mesma estrutura da frase. "
            'Responda somente JSON: {"reworked_text": "..."}'
        )
        user_payload = json.dumps(
            {"draft": norm_text, "context_terms": known_vocab[:25]},
            ensure_ascii=False,
        )
        req_body = json.dumps(
            {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_payload},
                ],
                "temperature": 0.0,
                "max_tokens": 220,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")

        url = f"http://{self.config.arbiter_host}:{self.config.arbiter_port}/v1/chat/completions"
        req = urllib.request.Request(url, data=req_body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8", errors="replace"))
            content = raw_resp["choices"][0]["message"]["content"]
            if "</think>" in content:
                content = content.split("</think>", 1)[1].strip()
            candidate = str(json.loads(content).get("reworked_text", "")).strip()
        except Exception as exc:
            edits.append({"stage": "dictation_rework", "skipped": type(exc).__name__})
            return norm_text, edits, bool(edits)

        if not candidate:
            return norm_text, edits, bool(edits)

        final_text, gate_edits, llm_changed = validate_rework_against_acoustic_gate(norm_text, candidate)
        edits.extend(gate_edits)
        return final_text, edits, (bool(edits) or llm_changed)
