"""PT-BR Lexical-Contextual Guard (AGI Anti-Nonsense Shield).

Detects non-existent / corrupted BPE pseudo-words (e.g., 'encapitar' -> 'captar',
'arquiteture' -> 'arquitetura', 'quámetro' -> 'parâmetro') using a 35,000-word PT-BR
frequency lexicon (wordfreq) + phonetic skeleton indexing + acoustic compatibility gating.

Golden Rule Preserved:
- Never corrupts registered domain vocabulary, acronyms, or numbers.
- Never replaces a word unless a real PT-BR lexeme has strong phonetic/acoustic compatibility (>= 0.74).
- Flags unresolvable gibberish with lexical_anomaly=True & uncertain=True so downstream AGI is never poisoned.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import wordfreq

from engine.schemas import WordHypothesis
from intelligence.confidence import acoustic_word_compatibility, phonetic_skeleton_ptbr, strip_accents


COMMON_PT_COLLOQUIAL = {
    "pra", "pro", "pros", "pras", "tá", "to", "tô", "né", "cê", "ce", "ocê",
    "uhum", "aham", "tals", "zoado", "zoada", "rapidinho", "certinho", "segundinhos",
    "valeu", "falou", "beleza", "bora", "saquei", "tunado", "tunar", "plugado", "plugar",
    "bagulheira", "bagulho", "muleque", "moleque", "caramba", "caraca", "mano", "véi",
    "vei", "suave", "firmeza", "dahora", "sinistro", "massa", "parada", "eco",
}


def _extract_punct(raw_word: str) -> Tuple[str, str, str]:
    lead = ""
    trail = ""
    s = raw_word
    while s and not s[0].isalnum():
        lead += s[0]
        s = s[1:]
    while s and not s[-1].isalnum():
        trail = s[-1] + trail
        s = s[:-1]
    return lead, s, trail


class PTBRLexicalGuard:
    """Fast phonetic-indexed PT-BR lexicon guard against hallucinated non-words."""

    def __init__(self, lexicon_size: int = 35000) -> None:
        self._lexicon_words: List[str] = wordfreq.top_n_list("pt", lexicon_size)
        self._skeleton_index: Dict[str, List[str]] = defaultdict(list)
        self._norm_set: Set[str] = set()

        for w in self._lexicon_words:
            if len(w) < 2 or not w.isalpha():
                continue
            self._norm_set.add(w.lower())
            skel = phonetic_skeleton_ptbr(w)
            if skel and len(self._skeleton_index[skel]) < 8:
                self._skeleton_index[skel].append(w)

        # Prefix-2 index for near-skeleton phonetic neighbor lookup
        self._prefix_index: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for skel, words in self._skeleton_index.items():
            pref = skel[:2] if len(skel) >= 2 else skel
            self._prefix_index[pref].append((skel, words[0]))

    def is_valid_word(self, core_word: str, domain_terms_lower: Set[str]) -> bool:
        if not core_word:
            return True
        low = core_word.lower()
        if low in domain_terms_lower or low in COMMON_PT_COLLOQUIAL or low in self._norm_set:
            return True
        if any(ch.isdigit() for ch in core_word):
            return True
        # Short acronyms or uppercase proper nouns with high confidence handled by caller
        if len(core_word) <= 3 and core_word.isupper():
            return True

        z_pt = wordfreq.zipf_frequency(low, "pt")
        if z_pt >= 1.65:
            return True
        # Tech English loanwords common in dev speech (runtime, engine, thread, buffer, shader, etc.)
        z_en = wordfreq.zipf_frequency(low, "en")
        if z_en >= 3.2:
            return True

        # Productive PT-BR diminutive / adverbial / plural suffixes over valid stems
        for suf, rep in (("inhos", "o"), ("inhas", "a"), ("inho", "o"), ("inha", "a"), ("mente", "")):
            if low.endswith(suf) and len(low) > len(suf) + 2:
                stem = low[: -len(suf)] + rep
                if wordfreq.zipf_frequency(stem, "pt") >= 2.2:
                    return True
        return False

    def suggest_phonetic_candidates(self, core_word: str, max_cands: int = 4) -> List[Tuple[str, float]]:
        """Find real PT-BR words that are acoustically compatible with the corrupted surface form."""
        import re as _re
        low = core_word.lower()
        if _re.search(r"([bcdfghjklmnpqrstvwxyz])\1+$", low):
            for stripped in (
                _re.sub(r"([bcdfghjklmnpqrstvwxyz])\1+$", "", low),
                _re.sub(r"([bcdfghjklmnpqrstvwxyz])\1+$", r"\1", low),
            ):
                if stripped and (stripped in self._norm_set or wordfreq.zipf_frequency(stripped, "pt") >= 2.0):
                    return [(stripped, 0.94)]

        skel = phonetic_skeleton_ptbr(core_word)
        if not skel:
            return []

        scored: Dict[str, float] = {}
        # 1. Exact phonetic skeleton matches (e.g. 'arquiteture' -> 'arquitetura', 'encapitar' -> 'captar')
        for exact_w in self._skeleton_index.get(skel, []):
            sim = acoustic_word_compatibility(core_word, exact_w)
            freq_bonus = min(0.05, wordfreq.zipf_frequency(exact_w, "pt") * 0.008)
            scored[exact_w] = sim + freq_bonus

        # Also check if spurious 'en'/'a' prefix was glued (e.g. 'encapitar' -> 'captar')
        if len(core_word) >= 6 and core_word.lower().startswith(("en", "em", "in")):
            trimmed = core_word[2:]
            t_skel = phonetic_skeleton_ptbr(trimmed)
            for w in self._skeleton_index.get(t_skel, []):
                sim = acoustic_word_compatibility(trimmed, w) * 0.92
                if sim >= 0.74:
                    scored[w] = max(scored.get(w, 0.0), sim)

        # 2. Same 2-char phonetic prefix + first-vowel-agnostic scan for near misses
        keys_to_scan = {skel[:2]}
        if len(skel) >= 3:
            keys_to_scan.add(skel[1:3])
        for pref in keys_to_scan:
            for cand_skel, top_w in self._prefix_index.get(pref, []):
                if abs(len(cand_skel) - len(skel)) > 2:
                    continue
                sim = acoustic_word_compatibility(core_word, top_w)
                if sim >= 0.74:
                    freq_bonus = min(0.05, wordfreq.zipf_frequency(top_w, "pt") * 0.008)
                    scored[top_w] = max(scored.get(top_w, 0.0), sim + freq_bonus)

        ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
        return [(w, round(min(0.99, sc), 4)) for w, sc in ranked[:max_cands]]

    def inspect_and_adapt(
        self,
        words: List[WordHypothesis],
        domain_terms: List[str],
        auto_adapt_min_compat: float = 0.88,
    ) -> Tuple[List[WordHypothesis], List[Dict[str, str]], List[str]]:
        """Validate every word against PT-BR + domain lexicon; adapt or flag non-existent words."""
        domain_lower: Set[str] = set()
        for t in domain_terms:
            domain_lower.add(t.lower().strip())
            for part in t.lower().split():
                domain_lower.add(part.strip(".,!?;:"))

        updated: List[WordHypothesis] = []
        corrections: List[Dict[str, str]] = []
        anomalies: List[str] = []

        _BPE_MICRO_FIX = {"voê": "você", "voe": "você", "mto": "muito", "pq": "porque"}

        for w in words:
            lead, core, trail = _extract_punct(w.word)
            if not core:
                updated.append(w)
                continue

            # Common BPE dropped-consonant repairs for frequent PT-BR pronouns/words (e.g. 'voê' -> 'você')
            if core.lower() in _BPE_MICRO_FIX and w.calibrated_confidence < 0.85:
                fixed = _BPE_MICRO_FIX[core.lower()]
                if core[0].isupper():
                    fixed = fixed.capitalize()
                cp = w.model_copy(deep=True)
                cp.word = f"{lead}{fixed}{trail}"
                cp.source = "lexical_guard_bpe_fix"
                corrections.append({"from": w.word, "to": cp.word, "compat": "0.95"})
                updated.append(cp)
                continue

            if self.is_valid_word(core, domain_lower):
                updated.append(w)
                continue

            # If capitalized proper noun (not sentence-initial) with very high prob, respect acoustic evidence
            if core[0].isupper() and w.raw_prob >= 0.94 and len(core) >= 4 and not core.lower().endswith(("mm", "nn", "tt", "pp")):
                updated.append(w)
                continue

            cands = self.suggest_phonetic_candidates(core)
            cp = w.model_copy(deep=True)

            if cands and cands[0][1] >= auto_adapt_min_compat:
                best_w, best_score = cands[0]
                if core[0].isupper():
                    best_w = best_w.capitalize()
                new_surface = f"{lead}{best_w}{trail}"
                cp.alternatives.extend([{"word": cand_w, "compat": sc} for cand_w, sc in cands])
                cp.alternatives.append({"word": w.word, "prob": w.calibrated_confidence})
                cp.word = new_surface
                cp.calibrated_confidence = round(min(0.94, w.calibrated_confidence * 0.65 + 0.35 * best_score), 4)
                cp.uncertain = cp.calibrated_confidence < 0.48
                cp.lexical_anomaly = False
                cp.source = "lexical_guard_adapted"
                corrections.append(
                    {"original": w.word, "corrected": new_surface, "compatibility": f"{best_score:.2f}", "source": "lexical_guard"}
                )
            else:
                # Cannot safely repair without inventing -> quarantine as lexical anomaly + uncertain!
                cp.lexical_anomaly = True
                cp.uncertain = True
                cp.calibrated_confidence = round(min(cp.calibrated_confidence, 0.42), 4)
                if cands:
                    cp.alternatives.extend([{"word": cand_w, "compat": sc} for cand_w, sc in cands])
                anomalies.append(w.word)

            updated.append(cp)

        return updated, corrections, anomalies
