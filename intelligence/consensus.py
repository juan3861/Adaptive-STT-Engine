"""Probabilistic Consensus Engine: Confusion Network & ROVER Alignment (hypofuse-inspired).

Aligns word hypotheses from multiple ASR passes, merges split compound terms when
phonetically justified, weights acoustic probabilities without blind majority voting,
and exposes divergence metrics to the Metacognitive Supervisor.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from engine.schemas import ConsensusReport, ConsensusSlot, TranscriptHypothesis, WordHypothesis
from intelligence.confidence import acoustic_word_compatibility, strip_accents


def _clean_token(w: str) -> str:
    return strip_accents(w.lower().strip(".,!?;:\"'()[]{}"))


def coalesce_compound_splits(
    words: List[WordHypothesis], known_terms: List[str]
) -> Tuple[List[WordHypothesis], List[Dict[str, str]]]:
    """Detect adjacent words that were acoustically split by BPE/ASR (e.g., 'Aeter' + 'Mind' -> 'AetherMind')
    ONLY when phonetic compatibility with a known domain term is high (>= 0.78).
    """
    if not words or not known_terms:
        return words, []

    # Prepare normalized single-token and multi-token known terms
    norm_terms = [(term, _clean_token(term.replace(" ", ""))) for term in known_terms if term.strip()]
    out: List[WordHypothesis] = []
    corrections: List[Dict[str, str]] = []
    i = 0
    n = len(words)

    while i < n:
        matched = False
        # Check 2-word coalescing first (e.g. "Aeter Mind" -> "AetherMind", "Voice Run" + "time")
        if i + 1 < n:
            w1, w2 = words[i], words[i + 1]
            joined_raw = f"{w1.word.strip('.,!?;:')} {w2.word.strip('.,!?;:')}"
            joined_compact = _clean_token(w1.word) + _clean_token(w2.word)
            trailing_punct = ""
            if w2.word and w2.word[-1] in ".,!?;:":
                trailing_punct = w2.word[-1]

            best_term = None
            best_sim = 0.0
            for canonical, canonical_compact in norm_terms:
                sim = acoustic_word_compatibility(joined_compact, canonical_compact)
                if sim >= 0.80 and sim > best_sim:
                    best_sim = sim
                    best_term = canonical

            if best_term is not None and joined_raw != best_term:
                combined_prob = round(min(0.98, max(w1.calibrated_confidence, w2.calibrated_confidence) * best_sim + 0.08), 4)
                out.append(
                    WordHypothesis(
                        word=best_term + trailing_punct,
                        start_ms=w1.start_ms,
                        end_ms=w2.end_ms,
                        raw_prob=round((w1.raw_prob + w2.raw_prob) * 0.5, 4),
                        calibrated_confidence=combined_prob,
                        uncertain=False,
                        alternatives=[{"word": joined_raw, "prob": round((w1.raw_prob + w2.raw_prob) * 0.5, 4)}],
                        source="acoustic_vocabulary_coalesce",
                    )
                )
                corrections.append({"original": joined_raw, "corrected": best_term, "compatibility": f"{best_sim:.2f}"})
                i += 2
                matched = True

        if not matched:
            # Check single-word phonetic anchoring against domain vocabulary ONLY if confidence < 0.88
            w = words[i]
            w_clean = _clean_token(w.word)
            trailing_punct = w.word[-1] if (w.word and w.word[-1] in ".,!?;:") else ""
            best_term = None
            best_sim = 0.0
            if len(w_clean) >= 4 and w.calibrated_confidence < 0.88:
                for canonical, canonical_compact in norm_terms:
                    if " " in canonical.strip():
                        continue
                    sim = acoustic_word_compatibility(w_clean, canonical_compact)
                    if sim >= 0.82 and sim > best_sim:
                        best_sim = sim
                        best_term = canonical

            if best_term is not None and w.word.strip(".,!?;:") != best_term:
                boosted = round(min(0.97, w.calibrated_confidence * 0.6 + 0.4 * best_sim), 4)
                cp = w.model_copy(deep=True)
                cp.alternatives.append({"word": w.word, "prob": w.calibrated_confidence})
                cp.word = best_term + trailing_punct
                cp.calibrated_confidence = boosted
                cp.uncertain = boosted < 0.48
                cp.source = "acoustic_vocabulary_anchor"
                out.append(cp)
                corrections.append({"original": w.word, "corrected": cp.word, "compatibility": f"{best_sim:.2f}"})
            else:
                out.append(w)
            i += 1

    return out, corrections


def align_word_sequences(
    seq_a: List[WordHypothesis], seq_b: List[WordHypothesis]
) -> List[Tuple[Optional[WordHypothesis], Optional[WordHypothesis]]]:
    """Align two word sequences via phonetic Needleman-Wunsch dynamic programming."""
    n, m = len(seq_a), len(seq_b)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]  # 0=diag, 1=up(del A), 2=left(ins B)

    gap_penalty = -0.45
    for i in range(1, n + 1):
        dp[i][0] = i * gap_penalty
        back[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j * gap_penalty
        back[0][j] = 2

    for i in range(1, n + 1):
        wa = seq_a[i - 1]
        for j in range(1, m + 1):
            wb = seq_b[j - 1]
            sim = acoustic_word_compatibility(wa.word, wb.word)
            match_score = (sim * 1.4) - 0.4  # +1.0 exact match, negative if unrelated
            s_diag = dp[i - 1][j - 1] + match_score
            s_up = dp[i - 1][j] + gap_penalty
            s_left = dp[i][j - 1] + gap_penalty

            if s_diag >= s_up and s_diag >= s_left:
                dp[i][j] = s_diag
                back[i][j] = 0
            elif s_up >= s_left:
                dp[i][j] = s_up
                back[i][j] = 1
            else:
                dp[i][j] = s_left
                back[i][j] = 2

    aligned: List[Tuple[Optional[WordHypothesis], Optional[WordHypothesis]]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = back[i][j]
        if i > 0 and j > 0 and move == 0:
            aligned.append((seq_a[i - 1], seq_b[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            aligned.append((seq_a[i - 1], None))
            i -= 1
        else:
            aligned.append((None, seq_b[j - 1]))
            j -= 1

    aligned.reverse()
    return aligned


class ProbabilisticConsensusEngine:
    """Builds a Confusion Network over hypotheses and computes acoustically-grounded consensus."""

    def __init__(self, uncertain_threshold: float = 0.48, min_insertion_prob: float = 0.62) -> None:
        self.uncertain_threshold = uncertain_threshold
        self.min_insertion_prob = min_insertion_prob

    def fuse(self, hypotheses: List[TranscriptHypothesis]) -> ConsensusReport:
        if not hypotheses:
            return ConsensusReport(merged_text="", slots=[], overall_confidence=0.0)

        if len(hypotheses) == 1:
            h = hypotheses[0]
            slots = [
                ConsensusSlot(
                    position=idx,
                    chosen_word=w.word,
                    start_ms=w.start_ms,
                    end_ms=w.end_ms,
                    acoustic_support=w.raw_prob,
                    calibrated_confidence=w.calibrated_confidence,
                    uncertain=w.uncertain,
                    candidates=[{"word": w.word, "confidence": w.calibrated_confidence, "source": w.source}],
                    rationale="single_pass",
                )
                for idx, w in enumerate(h.words)
            ]
            overall = sum(s.calibrated_confidence for s in slots) / len(slots) if slots else 0.0
            return ConsensusReport(
                merged_text=" ".join(s.chosen_word for s in slots),
                slots=slots,
                overall_confidence=round(overall, 4),
                divergence_ratio=0.0,
                has_low_confidence_spans=any(s.uncertain for s in slots),
            )

        # Pairwise Confusion Network alignment between Primary (H0) and Secondary/Clean (H1)
        h0, h1 = hypotheses[0], hypotheses[1]
        if not h0.words and h1.words:
            return self.fuse([h1])
        if not h1.words and h0.words:
            return self.fuse([h0])
        pairs = align_word_sequences(h0.words, h1.words)

        slots: List[ConsensusSlot] = []
        divergent_count = 0
        pos = 0

        for wa, wb in pairs:
            if wa is not None and wb is not None:
                sim = acoustic_word_compatibility(wa.word, wb.word)
                cands: List[Dict[str, Any]] = [
                    {"word": wa.word, "confidence": wa.calibrated_confidence, "raw_prob": wa.raw_prob, "source": wa.source},
                    {"word": wb.word, "confidence": wb.calibrated_confidence, "raw_prob": wb.raw_prob, "source": wb.source},
                ]
                if _clean_token(wa.word) == _clean_token(wb.word):
                    # Exact lexical agreement across orthogonal architectures -> inherit real acoustic logprob + orthogonal boost
                    # Prefer H0's clean PT-BR capitalization/punctuation when H0 is Parakeet, else longer accented form
                    if "parakeet" in wa.source:
                        chosen = wa if len(wa.word) >= len(wb.word) else wb
                    else:
                        chosen = wb if len(wb.word) >= len(wa.word) else wa
                    # Both Parakeet (ys_log_probs) and Whisper (token probs) now expose real acoustic logprobs -> geometric MBR blend
                    real_acoustic = (wa.raw_prob * wb.raw_prob) ** 0.5 if (wa.raw_prob > 0 and wb.raw_prob > 0) else max(wa.raw_prob, wb.raw_prob)
                    boosted = min(0.994, 1.0 - (1.0 - wa.calibrated_confidence) * (1.0 - wb.calibrated_confidence) * 0.45)
                    final_conf = round(min(boosted, max(real_acoustic + 0.16, 0.92) if real_acoustic >= 0.70 else real_acoustic + 0.18), 4)
                    slots.append(
                        ConsensusSlot(
                            position=pos,
                            chosen_word=chosen.word,
                            start_ms=min(wa.start_ms, wb.start_ms) if (wa.start_ms and wb.start_ms) else max(wa.start_ms, wb.start_ms),
                            end_ms=max(wa.end_ms, wb.end_ms),
                            acoustic_support=round(real_acoustic, 4),
                            calibrated_confidence=final_conf,
                            uncertain=final_conf < self.uncertain_threshold,
                            candidates=cands,
                            rationale="dual_orthogonal_agreement",
                        )
                    )
                else:
                    divergent_count += 1
                    # MBR Log-Likelihood Tie-Break + PT-BR Diminutive Protection:
                    h0_collapsed = (wa.calibrated_confidence < 0.45) or (wa.lexical_anomaly and not wb.lexical_anomaly)
                    wa_clean, wb_clean = _clean_token(wa.word), _clean_token(wb.word)
                    is_diminutive_upgrade = (
                        "parakeet" in wa.source
                        and "whisper" in wb.source
                        and wb.raw_prob >= 0.80
                        and wb_clean.endswith(("inho", "inha", "inhos", "inhas"))
                        and sim >= 0.65
                    )
                    mbr_h1_stronger = (
                        wb.raw_prob > wa.raw_prob + 0.18
                        and wb.calibrated_confidence > wa.calibrated_confidence + 0.12
                        and not wb.lexical_anomaly
                    )
                    if is_diminutive_upgrade or mbr_h1_stronger:
                        winner = wb
                    elif h0_collapsed and wb.calibrated_confidence >= wa.calibrated_confidence:
                        winner = wb
                    else:
                        winner = wa
                    penalty = 1.0 - 0.18 * (1.0 - sim)
                    final_conf = round(max(0.05, winner.calibrated_confidence * penalty), 4)
                    slots.append(
                        ConsensusSlot(
                            position=pos,
                            chosen_word=winner.word,
                            start_ms=wa.start_ms or wb.start_ms,
                            end_ms=max(wa.end_ms, wb.end_ms),
                            acoustic_support=round(wb.raw_prob if "whisper" in wb.source else winner.raw_prob, 4),
                            calibrated_confidence=final_conf,
                            uncertain=final_conf < self.uncertain_threshold,
                            candidates=cands,
                            rationale="divergent_needs_tiebreak",
                        )
                    )
                pos += 1
            else:
                # Deletion / Insertion guard:
                # Retain primary H0 tokens unless very weak (< 0.45); require strong proof (>= 0.78) for solo secondary insertions!
                divergent_count += 1
                solo = wa if wa is not None else wb
                assert solo is not None
                min_req = 0.45 if wa is not None else max(0.78, self.min_insertion_prob)
                if solo.calibrated_confidence >= min_req:
                    penalized = round(solo.calibrated_confidence * 0.85, 4)
                    slots.append(
                        ConsensusSlot(
                            position=pos,
                            chosen_word=solo.word,
                            start_ms=solo.start_ms,
                            end_ms=solo.end_ms,
                            acoustic_support=solo.raw_prob,
                            calibrated_confidence=penalized,
                            uncertain=penalized < self.uncertain_threshold,
                            candidates=[
                                {
                                    "word": solo.word,
                                    "confidence": solo.calibrated_confidence,
                                    "raw_prob": solo.raw_prob,
                                    "source": solo.source,
                                },
                                {"word": "<eps>", "confidence": 0.0, "raw_prob": 0.0, "source": "gap"},
                            ],
                            rationale="retained_strong_solo_token",
                        )
                    )
                    pos += 1
                # Otherwise drop weak uncorroborated insertion (prevents hallucinated noise words!)

        total_aligned = max(1, len(pairs))
        div_ratio = round(divergent_count / float(total_aligned), 4)
        overall = sum(s.calibrated_confidence for s in slots) / len(slots) if slots else 0.0
        return ConsensusReport(
            merged_text=" ".join(s.chosen_word for s in slots),
            slots=slots,
            overall_confidence=round(overall, 4),
            divergence_ratio=div_ratio,
            has_low_confidence_spans=any(
                s.uncertain or s.rationale in ("divergent_hypothesis", "divergent_needs_tiebreak") for s in slots
            ),
        )

    @staticmethod
    def extract_divergent_spans(
        report: ConsensusReport, max_spans: int = 3
    ) -> List[Tuple[List[int], int, int]]:
        """Group nearby divergent slots into compact micro-spans [(slot_indices, start_ms, end_ms)]."""
        div_slots = [
            (idx, s)
            for idx, s in enumerate(report.slots)
            if s.rationale == "divergent_needs_tiebreak" and len(s.candidates) >= 2
        ]
        if not div_slots:
            return []

        groups: List[Tuple[List[int], int, int]] = []
        for idx, s in div_slots:
            # Skip benign punctuation/spoken-number equivalence like 'pra' vs 'para' or '30' vs 'trinta'
            c0 = _clean_token(str(s.candidates[0].get("word", "")))
            c1 = _clean_token(str(s.candidates[1].get("word", "")))
            if {c0, c1} in ({"pra", "para"}, {"ta", "esta"}, {"to", "estou"}, {"pro", "para"}, {"30", "trinta"}, {"10", "dez"}):
                continue
            s_ms = s.start_ms
            e_ms = max(s.end_ms, s.start_ms + 300)
            if groups and s_ms <= groups[-1][2] + 1500:
                groups[-1][0].append(idx)
                groups[-1] = (groups[-1][0], groups[-1][1], max(groups[-1][2], e_ms))
            else:
                groups.append(([idx], s_ms, e_ms))
        return groups[:max_spans]

    def resolve_divergences_with_third_judge(
        self,
        report: ConsensusReport,
        slot_indices: List[int],
        third_hyp: TranscriptHypothesis,
    ) -> Tuple[ConsensusReport, int]:
        """Apply 3-architecture 2-vs-1 tie-breaker vote from Distil-Whisper PT-BR on divergent slots."""
        if not third_hyp.words or not slot_indices:
            return report, 0

        third_tokens = [(w.word, _clean_token(w.word)) for w in third_hyp.words]
        resolved_count = 0

        for idx in slot_indices:
            if idx >= len(report.slots):
                continue
            slot = report.slots[idx]
            if len(slot.candidates) < 2:
                continue
            w0 = str(slot.candidates[0].get("word", ""))
            w1 = str(slot.candidates[1].get("word", ""))
            c0, c1 = _clean_token(w0), _clean_token(w1)
            if not c0 or not c1:
                continue

            # Find best matching word in 3rd judge hypothesis
            best_t_word = ""
            best_match_side = -1  # 0 -> agrees with H0, 1 -> agrees with H1, 2 -> novel specialist match
            best_score = 0.0

            for tw_raw, tw_clean in third_tokens:
                if not tw_clean:
                    continue
                if tw_clean == c1:
                    best_t_word = tw_raw
                    best_match_side = 1
                    best_score = 1.0
                    break
                if tw_clean == c0:
                    best_t_word = tw_raw
                    best_match_side = 0
                    best_score = 1.0
                    break
                s0 = acoustic_word_compatibility(tw_clean, c0)
                s1 = acoustic_word_compatibility(tw_clean, c1)
                if max(s0, s1) > best_score and max(s0, s1) >= 0.72:
                    best_score = max(s0, s1)
                    best_t_word = tw_raw
                    best_match_side = 1 if s1 > s0 + 0.05 else (0 if s0 > s1 + 0.05 else 2)

            if not best_t_word:
                continue

            slot.candidates.append(
                {
                    "word": best_t_word,
                    "confidence": 0.90,
                    "raw_prob": 0.90,
                    "source": third_hyp.adapter_name,
                }
            )

            # Preserve original trailing punctuation from slot.chosen_word
            trail = slot.chosen_word[-1] if (slot.chosen_word and slot.chosen_word[-1] in ".,!?;:") else ""
            if best_match_side == 1:
                base = w1.rstrip(".,!?;:")
                slot.chosen_word = base + trail
                slot.calibrated_confidence = round(min(0.97, max(slot.calibrated_confidence, 0.94)), 4)
                slot.uncertain = False
                slot.rationale = "tri_arch_vote_2v1_h1"
                resolved_count += 1
            elif best_match_side == 0:
                base = w0.rstrip(".,!?;:")
                slot.chosen_word = base + trail
                slot.calibrated_confidence = round(min(0.97, max(slot.calibrated_confidence, 0.94)), 4)
                slot.uncertain = False
                slot.rationale = "tri_arch_vote_2v1_h0"
                resolved_count += 1
            elif best_match_side == 2:
                # 3rd PT-BR specialist produced a phonetically compatible refinement (e.g. diminutive)
                base = best_t_word.rstrip(".,!?;:")
                slot.chosen_word = base + trail
                slot.calibrated_confidence = 0.91
                slot.uncertain = False
                slot.rationale = "tri_arch_specialist_ptbr"
                resolved_count += 1

        report.merged_text = " ".join(s.chosen_word for s in report.slots)
        if report.slots:
            report.overall_confidence = round(
                sum(s.calibrated_confidence for s in report.slots) / len(report.slots), 4
            )
        report.has_low_confidence_spans = any(s.uncertain for s in report.slots)
        return report, resolved_count
