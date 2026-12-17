"""Validated Error Memory (SQLite): Progressive Adaptation Without Full Model Retraining.

Stores recurring ASR mistakes confirmed by acoustic evidence or user feedback, along with
the acoustic environment (clean, fan, TV, SNR) in which they occur.
"""
from __future__ import annotations

from contextlib import closing
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from engine.schemas import WordHypothesis
from intelligence.confidence import acoustic_word_compatibility, strip_accents


def _norm_phrase(s: str) -> str:
    return " ".join(strip_accents(s.lower().strip(".,!?;:\"'()[]{}")).split())


class ValidatedErrorMemory:
    """SQLite WAL-backed + in-memory cached memory of confirmed 1/2/3-gram transcription errors."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / "error_memory.sqlite3"
        self._lock = threading.Lock()
        self._cache: Optional[Dict[str, Tuple[str, float, int]]] = None
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(str(self.db_path), timeout=5.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS validated_errors (
                    norm_wrong TEXT NOT NULL,
                    canonical_right TEXT NOT NULL,
                    environment TEXT NOT NULL DEFAULT 'any',
                    min_snr_db REAL NOT NULL DEFAULT 0.0,
                    acoustic_compat REAL NOT NULL,
                    confirmations INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (norm_wrong, canonical_right)
                )
                """
            )
            conn.commit()

    def record_correction(
        self,
        wrong_surface: str,
        validated_right: str,
        environment: str = "any",
        snr_db: float = 15.0,
    ) -> bool:
        """Record a validated correction ONLY if acoustically plausible (>= 0.52 compatibility)."""
        nw = _norm_phrase(wrong_surface)
        cr = validated_right.strip()
        if not nw or not cr or nw == _norm_phrase(cr):
            return False

        compat = acoustic_word_compatibility(nw.replace(" ", ""), _norm_phrase(cr).replace(" ", ""))
        if compat < 0.52:
            # Reject arbitrary semantic rewrites that violate acoustic reality
            return False

        now = time.time()
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            row = conn.execute(
                "SELECT confirmations FROM validated_errors WHERE norm_wrong = ? AND canonical_right = ?",
                (nw, cr),
            ).fetchone()
            if row:
                conn.execute(
                    """
                    UPDATE validated_errors
                    SET confirmations = confirmations + 1,
                        environment = ?,
                        min_snr_db = MIN(min_snr_db, ?),
                        updated_at = ?
                    WHERE norm_wrong = ? AND canonical_right = ?
                    """,
                    (environment, snr_db, now, nw, cr),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO validated_errors
                    (norm_wrong, canonical_right, environment, min_snr_db, acoustic_compat, confirmations, updated_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?)
                    """,
                    (nw, cr, environment, snr_db, compat, now),
                )
            conn.commit()
        with self._lock:
            self._cache = None
        return True

    def list_entries(self) -> List[Dict[str, object]]:
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            rows = conn.execute(
                "SELECT norm_wrong, canonical_right, environment, acoustic_compat, confirmations "
                "FROM validated_errors ORDER BY confirmations DESC, acoustic_compat DESC"
            ).fetchall()
        return [
            {
                "wrong": r[0],
                "right": r[1],
                "environment": r[2],
                "acoustic_compat": r[3],
                "confirmations": r[4],
            }
            for r in rows
        ]

    def _get_lookup(self) -> Dict[str, Tuple[str, float, int]]:
        with self._lock:
            if self._cache is not None:
                return self._cache
            entries = self.list_entries()
            lookup: Dict[str, Tuple[str, float, int]] = {}
            for e in entries:
                w_key = str(e["wrong"])
                if w_key not in lookup:
                    lookup[w_key] = (str(e["right"]), float(e["acoustic_compat"]), int(e["confirmations"]))
            self._cache = lookup
            return lookup

    def apply_memory(self, words: List[WordHypothesis]) -> Tuple[List[WordHypothesis], List[Dict[str, str]]]:
        """Apply validated 1-gram, 2-gram, and 3-gram acoustic error corrections from RAM cache."""
        if not words:
            return words, []
        lookup = self._get_lookup()
        if not lookup:
            return words, []

        out: List[WordHypothesis] = []
        applied: List[Dict[str, str]] = []
        i = 0
        n = len(words)

        while i < n:
            matched_ngram = False
            # Check 3-gram then 2-gram phrases first (e.g. "voz run time" -> "Voice Runtime")
            for k in (3, 2):
                if i + k <= n:
                    slice_w = words[i : i + k]
                    ng_key = " ".join(_norm_phrase(w.word) for w in slice_w)
                    if ng_key in lookup and min(w.raw_prob for w in slice_w) < 0.96:
                        right_str, compat, conf_cnt = lookup[ng_key]
                        last_w = slice_w[-1]
                        punct = last_w.word[-1] if (last_w.word and last_w.word[-1] in ".,!?;:") else ""
                        orig_joined = " ".join(w.word for w in slice_w)
                        avg_raw = round(sum(w.raw_prob for w in slice_w) / k, 4)
                        max_cal = max(w.calibrated_confidence for w in slice_w)
                        merged_conf = round(min(0.98, max_cal * 0.8 + 0.2 * compat), 4)
                        out.append(
                            WordHypothesis(
                                word=right_str + punct,
                                start_ms=slice_w[0].start_ms,
                                end_ms=last_w.end_ms,
                                raw_prob=avg_raw,
                                calibrated_confidence=merged_conf,
                                uncertain=False,
                                alternatives=[{"word": orig_joined, "prob": max_cal}],
                                source=f"validated_error_memory(n={conf_cnt})",
                            )
                        )
                        applied.append({"original": orig_joined, "corrected": right_str + punct, "source": "error_memory"})
                        i += k
                        matched_ngram = True
                        break
            if matched_ngram:
                continue

            uni_key = _norm_phrase(words[i].word)
            if uni_key in lookup and words[i].raw_prob < 0.95:
                right_str, compat, conf_cnt = lookup[uni_key]
                w = words[i].model_copy(deep=True)
                punct = w.word[-1] if (w.word and w.word[-1] in ".,!?;:") else ""
                applied.append({"original": w.word, "corrected": right_str + punct, "source": "error_memory"})
                w.alternatives.append({"word": w.word, "prob": w.calibrated_confidence})
                w.word = right_str + punct
                w.calibrated_confidence = round(min(0.97, w.calibrated_confidence * 0.75 + 0.25 * compat), 4)
                w.uncertain = w.calibrated_confidence < 0.48
                w.source = f"validated_error_memory(n={conf_cnt})"
                out.append(w)
            else:
                out.append(words[i])
            i += 1

        return out, applied
