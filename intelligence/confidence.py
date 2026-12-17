"""Confidence Calibration (Isotonic Piecewise + Acoustic Priors) & Whisper Hallucination Guard."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import List, Optional, Tuple

from engine.schemas import AudioMetadata, NoiseEnvironment, WordHypothesis


HALLUCINATION_PATTERNS = [
    r"legendas?\s+pela\s+comunidade",
    r"obrigado\s+por\s+assistir",
    r"inscreva-se\s+no\s+canal",
    r"amara\.org",
    r"subtitles?\s+by",
    r"transcri[çc][ãa]o\s+por",
]

# Default empirical piecewise monotonic (isotonic) calibration knots: (raw_score, calibrated_empirical_acc)
DEFAULT_ISOTONIC_KNOTS: List[Tuple[float, float]] = [
    (0.00, 0.01),
    (0.20, 0.18),
    (0.40, 0.42),
    (0.60, 0.66),
    (0.75, 0.82),
    (0.88, 0.92),
    (0.96, 0.975),
    (1.00, 0.995),
]


def apply_isotonic_curve(p: float, knots: List[Tuple[float, float]] = DEFAULT_ISOTONIC_KNOTS) -> float:
    p_clamped = max(0.0, min(1.0, p))
    for i in range(len(knots) - 1):
        x0, y0 = knots[i]
        x1, y1 = knots[i + 1]
        if x0 <= p_clamped <= x1:
            t = (p_clamped - x0) / max(1e-8, (x1 - x0))
            return y0 + t * (y1 - y0)
    return p_clamped


def load_isotonic_knots(calibration_file: Optional[Path]) -> List[Tuple[float, float]]:
    if calibration_file is not None and calibration_file.exists():
        try:
            data = json.loads(calibration_file.read_text(encoding="utf-8"))
            pts = [(float(k[0]), float(k[1])) for k in data.get("knots", [])]
            if len(pts) >= 3:
                return sorted(pts, key=lambda x: x[0])
        except Exception:
            pass
    return DEFAULT_ISOTONIC_KNOTS


def fit_and_save_isotonic_knots(
    pairs_conf_correct: List[Tuple[float, int]], output_file: Path
) -> List[Tuple[float, float]]:
    """Pool-Adjacent-Violators (PAVA) isotonic calibration fit from empirical (score, is_correct) pairs."""
    if len(pairs_conf_correct) < 6:
        knots = DEFAULT_ISOTONIC_KNOTS
    else:
        sorted_p = sorted(pairs_conf_correct, key=lambda x: x[0])
        # Group into 6 quantile bins and enforce monotonicity via PAVA
        n = len(sorted_p)
        bins = 6
        xs: List[float] = []
        ys: List[float] = []
        ws: List[int] = []
        for b in range(bins):
            s = (b * n) // bins
            e = ((b + 1) * n) // bins
            chunk = sorted_p[s:e]
            if not chunk:
                continue
            xs.append(sum(c[0] for c in chunk) / len(chunk))
            ys.append(sum(c[1] for c in chunk) / len(chunk))
            ws.append(len(chunk))

        # PAVA monotonic pooling
        i = 0
        while i < len(ys) - 1:
            if ys[i] > ys[i + 1]:
                tot_w = ws[i] + ws[i + 1]
                ys[i] = (ys[i] * ws[i] + ys[i + 1] * ws[i + 1]) / tot_w
                xs[i] = (xs[i] * ws[i] + xs[i + 1] * ws[i + 1]) / tot_w
                ws[i] = tot_w
                del ys[i + 1]
                del xs[i + 1]
                del ws[i + 1]
                if i > 0:
                    i -= 1
            else:
                i += 1
        knots = [(0.0, 0.01)] + [(round(x, 4), round(max(0.02, min(0.995, y)), 4)) for x, y in zip(xs, ys)] + [(1.0, 0.995)]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps({"knots": knots, "samples": len(pairs_conf_correct)}, indent=2), encoding="utf-8")
    return knots


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def phonetic_skeleton_ptbr(word: str) -> str:
    """Map PT-BR + tech English words to an approximate phonetic skeleton for acoustic compatibility checks."""
    s = strip_accents(word.lower().strip(".,!?;:\"'()[]{}-_"))
    if not s:
        return ""
    replacements = [
        ("th", "t"),
        ("ph", "f"),
        ("ch", "x"),
        ("sh", "x"),
        ("lh", "li"),
        ("nh", "ni"),
        ("qu", "k"),
        ("gu", "g"),
        ("ss", "s"),
        ("rr", "r"),
        ("ce", "se"),
        ("ci", "si"),
        ("ge", "je"),
        ("gi", "ji"),
        ("ca", "ka"),
        ("co", "ko"),
        ("cu", "ku"),
        ("z", "s"),
        ("w", "v"),
        ("y", "i"),
        ("h", ""),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    collapsed = [s[0]] if s else []
    for ch in s[1:]:
        if ch != collapsed[-1]:
            collapsed.append(ch)
    return "".join(collapsed)


try:
    from rapidfuzz.distance import Levenshtein as _rf_lev  # type: ignore
except Exception:
    _rf_lev = None


def levenshtein_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    if _rf_lev is not None:
        return float(_rf_lev.normalized_similarity(a, b))
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, lb + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return max(0.0, 1.0 - dp[lb] / float(max(la, lb)))


def acoustic_word_compatibility(w1: str, w2: str) -> float:
    c1 = strip_accents(w1.lower().strip(".,!?;:\"'()[]{}"))
    c2 = strip_accents(w2.lower().strip(".,!?;:\"'()[]{}"))
    if not c1 or not c2:
        return 0.0
    if c1 == c2:
        return 1.0
    surf_sim = levenshtein_similarity(c1, c2)
    phon_sim = levenshtein_similarity(phonetic_skeleton_ptbr(c1), phonetic_skeleton_ptbr(c2))
    return round(0.4 * surf_sim + 0.6 * phon_sim, 4)


def is_hallucinated_phrase(text: str) -> bool:
    norm = text.strip().lower()
    if not norm:
        return False
    for pat in HALLUCINATION_PATTERNS:
        if re.search(pat, norm):
            return True
    tokens = [t.strip(".,!?") for t in norm.split() if t.strip(".,!?")]
    if len(tokens) >= 5:
        run = 1
        for i in range(1, len(tokens)):
            if tokens[i] == tokens[i - 1]:
                run += 1
                if run >= 5:
                    return True
            else:
                run = 1
    return False


def calibrate_hypothesis_words(
    words: List[WordHypothesis],
    full_text: str,
    audio_meta: AudioMetadata,
    uncertain_threshold: float = 0.48,
    calibration_file: Optional[Path] = None,
) -> List[WordHypothesis]:
    """Calibrate raw decoder probabilities via isotonic curve + acoustic SNR & speaker priors."""
    hallucinated = is_hallucinated_phrase(full_text)
    knots = load_isotonic_knots(calibration_file)

    snr = audio_meta.estimated_snr_db
    if audio_meta.environment == NoiseEnvironment.SILENCE:
        env_factor = 0.05
    elif snr >= 20.0:
        env_factor = 1.0
    elif snr >= 12.0:
        env_factor = 0.94
    elif snr >= 6.0:
        env_factor = 0.85
    else:
        env_factor = 0.74

    if audio_meta.competing_speaker_detected:
        env_factor *= 0.90

    calibrated: List[WordHypothesis] = []
    for w in words:
        cp = w.model_copy(deep=True)
        if hallucinated:
            cp.calibrated_confidence = 0.05
            cp.uncertain = True
        else:
            iso = apply_isotonic_curve(cp.raw_prob, knots)
            scaled = iso * env_factor
            cp.calibrated_confidence = round(max(0.01, min(0.995, scaled)), 4)
            cp.uncertain = cp.calibrated_confidence < uncertain_threshold
        calibrated.append(cp)
    return calibrated
