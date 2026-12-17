"""Neural Sound Event Detection (SED) via sherpa-onnx Zipformer AudioTagging (527 AudioSet Classes).

Runs in parallel with STT to classify non-speech & environmental audio events:
- music (singing, instruments, background soundtrack)
- phone_ring (telephone bell, ringtone, beep/chime)
- tv_broadcast (television, radio, narration)
- keyboard_clicks (typing, mouse click)
- alarm_or_siren (smoke alarm, siren, buzzer)
- knock_or_door (doorbell, knock, slam)
- fan_or_hvac (mechanical fan, air conditioning)
- speech (human conversation)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.signal as signal
import sherpa_onnx

from engine.schemas import SoundEvent


CATEGORY_KEYWORDS: List[tuple[str, List[str]]] = [
    ("phone_ring", ["telephone", "ringtone", "bell ringing", "dial tone", "busy signal", "ringing", "beep, bleep", "chime"]),
    ("alarm_or_siren", ["alarm", "siren", "smoke detector", "fire alarm", "buzzer", "civil defense"]),
    ("music", ["music", "musical instrument", "guitar", "piano", "drum", "singing", "synthesizer", "orchestra", "hip hop", "rock music", "pop music", "song"]),
    ("keyboard_clicks", ["computer keyboard", "typing", "typewriter", "clicking", "mouse"]),
    ("knock_or_door", ["knock", "doorbell", "door", "slam", "tap"]),
    ("tv_broadcast", ["television", "radio", "narration", "chatter", "crowd", "hubbub"]),
    ("fan_or_hvac", ["mechanical fan", "air conditioning", "ventilation", "white noise", "hum", "mains hum"]),
    ("speech", ["speech", "male speech", "female speech", "conversation", "monologue"]),
]


def map_audioset_label_to_category(raw_label: str) -> str:
    low = raw_label.lower()
    for category, kw_list in CATEGORY_KEYWORDS:
        for kw in kw_list:
            if kw in low:
                return category
    return "ambient_other"


class NeuralSoundEventDetector:
    """Offline/chunked neural audio event tagger backed by sherpa-onnx Zipformer INT8."""

    def __init__(self, model_dir: Path, top_k: int = 5, min_prob: float = 0.12) -> None:
        self.model_dir = model_dir
        self.top_k = top_k
        self.min_prob = min_prob
        self._tagger: sherpa_onnx.AudioTagging | None = None

        onnx_int8 = model_dir / "model.int8.onnx"
        labels_csv = model_dir / "class_labels_indices.csv"
        if onnx_int8.exists() and labels_csv.exists():
            cfg = sherpa_onnx.AudioTaggingConfig(
                model=sherpa_onnx.AudioTaggingModelConfig(
                    zipformer=sherpa_onnx.OfflineZipformerAudioTaggingModelConfig(model=str(onnx_int8)),
                    num_threads=2,
                    debug=False,
                    provider="cpu",
                ),
                labels=str(labels_csv),
                top_k=top_k,
            )
            self._tagger = sherpa_onnx.AudioTagging(cfg)

    def is_available(self) -> bool:
        return self._tagger is not None

    def _detect_tonal_ring_fallback(self, samples_16k: np.ndarray, total_ms: int) -> List[SoundEvent]:
        """High-precision spectral detector for narrowband dual-tone phone rings/beeps (700..2800 Hz)."""
        if len(samples_16k) < 3200:
            return []
        freqs, _, zxx = signal.stft(samples_16k, fs=16000, nperseg=1024, noverlap=512)
        power = np.mean(np.abs(zxx) ** 2, axis=1) + 1e-12
        total_p = float(np.sum(power))
        if total_p < 1e-7:
            return []

        # Check concentration of energy in top 3 narrow spectral lines in ringtone band (650..3000 Hz)
        band_mask = (freqs >= 650.0) & (freqs <= 3000.0)
        band_p = power[band_mask]
        top3 = float(np.sum(np.sort(band_p)[-4:]))
        tonal_concentration = top3 / total_p
        if tonal_concentration >= 0.62:
            return [
                SoundEvent(
                    category="phone_ring",
                    raw_label="Narrowband Tonal Ring/Alert",
                    confidence=round(min(0.96, tonal_concentration), 4),
                    start_ms=0,
                    end_ms=total_ms,
                )
            ]
        return []

    def detect_events(self, samples_16k: np.ndarray, window_sec: float = 2.5) -> List[SoundEvent]:
        sr = 16000
        n = len(samples_16k)
        total_ms = int(round(n * 1000.0 / sr))
        if n < 1600 or float(np.sqrt(np.mean(samples_16k**2))) < 1e-4:
            return []

        events_by_cat: Dict[str, SoundEvent] = {}

        if self._tagger is not None:
            win_samples = max(sr, int(window_sec * sr))
            hop_samples = max(sr, win_samples // 2)
            starts = list(range(0, max(1, n - win_samples + 1), hop_samples))
            if not starts:
                starts = [0]

            for st in starts:
                ed = min(n, st + win_samples)
                chunk = samples_16k[st:ed].astype(np.float32)
                if len(chunk) < 8000:
                    chunk = np.pad(chunk, (0, 8000 - len(chunk)))
                stream = self._tagger.create_stream()
                stream.accept_waveform(sr, chunk.tolist())
                res = self._tagger.compute(stream, top_k=self.top_k)

                s_ms = int(round(st * 1000.0 / sr))
                e_ms = int(round(ed * 1000.0 / sr))
                for item in res:
                    prob = float(item.prob)
                    if prob < self.min_prob:
                        continue
                    cat = map_audioset_label_to_category(item.name)
                    if cat == "ambient_other" and prob < 0.28:
                        continue
                    prev = events_by_cat.get(cat)
                    if prev is None:
                        events_by_cat[cat] = SoundEvent(
                            category=cat,
                            raw_label=item.name,
                            confidence=round(prob, 4),
                            start_ms=s_ms,
                            end_ms=e_ms,
                        )
                    else:
                        prev.end_ms = max(prev.end_ms, e_ms)
                        if prob > prev.confidence:
                            prev.confidence = round(prob, 4)
                            prev.raw_label = item.name

        # Complement with narrowband ringtone/beep check
        for ev in self._detect_tonal_ring_fallback(samples_16k, total_ms):
            if ev.category not in events_by_cat or ev.confidence > events_by_cat[ev.category].confidence:
                events_by_cat[ev.category] = ev

        ordered = sorted(events_by_cat.values(), key=lambda x: x.confidence, reverse=True)
        return ordered
