"""Immutable audio ingestion, resampling to 16kHz mono, and SHA-256 provenance."""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.signal as signal
import soundfile as sf

from audio.opus_codec import decode_any_audio_bytes_to_16k


TARGET_SR = 16000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest_audio_file(source_path: Path, runs_dir: Path, segment_id: str | None = None) -> Tuple[str, Path, np.ndarray, str]:
    """Read source audio without modifying it, save an immutable 16kHz raw copy, and return samples.

    Golden Rule: NEVER overwrite or mutate the user's original audio file.
    """
    if not source_path.exists():
        raise FileNotFoundError(f"Audio file not found: {source_path}")

    seg_id = segment_id or uuid.uuid4().hex[:12]
    run_folder = runs_dir / seg_id
    run_folder.mkdir(parents=True, exist_ok=True)

    raw_hash = sha256_file(source_path)
    try:
        samples, sr = sf.read(str(source_path), dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1).astype(np.float32)

        # Remove DC offset cleanly before resampling so low-frequency bias never skews VAD/DRR
        if len(samples) > 0:
            samples = (samples - float(np.mean(samples))).astype(np.float32)

        if sr != TARGET_SR:
            gcd = int(np.gcd(sr, TARGET_SR))
            samples = signal.resample_poly(
                samples, TARGET_SR // gcd, sr // gcd, window=("kaiser", 10.0)
            ).astype(np.float32)
    except Exception:
        samples = decode_any_audio_bytes_to_16k(source_path.read_bytes())

    # Clamp safely without distorting normal speech
    samples = np.clip(samples, -1.0, 1.0)
    preserved_raw_path = run_folder / "raw_16k.wav"
    sf.write(str(preserved_raw_path), samples, TARGET_SR, subtype="PCM_16")
    return seg_id, preserved_raw_path, samples, raw_hash
