"""Perceptual Speech Quality Assessment — Microsoft DNSMOS P.835 & AECMOS ONNX.

Runs non-intrusive ITU-T P.835 speech quality estimation (`sig_bak_ovr.onnx`: SIG, BAK, OVR
from 1.0 to 5.0) and echo cancellation perceptual scoring (`aecmos_1668423760.onnx`:
echo_mos, deg_mos) directly on 16 kHz float32 PCM in RAM (`< 25 ms`).
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import threading
import time
from typing import Optional

import numpy as np
import onnxruntime as ort


@dataclass
class DNSMOSResult:
    sig: float
    bak: float
    ovr: float
    latency_ms: float


@dataclass
class AECMOSResult:
    echo_mos: float
    deg_mos: float
    latency_ms: float


class NeuralAudioQualityAssessor:
    """Thread-safe lazy ONNX assessor for DNSMOS P.835 and Microsoft AECMOS."""

    DNSMOS_LEN = 144160  # 9.01s @ 16 kHz required by sig_bak_ovr.onnx

    def __init__(
        self,
        dnsmos_path: Optional[Path] = None,
        aecmos_path: Optional[Path] = None,
        idle_unload_sec: float = 240.0,
    ) -> None:
        self._dnsmos_path = dnsmos_path
        self._aecmos_path = aecmos_path
        self._idle_unload_sec = idle_unload_sec
        self._lock = threading.Lock()
        self._dns_sess: Optional[ort.InferenceSession] = None
        self._aec_sess: Optional[ort.InferenceSession] = None
        self._evict_timer: Optional[threading.Timer] = None
        self._dns_failed_until: float = 0.0
        self._aec_failed_until: float = 0.0

    def is_dnsmos_available(self) -> bool:
        return (
            time.monotonic() >= self._dns_failed_until
            and self._dnsmos_path is not None
            and self._dnsmos_path.exists()
        )

    def is_aecmos_available(self) -> bool:
        return (
            time.monotonic() >= self._aec_failed_until
            and self._aecmos_path is not None
            and self._aecmos_path.exists()
        )

    def _schedule_unload_locked(self) -> None:
        if self._evict_timer is not None:
            self._evict_timer.cancel()
        if self._idle_unload_sec > 0:
            t = threading.Timer(self._idle_unload_sec, self.unload)
            t.daemon = True
            t.start()
            self._evict_timer = t

    def unload(self) -> None:
        with self._lock:
            if self._evict_timer is not None:
                self._evict_timer.cancel()
                self._evict_timer = None
            changed = (self._dns_sess is not None) or (self._aec_sess is not None)
            self._dns_sess = None
            self._aec_sess = None
            if changed:
                gc.collect()

    def _ensure_dns_locked(self) -> Optional[ort.InferenceSession]:
        if self._dns_sess is not None:
            self._schedule_unload_locked()
            return self._dns_sess
        if not self.is_dnsmos_available():
            return None
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            self._dns_sess = ort.InferenceSession(str(self._dnsmos_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._schedule_unload_locked()
            return self._dns_sess
        except Exception:
            self._dns_failed_until = time.monotonic() + 60.0
            return None

    def _ensure_aec_locked(self) -> Optional[ort.InferenceSession]:
        if self._aec_sess is not None:
            self._schedule_unload_locked()
            return self._aec_sess
        if not self.is_aecmos_available():
            return None
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._aec_sess = ort.InferenceSession(str(self._aecmos_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._schedule_unload_locked()
            return self._aec_sess
        except Exception:
            self._aec_failed_until = time.monotonic() + 60.0
            return None

    def score_dnsmos(self, samples_16k: np.ndarray) -> Optional[DNSMOSResult]:
        if len(samples_16k) < 1600:
            return None
        y = np.ascontiguousarray(samples_16k, dtype=np.float32)
        if len(y) < self.DNSMOS_LEN:
            reps = int(np.ceil(self.DNSMOS_LEN / len(y)))
            y = np.tile(y, reps)[: self.DNSMOS_LEN]
        else:
            y = y[: self.DNSMOS_LEN]

        # Standard DNSMOS expects audio scaled safely within [-1, 1]
        inp = y[None, :].astype(np.float32)
        with self._lock:
            sess = self._ensure_dns_locked()
            if sess is None:
                return None
            t0 = time.perf_counter()
            out = sess.run(None, {"input_1": inp})[0][0]
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._schedule_unload_locked()

        # sig_bak_ovr.onnx outputs [SIG, BAK, OVR]
        sig = round(float(np.clip(out[0], 1.0, 5.0)), 3)
        bak = round(float(np.clip(out[1], 1.0, 5.0)), 3)
        ovr = round(float(np.clip(out[2], 1.0, 5.0)), 3)
        return DNSMOSResult(sig=sig, bak=bak, ovr=ovr, latency_ms=lat_ms)

    def score_aecmos(
        self,
        far_16k: np.ndarray,
        near_16k: np.ndarray,
        enhanced_16k: np.ndarray,
        max_sec: float = 3.0,
    ) -> Optional[AECMOSResult]:
        n_samp = min(len(far_16k), len(near_16k), len(enhanced_16k), int(16000 * max_sec))
        n_frames = n_samp // 160
        if n_frames < 10:
            return None
        n_use = n_frames * 160
        far_f = np.ascontiguousarray(far_16k[:n_use], dtype=np.float32).reshape(n_frames, 160)
        near_f = np.ascontiguousarray(near_16k[:n_use], dtype=np.float32).reshape(n_frames, 160)
        enh_f = np.ascontiguousarray(enhanced_16k[:n_use], dtype=np.float32).reshape(n_frames, 160)
        inp = np.stack([far_f, near_f, enh_f], axis=0)[None, :, :, :].astype(np.float32)  # (1, 3, frames, 160)
        h0 = np.zeros((4, 1, 96), dtype=np.float32)

        with self._lock:
            sess = self._ensure_aec_locked()
            if sess is None:
                return None
            t0 = time.perf_counter()
            out = sess.run(None, {"input": inp, "h0": h0})[0]
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._schedule_unload_locked()

        # Verified empirically on dt_clean vs dt_muffled: out[0]=deg_mos (near-end preservation), out[1]=echo_mos
        return AECMOSResult(
            echo_mos=round(float(np.clip(out[1], 1.0, 5.0)), 3),
            deg_mos=round(float(np.clip(out[0], 1.0, 5.0)), 3),
            latency_ms=lat_ms,
        )
