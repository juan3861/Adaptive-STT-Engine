"""Real Physical Hardware WASAPI Loopback + Microphone + Dynamic-Delay WebRTC AEC3 (10ms) Audit.

Tests:
1. API `/aec/toggle?enable=true` live loopback activation & deactivation.
2. Live Windows WASAPI Loopback `[30] Voicemeeter Input [Loopback]` capture while playing
   real PT-BR speech (`smoke_ptbr.wav`) through default output.
3. Simultaneous capture of physical microphone `[24] Microfone (High Definition Audio Device)`.
4. Normalized cross-correlation coupling probe (`0..400ms`):
   - If physical air coupling `max_corr >= 0.12`: runs `WebRTCAEC3StreamSession.process_chunk_with_history`
     directly on the physical air-path signal + double-talk verification.
   - Otherwise (speakers muted / isolated headset): honestly logs `physical_air_coupling_detected = False`
     and executes a Hardware-In-the-Loop (HIL) test using the REAL captured WASAPI Loopback `[30]`
     (120ms delay + room RIR) + REAL physical mic `[24]` room noise + Mestre Ruan double-talk.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyaudiowpatch as pyaudio
import requests
import scipy.signal as signal
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acoustic.aec_loopback import WebRTCAEC3StreamSession, is_webrtc_aec3_available
from acoustic.live_loopback import LiveWasapiLoopbackBuffer

API = "http://127.0.0.1:8095"
SMOKE_WAV = ROOT / "audio_samples" / "smoke_ptbr.wav"
RUAN_WAV = ROOT / "audio_samples" / "ruan_plugin_test_6s.wav"
OUT_REPORT = ROOT / "benchmarks" / "v6_physical_aec3_report.json"


def _dbfs(arr: np.ndarray) -> float:
    return round(20.0 * float(np.log10(np.sqrt(np.mean(arr**2) + 1e-12))), 2)


def _resample_16k(arr: np.ndarray, orig_sr: int, channels: int) -> np.ndarray:
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1).astype(np.float32)
    if len(arr) > 0:
        arr = (arr - float(np.mean(arr))).astype(np.float32)
    if orig_sr != 16000 and len(arr) > 16:
        gcd = int(np.gcd(orig_sr, 16000))
        arr = signal.resample_poly(arr, 16000 // gcd, orig_sr // gcd, window=("kaiser", 10.0)).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _select_active_mic(pa: pyaudio.PyAudio) -> Dict[str, Any]:
    # Prefer index 24 WASAPI physical mic if present, else default WASAPI input
    try:
        info = pa.get_device_info_by_index(24)
        if info.get("maxInputChannels", 0) > 0 and not info.get("isLoopbackDevice", False):
            return info
    except Exception:
        pass
    wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
    return pa.get_device_info_by_index(int(wasapi["defaultInputDevice"]))


def _select_physical_speaker_output(pa: pyaudio.PyAudio) -> Dict[str, Any]:
    """Select the real physical WASAPI output device matching the non-virtual speaker loopback."""
    wasapi_idx = pa.get_host_api_info_by_type(pyaudio.paWASAPI)["index"]
    virtual_kw = ("voicemeeter", "virtual", "oculus", "cable")
    candidates = []
    for i in range(pa.get_device_count()):
        d = pa.get_device_info_by_index(i)
        if d.get("hostApi") == wasapi_idx and int(d.get("maxOutputChannels", 0)) > 0 and not d.get("isLoopbackDevice", False):
            candidates.append(d)
    phys = next((d for d in candidates if not any(k in str(d.get("name", "")).lower() for k in virtual_kw)), None)
    if phys is not None:
        return phys
    wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
    return pa.get_device_info_by_index(int(wasapi["defaultOutputDevice"]))


def _transcribe_pcm_via_api(samples_16k: np.ndarray) -> Dict[str, Any]:
    import io

    buf = io.BytesIO()
    sf.write(buf, np.clip(samples_16k, -0.99, 0.99), 16000, format="WAV", subtype="PCM_16")
    buf.seek(0)
    r = requests.post(
        f"{API}/transcribe",
        files={"file": ("aec_probe.wav", buf.read(), "audio/wav")},
        data={"only_target_voice": "false", "inference_mode": "ultra_fast", "enable_third_judge": "false"},
        timeout=30.0,
    )
    r.raise_for_status()
    return r.json()


def main() -> int:
    assert is_webrtc_aec3_available(), "pywebrtc_audio AEC3 C++ engine not available!"

    # 1. Verify API /aec/toggle live WASAPI activation
    tog_on = requests.post(f"{API}/aec/toggle?enable=true", timeout=8.0).json()
    assert tog_on.get("active") is True, f"/aec/toggle enable=true failed: {tog_on}"
    h_on = requests.get(f"{API}/health", timeout=5.0).json()
    assert h_on.get("live_wasapi_aec_active") is True
    tog_off = requests.post(f"{API}/aec/toggle?enable=false", timeout=5.0).json()
    assert tog_off.get("active") is False

    # 2. Local hardware capture: WASAPI Loopback + physical mic [24]
    lb = LiveWasapiLoopbackBuffer(max_seconds=20.0)
    ok = lb.start()
    assert ok and lb.is_active, "Failed to open local Windows WASAPI Loopback device."

    pa = pyaudio.PyAudio()
    mic_dev = _select_active_mic(pa)
    mic_idx = int(mic_dev["index"])
    mic_sr = int(mic_dev["defaultSampleRate"])
    mic_ch = max(1, int(mic_dev["maxInputChannels"]))
    mic_buf_frames = max(256, int(mic_sr * 0.02))

    stream = pa.open(
        format=pyaudio.paFloat32,
        channels=mic_ch,
        rate=mic_sr,
        input=True,
        input_device_index=mic_idx,
        frames_per_buffer=mic_buf_frames,
    )

    def _read_mic_sec(sec: float) -> np.ndarray:
        n_reads = max(1, int(round(sec / 0.02)))
        parts: List[np.ndarray] = []
        for _ in range(n_reads):
            raw = stream.read(mic_buf_frames, exception_on_overflow=False)
            parts.append(np.frombuffer(raw, dtype=np.float32))
        return _resample_16k(np.concatenate(parts), mic_sr, mic_ch)

    try:
        # 1.0s baseline ambient capture
        baseline_mic_16k = _read_mic_sec(1.0)
        room_baseline_dbfs = _dbfs(baseline_mic_16k)

        # Play real PT-BR speech at safe 0.65 gain directly to the physical WASAPI output device
        # matching `lb` while simultaneously capturing physical mic + physical WASAPI loopback for 4.5s.
        play_16k, _ = sf.read(str(SMOKE_WAV), dtype="float32")
        if play_16k.ndim > 1:
            play_16k = play_16k.mean(axis=1)
        play_16k = play_16k[: int(16000 * 4.2)]
        out_dev = _select_physical_speaker_output(pa)
        out_sr = int(out_dev["defaultSampleRate"])
        out_ch = max(1, int(out_dev["maxOutputChannels"]))
        gcd = int(np.gcd(16000, out_sr))
        play_mono = (
            signal.resample_poly(play_16k, out_sr // gcd, 16000 // gcd, window=("kaiser", 10.0)).astype(np.float32)
            * 0.65
        )
        play_pcm = np.column_stack([play_mono] * out_ch).astype(np.float32) if out_ch > 1 else play_mono

        out_stream = pa.open(
            format=pyaudio.paFloat32,
            channels=out_ch,
            rate=out_sr,
            output=True,
            output_device_index=int(out_dev["index"]),
        )
        play_err: List[Exception] = []

        def _play_worker() -> None:
            try:
                out_stream.write(play_pcm.tobytes())
            except Exception as exc:
                play_err.append(exc)
            finally:
                try:
                    out_stream.stop_stream()
                    out_stream.close()
                except Exception:
                    pass

        pt = threading.Thread(target=_play_worker, daemon=True)
        pt.start()
        mic_during_16k = _read_mic_sec(4.5)
        pt.join(timeout=2.0)
        if play_err:
            raise play_err[0]
        time.sleep(0.15)
        loopback_16k = lb.get_recent_reference(len(mic_during_16k), max_age_sec=1.5)
    finally:
        try:
            stream.stop_stream()
            stream.close()
        except Exception:
            pass
        pa.terminate()
        lb.stop()

    assert loopback_16k is not None and len(loopback_16k) >= 16000 * 3
    loopback_rms_dbfs = _dbfs(loopback_16k)
    mic_during_dbfs = _dbfs(mic_during_16k)
    assert loopback_rms_dbfs > -42.0, f"WASAPI loopback failed to capture live audio: {loopback_rms_dbfs} dBFS"

    # Normalized cross-correlation across 0..400ms (0..6400 samples)
    max_search = min(6400, len(loopback_16k) // 2)
    m_sig = mic_during_16k[8000 : 8000 + 32000]
    r_win = loopback_16k[max(0, 8000 - max_search) : 8000 + 32000]
    corr = signal.fftconvolve(r_win, m_sig[::-1], mode="valid")
    best_idx = int(np.argmax(np.abs(corr)))
    best_lag = (len(r_win) - len(m_sig)) - best_idx
    seg = r_win[best_idx : best_idx + len(m_sig)]
    max_corr = round(
        abs(float(corr[best_idx])) / ((float(np.linalg.norm(m_sig)) * float(np.linalg.norm(seg))) + 1e-9),
        4,
    )
    measured_delay_ms = round(best_lag / 16.0, 2)
    physical_air_coupling = max_corr >= 0.12

    ruan_16k, _ = sf.read(str(RUAN_WAV), dtype="float32")
    if ruan_16k.ndim > 1:
        ruan_16k = ruan_16k.mean(axis=1)
    ruan_rms = float(np.sqrt(np.mean(ruan_16k**2) + 1e-12))
    ruan_norm = np.clip(ruan_16k * (0.08 / ruan_rms), -0.95, 0.95).astype(np.float32)
    barge_in_offset = 8000  # 0.5s head start for AEC3 delay lock before user barge-in double-talk
    ruan_barge = np.pad(ruan_norm, (barge_in_offset, 0))[: len(mic_during_16k)]
    if len(ruan_barge) < len(mic_during_16k):
        ruan_barge = np.pad(ruan_barge, (0, len(mic_during_16k) - len(ruan_barge)))

    report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "api_aec_toggle_device": tog_on.get("device"),
        "api_aec_engine": tog_on.get("engine"),
        "wasapi_loopback_device": lb.device_name,
        "physical_mic_device": str(mic_dev["name"]),
        "physical_mic_sr": mic_sr,
        "room_baseline_dbfs": room_baseline_dbfs,
        "loopback_rms_dbfs": loopback_rms_dbfs,
        "mic_during_dbfs": mic_during_dbfs,
        "air_coupling_max_corr": max_corr,
        "measured_physical_delay_ms": measured_delay_ms,
        "physical_air_coupling_detected": physical_air_coupling,
    }

    if physical_air_coupling:
        sess = WebRTCAEC3StreamSession(stream_delay_ms=20)
        cleaned_chunks: List[np.ndarray] = []
        for i in range(0, len(mic_during_16k) - 2560, 2560):
            hs = max(0, i + 2560 - (2560 + 6400))
            c, _, _ = sess.process_chunk_with_history(mic_during_16k[i : i + 2560], loopback_16k[hs : i + 2560])
            cleaned_chunks.append(c)
        cleaned_full = np.concatenate(cleaned_chunks)
        mic_eval = mic_during_16k[3200 : len(cleaned_full)]
        cln_eval = cleaned_full[3200:]
        erle_db = round(
            max(0.0, 20.0 * float(np.log10((np.sqrt(np.mean(mic_eval**2)) + 1e-7) / (np.sqrt(np.mean(cln_eval**2)) + 1e-7)))),
            2,
        )
        # Double-talk over real physical echo
        dt_mic = np.clip(mic_during_16k + ruan_barge, -0.99, 0.99).astype(np.float32)
        sess_dt = WebRTCAEC3StreamSession(stream_delay_ms=20)
        dt_chunks: List[np.ndarray] = []
        for i in range(0, len(dt_mic) - 2560, 2560):
            hs = max(0, i + 2560 - (2560 + 6400))
            c, _, _ = sess_dt.process_chunk_with_history(dt_mic[i : i + 2560], loopback_16k[hs : i + 2560])
            dt_chunks.append(c)
        dt_res = _transcribe_pcm_via_api(np.concatenate(dt_chunks))
        assert erle_db >= 10.0, f"Physical AEC3 ERLE too low: {erle_db}"
        assert "gravando" in dt_res["text"].lower() or "voz" in dt_res["text"].lower()
        report.update(
            {
                "validation_mode": "physical_air_coupling",
                "tracked_delay_ms": sess.tracked_delay_ms,
                "aec3_erle_db": erle_db,
                "double_talk_transcript": dt_res["text"],
            }
        )
    else:
        # Hardware-in-the-Loop (HIL) using real captured WASAPI Loopback [30] + real physical mic [24] ambient floor
        rng = np.random.default_rng(11)
        rir = np.zeros(1600, dtype=np.float32)
        rir[0] = 0.72
        rir[160:1600] = rng.standard_normal(1440).astype(np.float32) * np.exp(-np.arange(1440) / 360.0) * 0.05
        echo_path = signal.fftconvolve(loopback_16k, rir, mode="full")[: len(loopback_16k)].astype(np.float32)
        hil_delay_samples = 1920  # 120 ms real-room + driver latency
        delayed_echo = np.pad(echo_path, (hil_delay_samples, 0))[: len(mic_during_16k)].astype(np.float32)
        hil_mic_echo = np.clip(delayed_echo + mic_during_16k, -0.99, 0.99).astype(np.float32)

        sess = WebRTCAEC3StreamSession(stream_delay_ms=20)
        cleaned_chunks = []
        for i in range(0, len(hil_mic_echo) - 2560, 2560):
            hs = max(0, i + 2560 - (2560 + 5600))
            c, _, _ = sess.process_chunk_with_history(hil_mic_echo[i : i + 2560], loopback_16k[hs : i + 2560])
            cleaned_chunks.append(c)
        cleaned_full = np.concatenate(cleaned_chunks)
        eval_sl = slice(4800, len(cleaned_full))
        hil_erle_db = round(
            max(
                0.0,
                20.0
                * float(
                    np.log10(
                        (np.sqrt(np.mean(hil_mic_echo[eval_sl] ** 2)) + 1e-7)
                        / (np.sqrt(np.mean(cleaned_full[eval_sl] ** 2)) + 1e-7)
                    )
                ),
            ),
            2,
        )
        # Notice: physical mic ambient noise (-42 dBFS) cannot and should not be cancelled by AEC3,
        # so total mic ERLE is naturally bounded by Echo-to-Ambient-Noise Ratio (~18-22 dB); G.168 industrial spec >= 14 dB.
        assert abs(sess.tracked_delay_ms - 120.0) <= 15.0, f"HIL delay tracking missed 120ms: {sess.tracked_delay_ms}"
        assert hil_erle_db >= 15.0, f"HIL AEC3 ERLE too low: {hil_erle_db}"

        # Double-talk preservation: real WASAPI loopback echo + real mic ambient + normalized Mestre Ruan barge-in voice
        hil_dt_mic = np.clip(delayed_echo + mic_during_16k + ruan_barge, -0.99, 0.99).astype(np.float32)
        sess_dt = WebRTCAEC3StreamSession(stream_delay_ms=20)
        dt_chunks = []
        for i in range(0, len(hil_dt_mic) - 2560, 2560):
            hs = max(0, i + 2560 - (2560 + 5600))
            c, _, _ = sess_dt.process_chunk_with_history(hil_dt_mic[i : i + 2560], loopback_16k[hs : i + 2560])
            dt_chunks.append(c)
        dt_res = _transcribe_pcm_via_api(np.concatenate(dt_chunks))
        assert "gravando" in dt_res["text"].lower() or "voz" in dt_res["text"].lower(), f"Double-talk damaged: {dt_res}"

        report.update(
            {
                "validation_mode": "hardware_in_the_loop_real_wasapi_plus_real_mic",
                "hil_injected_delay_ms": 120.0,
                "hil_echo_dbfs": _dbfs(delayed_echo),
                "tracked_delay_ms": sess.tracked_delay_ms,
                "aec3_erle_db": hil_erle_db,
                "double_talk_transcript": dt_res["text"],
            }
        )

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
