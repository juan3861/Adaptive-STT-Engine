"""Resilient Auto-Restarting Supervisor for Adaptive STT Engine v7.0 API (127.0.0.1:8095).

Writes rotating logs (`F:\\ADAPTIVE_STT_ENGINE\\logs\\api_8095.log`, 20 MB x 5),
enforces safe OpenBLAS/OMP thread caps, hides console windows under Windows Task Scheduler,
and cleans up child processes on SIGTERM/SIGINT.
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"


def _setup_logger() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("AdaptiveSTT.Supervisor")
    log.setLevel(logging.INFO)
    if not log.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = RotatingFileHandler(str(LOGS_DIR / "api_8095.log"), maxBytes=20 * 1024 * 1024, backupCount=5, encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
        if sys.stdout is not None:
            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(fmt)
            log.addHandler(sh)
    return log


def main() -> int:
    log = _setup_logger()
    if os.name == "nt":
        try:
            import ctypes

            # Elevate out of Task Scheduler's Priority-7 BelowNormal/Background-IO throttling
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.SetPriorityClass.restype = ctypes.c_int
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000020)
        except Exception:
            pass
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"

    # Prefer python.exe for uvicorn child with CREATE_NO_WINDOW so Vulkan/stdout stay clean
    py_exe = Path(sys.executable)
    if py_exe.name.lower() == "pythonw.exe" and py_exe.with_name("python.exe").exists():
        py_exe = py_exe.with_name("python.exe")

    cmd = [
        str(py_exe),
        str(ROOT / "cli.py"),
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        "8095",
    ]
    creationflags = (
        (getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "NORMAL_PRIORITY_CLASS", 0x00000020))
        if os.name == "nt"
        else 0
    )
    stop_flag = {"stop": False}
    active_proc: dict[str, subprocess.Popen | None] = {"p": None}

    def _on_signal(signum, frame) -> None:
        stop_flag["stop"] = True
        p = active_proc["p"]
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    restarts = 0
    while not stop_flag["stop"]:
        log.info(f"[SUPERVISOR] Launching Adaptive STT v7.0 API (attempt #{restarts + 1})...")
        with (LOGS_DIR / "api_8095_uvicorn.log").open("a", encoding="utf-8", errors="replace") as ulog:
            proc = subprocess.Popen(
                cmd,
                env=env,
                cwd=str(ROOT),
                stdout=ulog,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
            active_proc["p"] = proc
            code = proc.wait()
        active_proc["p"] = None
        if stop_flag["stop"]:
            break
        restarts += 1
        log.warning(f"[SUPERVISOR] API worker exited with code {code}. Restarting in 2.5s...")
        time.sleep(2.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
