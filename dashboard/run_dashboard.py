"""Standalone pluggable HTTP server for the STT Tester Dashboard (port 8096)."""
from __future__ import annotations

import functools
import http.server
import socketserver
import sys
from pathlib import Path


DASHBOARD_DIR = Path(__file__).resolve().parent
LOGS_DIR = DASHBOARD_DIR.parent / "logs"


class ReuseThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".html": "text/html; charset=utf-8",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main(host: str = "127.0.0.1", port: int = 8096) -> None:
    try:
        import ctypes
        import os

        if os.name == "nt":
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.SetPriorityClass.restype = ctypes.c_int
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000020)
    except Exception:
        pass
    if sys.stdout is None or sys.stderr is None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_fp = (LOGS_DIR / "dashboard_8096.log").open("a", encoding="utf-8", errors="replace")
        if sys.stdout is None:
            sys.stdout = log_fp
        if sys.stderr is None:
            sys.stderr = log_fp

    handler = functools.partial(DashboardHandler, directory=str(DASHBOARD_DIR))
    with ReuseThreadingTCPServer((host, port), handler) as httpd:
        print(f"Dashboard plugável v7.0 ativo em http://{host}:{port}/", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
