"""Automatic Ring-Buffer Disk Retention Manager for runs/ artifacts."""
from __future__ import annotations

import shutil
import threading
from pathlib import Path

_RETENTION_LOCK = threading.Lock()


def _safe_mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def enforce_runs_retention(runs_dir: Path, max_keep: int = 25) -> int:
    """Keep only the newest `max_keep` run directories so F:\\ never fills up (thread-safe)."""
    with _RETENTION_LOCK:
        if not runs_dir.exists():
            return 0
        try:
            dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
        except OSError:
            return 0
        if len(dirs) <= max_keep:
            return 0
        dirs.sort(key=_safe_mtime, reverse=True)
        removed = 0
        for old_dir in dirs[max_keep:]:
            try:
                shutil.rmtree(old_dir, ignore_errors=True)
                removed += 1
            except Exception:
                pass
        return removed
