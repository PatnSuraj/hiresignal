"""Background search every few hours on macOS, even when the dashboard is closed.

Uses a LaunchAgent (~/Library/LaunchAgents/com.hiresignal.search.plist): macOS runs
`hiresignal run` on the interval, and catches up after the Mac wakes from sleep.
A search only happens if the last one is older than your interval, so the open dashboard
and the background job never search twice.
"""
from __future__ import annotations

import os
import platform
import plistlib
import subprocess
import sys
from pathlib import Path

LABEL = "com.hiresignal.search"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def _is_mac() -> bool:
    return platform.system() == "Darwin"


def install(home: Path, hours: float = 5) -> str:
    if not _is_mac():
        return "Background search is only set up on macOS. Keep the dashboard open to search on schedule."
    exe = Path(sys.executable)
    logs = home / "private" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    plist = {
        "Label": LABEL,
        "ProgramArguments": [str(exe), "-m", "hiresignal.cli", "run"],
        "EnvironmentVariables": {"HIRESIGNAL_HOME": str(home), "PATH": f"{exe.parent}:/usr/bin:/bin:/usr/sbin:/sbin"},
        "WorkingDirectory": str(home),
        "StartInterval": int(max(1.0, float(hours)) * 3600 / 5),   # wake up 5x per interval; `run` only searches when due
        "RunAtLoad": True,
        "StandardOutPath": str(logs / "background.log"),
        "StandardErrorPath": str(logs / "background.log"),
    }
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["launchctl", "unload", str(PLIST)], capture_output=True)
    with open(PLIST, "wb") as f:
        plistlib.dump(plist, f)
    r = subprocess.run(["launchctl", "load", "-w", str(PLIST)], capture_output=True, text=True)
    return "on" if r.returncode == 0 else f"couldn't start: {r.stderr.strip()[:200]}"


def uninstall() -> str:
    if PLIST.exists():
        subprocess.run(["launchctl", "unload", "-w", str(PLIST)], capture_output=True)
        PLIST.unlink()
    return "off"


def status() -> str:
    if not _is_mac():
        return "unavailable"
    if not PLIST.exists():
        return "off"
    r = subprocess.run(["launchctl", "list", LABEL], capture_output=True, text=True)
    return "on" if r.returncode == 0 else "installed (not loaded)"
