"""Добровольный запуск станции после входа в Windows."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from config import ROOT_DIR, LIVE_DIR


def startup_path():
    if os.name == "nt" and "APPDATA" in os.environ:
        return Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup/BirdFeederNPK.cmd"
    return None


def enable_startup(enabled):
    path = startup_path()
    if not path:
        raise RuntimeError("Нужна Windows")
    if not enabled:
        if path.exists() and b"BirdFeederNPK station" in path.read_bytes():
            path.unlink()
        return
    from controller import is_monitor_running
    path.parent.mkdir(parents=True, exist_ok=True)
    python = ROOT_DIR / ".venv/Scripts/pythonw.exe"
    if not python.is_file():
        raise FileNotFoundError(python)
    with path.open("x", encoding="utf-8") as f:
        f.write(f'@echo off\nrem BirdFeederNPK station\nchcp 65001 >nul\nstart "" "{python}" "{Path(__file__).resolve()}"\n')
    flag = LIVE_DIR / "monitor.enabled"
    if is_monitor_running():
        flag.touch()
    else:
        flag.unlink(missing_ok=True)


def restore():
    from controller import start_monitor
    try:
        with socket.create_connection(("127.0.0.1", 8501), timeout=1):
            pass
    except OSError:
        with (LIVE_DIR / "dashboard.log").open("a") as log:
            subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/dashboard.py",
                              "--server.headless=true", "--server.address=127.0.0.1", "--server.port=8501"],
                             cwd=ROOT_DIR, stdout=log, stderr=subprocess.STDOUT)
    if (LIVE_DIR / "monitor.enabled").exists():
        start_monitor()


if __name__ == "__main__":
    time.sleep(5)
    restore()
