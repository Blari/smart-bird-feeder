"""Управление локальным мониторингом и камерой прямо из веб-дашборда (без консоли)."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from config import (
    BENCHMARK_DIR,
    LIVE_DIR,
    LIVE_FRAME_PATH,
    ROOT_DIR,
    ensure_dirs,
    get_visits_paths,
    load_config,
    roi_to_pixels,
)
from db import clear_visits as db_clear_visits

PID_PATH = LIVE_DIR / "monitor.pid"
CALIB_IMG_PATH = LIVE_DIR / "calib_frame.jpg"
MONITOR_LOG_PATH = LIVE_DIR / "monitor.log"
CLOUD_SYNC_PID_PATH = LIVE_DIR / "cloud_sync.pid"
CLOUD_SYNC_LOG_PATH = LIVE_DIR / "cloud_sync.log"
CLOUD_SYNC_STATUS_PATH = LIVE_DIR / "cloud_sync_status.json"


def get_monitor_pid() -> int | None:
    if not PID_PATH.exists():
        return None
    try:
        pid = int(PID_PATH.read_text(encoding="utf-8").strip())
        if psutil.pid_exists(pid):
            proc = psutil.Process(pid)
            if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
                cmd = " ".join(proc.cmdline()).lower()
                if str(ROOT_DIR / "src" / "monitor.py").lower() in cmd and "python" in proc.name().lower():
                    return pid
    except Exception:
        pass
    try:
        PID_PATH.unlink(missing_ok=True)
    except Exception:
        pass
    return None


def is_monitor_running() -> bool:
    return get_monitor_pid() is not None


def start_monitor(ignore_schedule: bool = False, preview: bool = False) -> tuple[bool, str]:
    ensure_dirs()
    if is_monitor_running():
        return False, "Мониторинг уже запущен."

    (LIVE_DIR / "monitor.stop").unlink(missing_ok=True)
    py_exe = sys.executable
    script = ROOT_DIR / "src" / "monitor.py"
    args = [py_exe, "-u", str(script)]
    if ignore_schedule:
        args.append("--ignore-schedule")
    if preview:
        args.append("--preview")

    creation_flags = 0
    if os.name == "nt":
        creation_flags = subprocess.CREATE_NO_WINDOW

    log_f = MONITOR_LOG_PATH.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        args,
        cwd=str(ROOT_DIR),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        creationflags=creation_flags,
    )
    PID_PATH.write_text(str(proc.pid), encoding="utf-8")
    (LIVE_DIR / "monitor.enabled").touch()
    port = int(load_config().get("stream_port", 8502))
    deadline = time.perf_counter() + 4.5
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            return False, f"Монитор сразу завершился (код {proc.returncode}). Проверь подключение камеры или лог."
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                break
        except OSError:
            time.sleep(0.15)
    return True, f"Мониторинг запущен в фоне (PID {proc.pid})."


def stop_monitor() -> tuple[bool, str]:
    (LIVE_DIR / "monitor.enabled").unlink(missing_ok=True)
    pid = get_monitor_pid()
    if pid is None:
        return False, "Мониторинг уже остановлен."
    try:
        proc = psutil.Process(pid)
        (LIVE_DIR / "monitor.stop").touch()
        try:
            proc.wait(timeout=6)
            PID_PATH.unlink(missing_ok=True)
            return True, "Мониторинг остановлен."
        except psutil.TimeoutExpired:
            pass
        procs = proc.children(recursive=True) + [proc]
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        _, alive = psutil.wait_procs(procs, timeout=5)
        for p in alive:
            try:
                p.kill()
            except Exception:
                pass
        PID_PATH.unlink(missing_ok=True)
        (LIVE_DIR / "monitor.stop").unlink(missing_ok=True)
        return True, "Мониторинг остановлен."
    except Exception as exc:
        return False, f"Ошибка остановки: {exc}"


def read_monitor_log_tail(lines: int = 20) -> str:
    if not MONITOR_LOG_PATH.exists():
        return ""
    try:
        text = MONITOR_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(text[-lines:])
    except Exception:
        return ""


def scan_cameras(max_index: int = 5) -> list[int]:
    """Ищет подключённые камеры (вызывать, когда мониторинг остановлен)."""
    found: list[int] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(idx)
            cap.release()
    return found


def capture_calibration_frame(camera_index: int) -> tuple[bool, str]:
    ensure_dirs()
    if is_monitor_running():
        return False, "Сначала нажмите «Остановить мониторинг», чтобы освободить камеру."
    cfg = load_config()
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["frame_width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["frame_height"]))
    if not cap.isOpened():
        return False, f"Не удалось открыть камеру #{camera_index}."
    frame = None
    for _ in range(8):
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        return False, f"Камера #{camera_index} открылась, но не отдала кадр."
    cv2.imwrite(str(CALIB_IMG_PATH), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return True, f"Снимок с камеры #{camera_index} сохранён ({frame.shape[1]}x{frame.shape[0]})."


def render_roi_preview(roi: list[float]) -> np.ndarray | None:
    if not CALIB_IMG_PATH.exists():
        return None
    img = cv2.imread(str(CALIB_IMG_PATH))
    if img is None:
        return None
    h, w = img.shape[:2]
    x1, y1, x2, y2 = roi_to_pixels(roi, w, h)
    # Затемняем всё снаружи ROI, чтобы зона кормушки чётко выделялась
    overlay = (img * 0.45).astype(np.uint8)
    overlay[y1:y2, x1:x2] = img[y1:y2, x1:x2]
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (34, 197, 94), 3)
    cv2.putText(
        overlay,
        f"ROI: {x2-x1}x{y2-y1} px",
        (x1 + 8, max(26, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (34, 197, 94),
        2,
    )
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def record_benchmark_clip(camera_index: int, duration_sec: int = 20, fps: float = 10.0) -> tuple[bool, str]:
    ensure_dirs()
    if is_monitor_running():
        return False, "Сначала остановите мониторинг, чтобы записать тестовый ролик с камеры."
    cfg = load_config()
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["frame_width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["frame_height"]))
    if not cap.isOpened():
        return False, f"Не удалось открыть камеру #{camera_index}."

    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        return False, "Камера не отдала кадр."

    h, w = first.shape[:2]
    out_path = BENCHMARK_DIR / f"clip_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    interval = 1.0 / max(1.0, fps)
    end_t = time.perf_counter() + duration_sec
    frames = 0
    try:
        while time.perf_counter() < end_t:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if ok and frame is not None:
                writer.write(frame)
                frames += 1
            dt = time.perf_counter() - t0
            if dt < interval:
                time.sleep(interval - dt)
    finally:
        writer.release()
        cap.release()

    return True, f"Записан ролик `{out_path.name}` ({frames} кадров, {duration_sec} с)."


def clear_visits_data(mode: str = "bird") -> tuple[bool, str]:
    """Удаляет визиты из SQLite и сохранённые фото визитов только для выбранного раздела (bird или cat)."""
    if is_monitor_running():
        return False, "Сначала нажмите «⏸ Пауза», чтобы остановить мониторинг."
    _, photos_dir = get_visits_paths(mode)
    db_clear_visits(mode)
    if photos_dir.exists():
        shutil.rmtree(photos_dir, ignore_errors=True)
    if LIVE_FRAME_PATH.exists():
        LIVE_FRAME_PATH.unlink(missing_ok=True)
    ensure_dirs()
    label = "котов" if mode == "cat" else "птиц"
    return True, f"Журнал в БД и фото для раздела «{label}» очищены."


def get_cloud_sync_pid() -> int | None:
    if not CLOUD_SYNC_PID_PATH.exists():
        return None
    try:
        pid = int(CLOUD_SYNC_PID_PATH.read_text(encoding="utf-8").strip())
        if psutil.pid_exists(pid):
            proc = psutil.Process(pid)
            if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
                cmd = " ".join(proc.cmdline()).lower()
                if str(ROOT_DIR / "src" / "cloud_sync.py").lower() in cmd and "python" in proc.name().lower():
                    return pid
    except Exception:
        pass
    try:
        CLOUD_SYNC_PID_PATH.unlink(missing_ok=True)
    except Exception:
        pass
    return None


def is_cloud_sync_running() -> bool:
    return get_cloud_sync_pid() is not None


def read_cloud_sync_status() -> dict[str, Any]:
    if not CLOUD_SYNC_STATUS_PATH.exists():
        return {"connected": False}
    try:
        import json

        return json.loads(CLOUD_SYNC_STATUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"connected": False}


def start_cloud_sync() -> tuple[bool, str]:
    ensure_dirs()
    if is_cloud_sync_running():
        return False, "Трансляция на сервер уже включена."
    token_path = ROOT_DIR / ".ssh" / "ingest_token"
    if not token_path.exists():
        return False, f"Не найден токен синхронизации {token_path}."
    script = ROOT_DIR / "src" / "cloud_sync.py"
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    log_f = CLOUD_SYNC_LOG_PATH.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(ROOT_DIR),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        creationflags=creation_flags,
    )
    CLOUD_SYNC_PID_PATH.write_text(str(proc.pid), encoding="utf-8")
    time.sleep(0.8)
    if proc.poll() is not None:
        return False, f"Синхронизация завершилась с кодом {proc.returncode}. Проверь лог cloud_sync.log."
    return True, f"Трансляция на публичный сервер запущена (PID {proc.pid})."


def stop_cloud_sync() -> tuple[bool, str]:
    pid = get_cloud_sync_pid()
    if pid is None:
        return False, "Трансляция на сервер уже остановлена."
    try:
        proc = psutil.Process(pid)
        procs = proc.children(recursive=True) + [proc]
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        _, alive = psutil.wait_procs(procs, timeout=4)
        for p in alive:
            try:
                p.kill()
            except Exception:
                pass
        CLOUD_SYNC_PID_PATH.unlink(missing_ok=True)
        return True, "Трансляция на сервер остановлена."
    except Exception as exc:
        return False, f"Ошибка остановки синхронизации: {exc}"
