"""Фоновая односторонняя синхронизация домашней станции BirdFeederNPK -> публичный VPS.

Гарантии сохранности данных:
- Скрипт ТОЛЬКО читает локальные файлы ноутбука и отправляет их на VPS.
- Локальные visits.csv, фото и config.json никогда не изменяются этим модулем.
- Работает в два параллельных потока:
    1. Видеопоток по постоянному WebSocket (wss://.../birds-ingest/ws):
       читает локальный MJPEG со всеми пометками ИИ, сжимает копию до 960×540 (~35–45 КБ)
       и отправляет плавно ~12 FPS (поддерживает 30+ одновременных зрителей без перегрузки канала).
    2. Синхронизация данных (раз в 3 с): отправляет изменившиеся CSV, JSON, статус и новые фото.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from websockets.sync.client import connect as ws_connect

from config import DATA_DIR, LIVE_DIR, ROOT_DIR, ensure_dirs, load_config
from db import fetch_all_weather_dicts, fetch_food_after, fetch_visits_after

PUBLIC_URL = os.environ.get("BIRD_PUBLIC_URL", "https://alexvm-de6b.dev.appwizzy.dev/birds/")
INGEST_BASE = os.environ.get("BIRD_INGEST_URL", "https://alexvm-de6b.dev.appwizzy.dev/birds-ingest").rstrip("/")
WS_INGEST_URL = os.environ.get("BIRD_WS_INGEST_URL", "wss://alexvm-de6b.dev.appwizzy.dev/birds-ingest/ws")
TOKEN_FILE = Path(os.environ.get("BIRD_INGEST_TOKEN_FILE", str(ROOT_DIR / ".ssh" / "ingest_token")))
SYNC_STATUS_PATH = LIVE_DIR / "cloud_sync_status.json"

MAX_PUSH_FPS = float(os.environ.get("BIRD_PUSH_FPS", "12.0"))
STREAM_WIDTH = int(os.environ.get("BIRD_STREAM_WIDTH", "960"))
STREAM_JPEG_QUALITY = int(os.environ.get("BIRD_STREAM_QUALITY", "68"))

CORE_FILES = [
    "config.json",
    "live/status.json",
    "live/frame.jpg",
]


def _load_token() -> str:
    env_tok = os.environ.get("BIRD_INGEST_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    return ""


def _write_sync_status(connected: bool, synced_total: int, video_live: bool, last_err: str = "") -> None:
    payload = {
        "connected": connected,
        "video_live": video_live,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "synced_total": synced_total,
        "public_url": PUBLIC_URL,
        "last_error": last_err,
    }
    tmp = SYNC_STATUS_PATH.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, SYNC_STATUS_PATH)
    except Exception:
        pass


def _compress_for_web(raw_jpg: bytes) -> bytes:
    """Сжимает копию кадра для публичного веба (960×540, quality=68 -> ~35–45 КБ)."""
    try:
        arr = np.frombuffer(raw_jpg, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return raw_jpg
        h, w = img.shape[:2]
        if w > STREAM_WIDTH:
            new_h = max(1, int(round(h * (STREAM_WIDTH / float(w)))))
            img = cv2.resize(img, (STREAM_WIDTH, new_h), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), STREAM_JPEG_QUALITY])
        if ok:
            return enc.tobytes()
    except Exception:
        pass
    return raw_jpg


def _collect_gallery_files() -> list[str]:
    gallery_root = DATA_DIR / "gallery"
    if not gallery_root.exists():
        return []
    allowed = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm"}
    rels: list[str] = []
    for p in sorted(gallery_root.rglob("*")):
        if not p.is_file():
            continue
        if p.name.endswith(".tmp") or p.name.endswith("_tmp.mp4"):
            continue
        if p.suffix.lower() not in allowed:
            continue
        rels.append(p.relative_to(DATA_DIR).as_posix())
    return rels


def _collect_recent_photos(max_photos: int = 36) -> list[str]:
    photos_root = DATA_DIR / "visits" / "bird" / "photos"
    if not photos_root.exists():
        return []
    day_dirs = sorted([d for d in photos_root.iterdir() if d.is_dir()], reverse=True)
    rels: list[str] = []
    for d in day_dirs[:2]:
        imgs = sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")], reverse=True)
        for p in imgs:
            rels.append(p.relative_to(DATA_DIR).as_posix())
            if len(rels) >= max_photos:
                return rels
    return rels


def _http_frame_sender_worker(
    token: str,
    sid: str,
    stop_ev: threading.Event,
    state: dict[str, Any],
    frame_cond: threading.Condition,
    frame_slot: dict[str, Any],
) -> None:
    """Отправляет свежие кадры через HTTP/1.1 Keep-Alive POST /birds-ingest/frame (запасной канал при блокировке WS)."""
    sess = requests.Session()
    sess.headers.update({"Authorization": f"Bearer {token}", "Content-Type": "image/jpeg"})
    frame_url = f"{INGEST_BASE}/frame"
    while not stop_ev.is_set():
        with frame_cond:
            while not stop_ev.is_set() and frame_slot["pending_jpg"] is None:
                frame_cond.wait(timeout=0.5)
            if stop_ev.is_set():
                break
            jpg = frame_slot["pending_jpg"]
            cseq = frame_slot["pending_seq"]
            frame_slot["pending_jpg"] = None
        if not jpg:
            continue
        try:
            r = sess.post(frame_url, params={"sid": sid, "seq": str(cseq)}, data=jpg, timeout=6)
            if r.status_code == 200:
                state["video_live"] = True
            else:
                state["video_live"] = False
                time.sleep(0.5)
        except Exception:
            state["video_live"] = False
            time.sleep(0.5)


def _video_pusher_loop(
    local_stream_port: int,
    token: str,
    stop_ev: threading.Event,
    state: dict[str, Any],
) -> None:
    """Читает локальный MJPEG-поток (с пометками ИИ) и отправляет кадры на VPS (WS с автопереходом на HTTP Keep-Alive)."""
    local_url = f"http://127.0.0.1:{local_stream_port}/stream"
    min_interval = 1.0 / max(1.0, MAX_PUSH_FPS)
    ws_headers = {"Authorization": f"Bearer {token}"}
    ws_blocked = False

    frame_cond = threading.Condition()
    frame_slot: dict[str, Any] = {"pending_jpg": None, "pending_seq": 0}
    http_workers_started = False
    session_sid = f"{os.getpid()}_{int(time.time())}"
    seq_counter = 0

    def _ensure_http_workers() -> None:
        nonlocal http_workers_started
        if http_workers_started:
            return
        http_workers_started = True
        for _ in range(2):
            threading.Thread(
                target=_http_frame_sender_worker,
                args=(token, session_sid, stop_ev, state, frame_cond, frame_slot),
                daemon=True,
            ).start()

    while not stop_ev.is_set():
        ws = None
        if not ws_blocked:
            try:
                ws = ws_connect(WS_INGEST_URL, additional_headers=ws_headers, open_timeout=8, ping_interval=20, ping_timeout=15)
            except Exception as exc:
                err_txt = str(exc)
                if "403" in err_txt or "not allowed" in err_txt.lower():
                    ws_blocked = True
                    print("[INFO] WebSocket запрещён прокси — переключаюсь на HTTP/1.1 Keep-Alive (2 потока).", flush=True)
                ws = None

        if ws is None:
            _ensure_http_workers()

        try:
            with requests.get(local_url, stream=True, timeout=(3, 8)) as resp:
                if resp.status_code != 200:
                    state["video_live"] = False
                    time.sleep(2.0)
                    continue
                buf = bytearray()
                last_push = 0.0
                for chunk in resp.iter_content(chunk_size=16384):
                    if stop_ev.is_set():
                        break
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    latest_jpg: bytes | None = None
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi == -1:
                            if len(buf) > 131072:
                                buf.clear()
                            break
                        eoi = buf.find(b"\xff\xd9", soi + 2)
                        if eoi == -1:
                            if soi > 0:
                                del buf[:soi]
                            break
                        jpg = bytes(buf[soi : eoi + 2])
                        del buf[: eoi + 2]
                        if len(jpg) > 512:
                            latest_jpg = jpg
                    if latest_jpg is not None:
                        now_t = time.perf_counter()
                        if now_t - last_push >= min_interval:
                            last_push = now_t
                            web_jpg = _compress_for_web(latest_jpg)
                            if ws is not None:
                                ws.send(web_jpg)
                                state["video_live"] = True
                            else:
                                seq_counter += 1
                                with frame_cond:
                                    frame_slot["pending_jpg"] = web_jpg
                                    frame_slot["pending_seq"] = seq_counter
                                    frame_cond.notify()
        except Exception:
            state["video_live"] = False
            for _ in range(15):
                if stop_ev.is_set():
                    break
                time.sleep(0.1)
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass


def _sync_db_incremental(session: requests.Session, db_state: dict[str, Any]) -> int:
    """Досылает на VPS только новые строки SQLite (визиты, корм, погода)."""
    if not db_state.get("initialized"):
        r_cur = session.get(f"{INGEST_BASE}/db_cursor", timeout=15)
        r_cur.raise_for_status()
        cur = r_cur.json()
        db_state["bird_max_id"] = int(cur.get("bird_max_id", 0))
        db_state["food_max_ts"] = str(cur.get("food_max_ts", ""))
        db_state["weather_sig"] = ""
        db_state["initialized"] = True

    total_sent = 0
    while True:
        new_visits = fetch_visits_after("bird", int(db_state["bird_max_id"]), limit=500)
        new_food = fetch_food_after(str(db_state["food_max_ts"]), limit=500)
        weather_rows = fetch_all_weather_dicts()
        w_sig = json.dumps(weather_rows, sort_keys=True, ensure_ascii=False)
        send_weather = weather_rows if w_sig != db_state.get("weather_sig") else []

        if not new_visits and not new_food and not send_weather:
            break

        r_up = session.post(
            f"{INGEST_BASE}/db_sync",
            json={"visits": new_visits, "food": new_food, "weather": send_weather},
            timeout=25,
        )
        r_up.raise_for_status()
        ack = r_up.json()
        db_state["bird_max_id"] = int(ack.get("bird_max_id", db_state["bird_max_id"]))
        db_state["food_max_ts"] = str(ack.get("food_max_ts", db_state["food_max_ts"]))
        if send_weather:
            db_state["weather_sig"] = w_sig
        total_sent += len(new_visits) + len(new_food) + len(send_weather)
        if len(new_visits) < 500 and len(new_food) < 500:
            break
    return total_sent


def _sync_once(
    session: requests.Session,
    sent_sigs: dict[str, tuple[int, int]],
    checked_photos: set[str],
    db_state: dict[str, Any],
) -> int:
    uploaded = _sync_db_incremental(session, db_state)

    for rel in CORE_FILES:
        p = DATA_DIR / rel
        if not p.exists():
            continue
        try:
            st = p.stat()
            sig = (int(st.st_mtime_ns), int(st.st_size))
            if sent_sigs.get(rel) == sig:
                continue
            raw = p.read_bytes()
        except Exception:
            continue
        r = session.post(f"{INGEST_BASE}/sync", params={"path": rel}, data=raw, timeout=20)
        r.raise_for_status()
        sent_sigs[rel] = sig
        uploaded += 1

    media_rels = _collect_recent_photos(max_photos=36) + _collect_gallery_files()
    unchecked = [rel for rel in media_rels if rel not in checked_photos]
    if unchecked:
        r_chk = session.post(f"{INGEST_BASE}/check", json=unchecked, timeout=15)
        r_chk.raise_for_status()
        remote_sizes: dict[str, int] = r_chk.json()
        for rel in unchecked:
            p = DATA_DIR / rel
            if not p.exists():
                continue
            try:
                local_sz = p.stat().st_size
                if remote_sizes.get(rel) == local_sz:
                    checked_photos.add(rel)
                    continue
                raw = p.read_bytes()
            except Exception:
                continue
            r_up = session.post(f"{INGEST_BASE}/sync", params={"path": rel}, data=raw, timeout=45)
            r_up.raise_for_status()
            checked_photos.add(rel)
            uploaded += 1

    return uploaded


def main() -> None:
    ensure_dirs()
    token = _load_token()
    if not token:
        print(f"[ERROR] Не найден токен синхронизации: {TOKEN_FILE}", flush=True)
        _write_sync_status(False, 0, False, f"Не найден токен: {TOKEN_FILE}")
        sys.exit(1)

    cfg = load_config()
    local_stream_port = int(cfg.get("stream_port", 8502))
    stop_ev = threading.Event()
    shared_state: dict[str, Any] = {"video_live": False}

    def _handle_stop(_sig: int, _frame: Any) -> None:
        stop_ev.set()

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    v_thread = threading.Thread(
        target=_video_pusher_loop,
        args=(local_stream_port, token, stop_ev, shared_state),
        daemon=True,
    )
    v_thread.start()

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}"})
    sent_sigs: dict[str, tuple[int, int]] = {}
    checked_photos: set[str] = set()
    db_state: dict[str, Any] = {}
    synced_total = 0

    print(f"Запускаю WebSocket-поток (12 FPS, {STREAM_WIDTH}px) и инкрементальный SQLite-синк -> {PUBLIC_URL}", flush=True)
    try:
        while not stop_ev.is_set():
            try:
                n = _sync_once(session, sent_sigs, checked_photos, db_state)
                if n > 0:
                    synced_total += n
                    print(f"[{datetime.now():%H:%M:%S}] Синхронизировано записей/файлов: +{n} (всего {synced_total})", flush=True)
                _write_sync_status(True, synced_total, bool(shared_state.get("video_live")))
            except Exception as exc:
                db_state["initialized"] = False
                _write_sync_status(False, synced_total, bool(shared_state.get("video_live")), str(exc)[:180])
                time.sleep(2.5)

            for _ in range(30):
                if stop_ev.is_set():
                    break
                time.sleep(0.1)
    finally:
        stop_ev.set()
        _write_sync_status(False, synced_total, False, "Остановлено")


if __name__ == "__main__":
    main()
