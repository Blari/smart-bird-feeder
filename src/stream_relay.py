"""Лёгкий сервер-ретранслятор и приёмник синхронизации для публичного VPS (BirdFeederNPK).

Запускает три внутренних сервера (проксируются через Nginx):
1. 127.0.0.1:8502 (/birds-stream/) — публичный MJPEG-ретранслятор для 30+ зрителей + GET /health.
2. 127.0.0.1:18503 (/birds-ingest/) — защищённый токеном HTTP-приёмник файлов data/ (CSV, JSON, фото).
3. 127.0.0.1:18504 (/birds-ingest/ws) — защищённый токеном WebSocket-приёмник живого видео (10–15 FPS без задержек).
"""

from __future__ import annotations

import hmac
import json
import os
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from websockets.sync.server import serve as ws_serve

from db import (
    get_max_food_ts,
    get_max_visit_id,
    init_db,
    upsert_food_batch,
    upsert_visits_batch,
    upsert_weather_rows,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = (ROOT_DIR / "data").resolve()
LIVE_FRAME_PATH = DATA_DIR / "live" / "frame.jpg"

PUBLIC_PORT = int(os.environ.get("BIRD_RELAY_PORT", "8502"))
SYNC_PORT = int(os.environ.get("BIRD_SYNC_PORT", "18503"))
WS_PORT = int(os.environ.get("BIRD_WS_PORT", "18504"))
INGEST_TOKEN = os.environ.get("BIRD_INGEST_TOKEN", "").strip()

ALLOWED_EXTS = {".csv", ".json", ".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm", ".txt"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class StreamHub:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: bytes | None = None
        self._seq: int = 0
        self._last_live_ts: float = 0.0
        self._viewers: int = 0
        self._client_sid: str = ""
        self._client_seq: int = -1

    def publish_live(self, jpg: bytes, client_sid: str = "", client_seq: int | None = None) -> None:
        with self._cond:
            if client_sid and client_seq is not None:
                if client_sid == self._client_sid and client_seq <= self._client_seq:
                    return
                self._client_sid = client_sid
                self._client_seq = client_seq
            self._frame = jpg
            self._seq += 1
            self._last_live_ts = time.time()
            self._cond.notify_all()

    def is_live(self, max_age_sec: float = 8.0) -> bool:
        with self._cond:
            return self._last_live_ts > 0 and (time.time() - self._last_live_ts) <= max_age_sec

    def health(self) -> dict[str, Any]:
        with self._cond:
            age = round(time.time() - self._last_live_ts, 2) if self._last_live_ts > 0 else None
            live = age is not None and age <= 8.0
            kb = round(len(self._frame) / 1024.0, 1) if self._frame else 0.0
            return {"live": live, "age_sec": age, "viewers": self._viewers, "seq": self._seq, "frame_kb": kb}

    def add_viewer(self, delta: int) -> None:
        with self._cond:
            self._viewers = max(0, self._viewers + delta)

    def wait_next(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._seq, self._frame


def _token_ok(auth_header: str) -> bool:
    if not INGEST_TOKEN:
        return False
    if not auth_header.startswith("Bearer "):
        return False
    return hmac.compare_digest(auth_header[7:].strip(), INGEST_TOKEN)


def _safe_data_target(rel_path: str) -> Path | None:
    clean = rel_path.replace("\\", "/").lstrip("/")
    if not clean or ".." in clean.split("/"):
        return None
    if clean.startswith("data/"):
        clean = clean[5:]
    target = (DATA_DIR / clean).resolve()
    try:
        target.relative_to(DATA_DIR)
    except ValueError:
        return None
    if target.suffix.lower() not in ALLOWED_EXTS:
        return None
    return target


def make_public_handler(hub: StreamHub):
    class PublicHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path in ("/health", "/birds-stream/health"):
                payload = json.dumps(hub.health()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if path in ("/stream", "/", "/birds-stream/stream"):
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private, no-store")
                self.send_header("Pragma", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                hub.add_viewer(1)
                seq = 0
                try:
                    while True:
                        seq, jpg = hub.wait_next(seq, timeout=1.0)
                        if not hub.is_live():
                            if LIVE_FRAME_PATH.exists():
                                try:
                                    jpg = LIVE_FRAME_PATH.read_bytes()
                                except Exception:
                                    jpg = None
                        if not jpg:
                            time.sleep(0.5)
                            continue
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        if not hub.is_live():
                            time.sleep(1.0)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    hub.add_viewer(-1)
                return

            self.send_response(404)
            self.end_headers()

    return PublicHandler


def make_ingest_handler(hub: StreamHub):
    class SyncIngestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not _token_ok(self.headers.get("Authorization", "")):
                self._send_json(403, {"ok": False, "error": "forbidden"})
                return
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in ("/ping", "/birds-ingest/ping"):
                self._send_json(200, {"ok": True, "health": hub.health()})
                return
            if parsed.path in ("/db_cursor", "/birds-ingest/db_cursor"):
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "bird_max_id": get_max_visit_id("bird"),
                        "food_max_ts": get_max_food_ts(),
                    },
                )
                return
            self._send_json(404, {"ok": False})

        def do_POST(self) -> None:
            if not _token_ok(self.headers.get("Authorization", "")):
                self._send_json(403, {"ok": False, "error": "forbidden"})
                return
            parsed = urllib.parse.urlsplit(self.path)
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length < 0 or length > MAX_UPLOAD_BYTES:
                self._send_json(413, {"ok": False})
                return
            body = self.rfile.read(length) if length > 0 else b""

            if parsed.path in ("/frame", "/birds-ingest/frame"):
                if len(body) > 512 and body[:2] == b"\xff\xd8":
                    qs = urllib.parse.parse_qs(parsed.query)
                    sid = (qs.get("sid") or [""])[0]
                    cseq_raw = (qs.get("seq") or [""])[0]
                    cseq = int(cseq_raw) if cseq_raw.isdigit() else None
                    hub.publish_live(body, client_sid=sid, client_seq=cseq)
                    self._send_json(200, {"ok": True})
                else:
                    self._send_json(400, {"ok": False, "error": "bad_jpeg"})
                return

            if parsed.path in ("/check", "/birds-ingest/check"):
                try:
                    paths = json.loads(body.decode("utf-8"))
                    out: dict[str, int] = {}
                    for rel in paths:
                        t = _safe_data_target(str(rel))
                        if t is not None and t.exists():
                            out[str(rel)] = t.stat().st_size
                    self._send_json(200, out)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path in ("/db_sync", "/birds-ingest/db_sync"):
                try:
                    payload = json.loads(body.decode("utf-8"))
                    v_n = upsert_visits_batch("bird", payload.get("visits") or [])
                    f_n = upsert_food_batch(payload.get("food") or [])
                    w_n = upsert_weather_rows(payload.get("weather") or [])
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "visits": v_n,
                            "food": f_n,
                            "weather": w_n,
                            "bird_max_id": get_max_visit_id("bird"),
                            "food_max_ts": get_max_food_ts(),
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if parsed.path in ("/sync", "/birds-ingest/sync"):
                qs = urllib.parse.parse_qs(parsed.query)
                rel = (qs.get("path") or [""])[0]
                target = _safe_data_target(rel)
                if target is None:
                    self._send_json(400, {"ok": False, "error": "bad_path"})
                    return
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_name(target.name + f".{threading.get_ident()}.tmp")
                    tmp.write_bytes(body)
                    os.replace(tmp, target)
                    self._send_json(200, {"ok": True, "bytes": len(body)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"ok": False})

    return SyncIngestHandler


def _run_ws_server(hub: StreamHub) -> None:
    def _handler(ws) -> None:
        auth = ""
        try:
            auth = ws.request.headers.get("Authorization", "")
        except Exception:
            pass
        if not _token_ok(auth):
            ws.close(1008, "forbidden")
            return
        try:
            for msg in ws:
                if isinstance(msg, (bytes, bytearray)) and len(msg) > 512 and msg[:2] == b"\xff\xd8":
                    hub.publish_live(bytes(msg))
        except Exception:
            pass

    while True:
        try:
            with ws_serve(_handler, "127.0.0.1", WS_PORT, max_size=4 * 1024 * 1024) as server:
                server.serve_forever()
        except Exception as exc:
            print(f"[WARN] WS server error ({exc}), restarting in 1s...", flush=True)
            time.sleep(1.0)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    hub = StreamHub()

    sync_srv = ThreadingHTTPServer(("127.0.0.1", SYNC_PORT), make_ingest_handler(hub))
    sync_srv.daemon_threads = True
    threading.Thread(target=sync_srv.serve_forever, daemon=True).start()
    threading.Thread(target=_run_ws_server, args=(hub,), daemon=True).start()

    pub_srv = ThreadingHTTPServer(("127.0.0.1", PUBLIC_PORT), make_public_handler(hub))
    pub_srv.daemon_threads = True
    print(
        f"BirdFeeder Relay listening: public=127.0.0.1:{PUBLIC_PORT}, ingest=127.0.0.1:{SYNC_PORT}, ws=127.0.0.1:{WS_PORT}",
        flush=True,
    )
    try:
        pub_srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pub_srv.shutdown()
        sync_srv.shutdown()


if __name__ == "__main__":
    main()
