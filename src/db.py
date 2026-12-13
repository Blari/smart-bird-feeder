"""Единая локальная база данных SQLite (WAL) для проекта BirdFeederNPK.

Хранит в одном файле `data/birdfeeder.db`:
- `visits`   — все визиты птиц (`mode='bird'`) и котов (`mode='cat'`);
- `food_log` — замеры уровня семечек в лотке;
- `weather`  — ежедневный архив погоды (Open-Meteo).

Режим WAL + busy_timeout=5000 позволяет безопасно и одновременно:
- записывать визиты из `monitor.py`,
- читать статистику из `dashboard.py`,
- отправлять только новые строки на VPS из `cloud_sync.py`.
"""

from __future__ import annotations

import csv
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from config import DATA_DIR, DB_PATH, VISITS_COLUMNS, VISITS_DIR, WEATHER_CSV

FOOD_COLUMNS = ["timestamp", "date", "hour", "food_pct", "raw_score", "brightness"]
WEATHER_COLUMNS = ["date", "temp_min", "temp_max", "temp_mean", "precip_mm", "sunshine_hr"]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS visits (
    mode         TEXT NOT NULL DEFAULT 'bird',
    visit_id     INTEGER NOT NULL,
    date         TEXT NOT NULL,
    start_time   TEXT NOT NULL,
    end_time     TEXT NOT NULL,
    duration_sec REAL NOT NULL,
    max_conf     REAL NOT NULL,
    max_birds    INTEGER NOT NULL,
    brightness   REAL NOT NULL,
    image_path   TEXT NOT NULL DEFAULT '',
    species      TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (mode, visit_id)
);
CREATE INDEX IF NOT EXISTS idx_visits_mode_date ON visits(mode, date);
CREATE INDEX IF NOT EXISTS idx_visits_mode_species ON visits(mode, species);

CREATE TABLE IF NOT EXISTS coverage (
    mode TEXT NOT NULL, day TEXT NOT NULL, minute INTEGER NOT NULL,
    PRIMARY KEY (mode, day, minute)
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY, happened TEXT NOT NULL, action TEXT NOT NULL,
    feed TEXT NOT NULL, grams REAL, note TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS suggestions (
    mode TEXT NOT NULL, visit_id INTEGER NOT NULL, label TEXT NOT NULL,
    PRIMARY KEY (mode, visit_id)
);
CREATE TABLE IF NOT EXISTS reviews (
    mode TEXT NOT NULL, visit_id INTEGER NOT NULL, species TEXT NOT NULL,
    updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (mode, visit_id)
);
CREATE TABLE IF NOT EXISTS tracks (
    mode TEXT NOT NULL, visit_id INTEGER NOT NULL, track_id INTEGER NOT NULL,
    start TEXT NOT NULL, end TEXT NOT NULL, frames INTEGER NOT NULL,
    species TEXT NOT NULL, conf REAL,
    PRIMARY KEY (mode, visit_id, track_id)
);

CREATE TABLE IF NOT EXISTS food_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  TEXT NOT NULL UNIQUE,
    date       TEXT NOT NULL,
    hour       REAL NOT NULL,
    food_pct   REAL NOT NULL,
    raw_score  REAL NOT NULL,
    brightness REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_food_date ON food_log(date);

CREATE TABLE IF NOT EXISTS weather (
    date        TEXT PRIMARY KEY,
    temp_min    REAL,
    temp_max    REAL,
    temp_mean   REAL,
    precip_mm   REAL,
    sunshine_hr REAL
);
"""


_INITIALIZED_DBS: set[str] = set()


def get_conn(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


@contextmanager
def db_session(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Гарантирует commit/rollback и обязательное закрытие файлового дескриптора SQLite."""
    conn = get_conn(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    key = str(db_path.resolve())
    if key in _INITIALIZED_DBS and db_path.exists():
        return
    with db_session(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)
    _INITIALIZED_DBS.add(key)


def _time_to_hours(t_str: str) -> float:
    parts = str(t_str).split(":")
    if len(parts) < 2:
        return 0.0
    h = int(parts[0])
    m = int(parts[1])
    s = int(parts[2]) if len(parts) > 2 else 0
    return h + m / 60.0 + s / 3600.0


# ── Визиты ────────────────────────────────────────────────────────────────────


def get_max_visit_id(mode: str = "bird", db_path: Path = DB_PATH) -> int:
    init_db(db_path)
    with db_session(db_path) as conn:
        row = conn.execute("SELECT COALESCE(MAX(visit_id), 0) AS mx FROM visits WHERE mode = ?", (mode,)).fetchone()
        return int(row["mx"]) if row else 0


def next_visit_id(mode: str = "bird", db_path: Path = DB_PATH) -> int:
    return get_max_visit_id(mode, db_path) + 1


def insert_visit(mode: str, row: dict[str, Any], db_path: Path = DB_PATH) -> None:
    upsert_visits_batch(mode, [row], db_path=db_path)


def upsert_visits_batch(mode: str, rows: list[dict[str, Any]], db_path: Path = DB_PATH) -> int:
    if not rows:
        return 0
    init_db(db_path)
    params = [
        (
            str(r.get("mode") or mode),
            int(r["visit_id"]),
            str(r["date"]),
            str(r["start_time"]),
            str(r["end_time"]),
            float(r["duration_sec"]),
            float(r["max_conf"]),
            int(r["max_birds"]),
            float(r["brightness"]),
            str(r.get("image_path") or ""),
            str(r.get("species") or ""),
        )
        for r in rows
    ]
    with db_session(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO visits (
                mode, visit_id, date, start_time, end_time,
                duration_sec, max_conf, max_birds, brightness, image_path, species
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )
        for row in rows:
            if row.get("suggestion"):
                conn.execute("INSERT OR REPLACE INTO suggestions VALUES (?,?,?)",
                             (row.get("mode") or mode, row["visit_id"], row["suggestion"]))
            if "tracks" in row:
                key = (row.get("mode") or mode, row["visit_id"])
                conn.execute("DELETE FROM tracks WHERE mode=? AND visit_id=?", key)
                conn.executemany("INSERT INTO tracks VALUES(?,?,?,?,?,?,?,?)",
                                 [(*key, *t) for t in row["tracks"]])
    return len(params)


def count_visits(mode, day, db_path=DB_PATH):
    init_db(db_path)
    with db_session(db_path) as c:
        return c.execute("SELECT COUNT(*) FROM visits WHERE mode=? AND date=?", (mode, day)).fetchone()[0]


def mark_minute(mode, now, db_path=DB_PATH):
    init_db(db_path)
    with db_session(db_path) as c:
        c.execute("INSERT OR IGNORE INTO coverage VALUES (?,?,?)",
                  (mode, now.date().isoformat(), now.hour * 60 + now.minute))


def review_visit(mode, visit_id, species, db_path=DB_PATH):
    init_db(db_path)
    with db_session(db_path) as c:
        key = (mode, int(visit_id))
        if species is None:
            c.execute("DELETE FROM reviews WHERE mode=? AND visit_id=?", key)
        else:
            c.execute("""INSERT OR REPLACE INTO reviews(mode,visit_id,species)
                         SELECT mode,visit_id,? FROM visits WHERE mode=? AND visit_id=?""",
                      (species, *key))


def add_experiment(happened, action, feed, grams, note, db_path=DB_PATH):
    init_db(db_path)
    with db_session(db_path) as c:
        c.execute("INSERT INTO experiments(happened,action,feed,grams,note) VALUES(?,?,?,?,?)",
                  (happened, action, feed, grams, note))


def research_data(mode="bird", db_path=DB_PATH):
    init_db(db_path)
    with db_session(db_path) as c:
        coverage = pd.read_sql_query("SELECT day,minute FROM coverage WHERE mode=? ORDER BY day,minute", c, params=(mode,))
        experiments = pd.read_sql_query("SELECT * FROM experiments ORDER BY happened DESC,id DESC", c)
        tracks = pd.read_sql_query("""SELECT date,visit_id,track_id,start,end,frames,t.species,conf
                                      FROM tracks t JOIN visits USING(mode,visit_id)
                                      WHERE mode=? ORDER BY visit_id DESC,track_id""", c, params=(mode,))
    return coverage, experiments, tracks


def fetch_visits_df(mode: str = "bird", db_path: Path = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT visit_id, date, start_time, end_time, duration_sec,
                   max_conf, max_birds, brightness, image_path,
                   COALESCE(r.species, v.species) AS species, v.species AS model_species,
                   r.updated IS NOT NULL AS reviewed, COALESCE(s.label, '') AS suggestion
            FROM visits v LEFT JOIN reviews r USING(mode,visit_id) LEFT JOIN suggestions s USING(mode,visit_id)
            WHERE mode = ?
            ORDER BY date ASC, start_time ASC, visit_id ASC
            """,
            (mode,),
        ).fetchall()
    if not rows:
        return pd.DataFrame(columns=VISITS_COLUMNS + ["model_species", "suggestion", "reviewed", "start_hour", "end_hour"])
    df = pd.DataFrame([dict(r) for r in rows], columns=VISITS_COLUMNS + ["model_species", "suggestion", "reviewed"])
    df["visit_id"] = pd.to_numeric(df["visit_id"], errors="coerce").fillna(0).astype(int)
    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce").fillna(0.0)
    df["max_conf"] = pd.to_numeric(df["max_conf"], errors="coerce").fillna(0.0)
    df["max_birds"] = pd.to_numeric(df["max_birds"], errors="coerce").fillna(1).astype(int)
    df["brightness"] = pd.to_numeric(df["brightness"], errors="coerce").fillna(0.0)
    df["image_path"] = df["image_path"].fillna("").astype(str)
    df["species"] = df["species"].fillna("").astype(str)
    df["start_hour"] = df["start_time"].map(_time_to_hours)
    df["end_hour"] = df["end_time"].map(_time_to_hours)
    return df.reset_index(drop=True)


def fetch_visits_after(mode: str, after_id: int, limit: int = 500, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT mode, visit_id, date, start_time, end_time, duration_sec,
                   max_conf, max_birds, brightness, image_path, species
            FROM visits
            WHERE mode = ? AND visit_id > ?
            ORDER BY visit_id ASC
            LIMIT ?
            """,
            (mode, int(after_id), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def clear_visits(mode: str = "bird", db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    with db_session(db_path) as conn:
        for table in ("suggestions", "reviews", "tracks", "coverage", "visits"):
            conn.execute(f"DELETE FROM {table} WHERE mode = ?", (mode,))


# ── Лог корма ─────────────────────────────────────────────────────────────────


def insert_food_log(row: dict[str, Any], db_path: Path = DB_PATH) -> None:
    upsert_food_batch([row], db_path=db_path)


def upsert_food_batch(rows: list[dict[str, Any]], db_path: Path = DB_PATH) -> int:
    if not rows:
        return 0
    init_db(db_path)
    params = [
        (
            str(r["timestamp"]),
            str(r["date"]),
            float(r["hour"]),
            float(r["food_pct"]),
            float(r["raw_score"]),
            float(r["brightness"]),
        )
        for r in rows
    ]
    with db_session(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO food_log (
                timestamp, date, hour, food_pct, raw_score, brightness
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            params,
        )
    return len(params)


def get_max_food_ts(db_path: Path = DB_PATH) -> str:
    init_db(db_path)
    with db_session(db_path) as conn:
        row = conn.execute("SELECT COALESCE(MAX(timestamp), '') AS mx FROM food_log").fetchone()
        return str(row["mx"]) if row else ""


def fetch_food_after(after_ts: str, limit: int = 500, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT timestamp, date, hour, food_pct, raw_score, brightness
            FROM food_log
            WHERE timestamp > ?
            ORDER BY timestamp ASC
            LIMIT ?
            """,
            (str(after_ts), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def fetch_food_df(db_path: Path = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT timestamp, date, hour, food_pct, raw_score, brightness FROM food_log ORDER BY timestamp ASC"
        ).fetchall()
    if not rows:
        return pd.DataFrame(columns=FOOD_COLUMNS)
    df = pd.DataFrame([dict(r) for r in rows], columns=FOOD_COLUMNS)
    for col in ("hour", "food_pct", "raw_score", "brightness"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["food_pct"]).reset_index(drop=True)


# ── Погода ────────────────────────────────────────────────────────────────────


def upsert_weather_rows(rows: list[dict[str, Any]], db_path: Path = DB_PATH) -> int:
    if not rows:
        return 0
    init_db(db_path)
    params = []
    for r in rows:
        def _f(v: Any) -> float | None:
            if v is None or v == "" or pd.isna(v):
                return None
            return float(v)

        params.append(
            (
                str(r["date"]),
                _f(r.get("temp_min")),
                _f(r.get("temp_max")),
                _f(r.get("temp_mean")),
                _f(r.get("precip_mm")),
                _f(r.get("sunshine_hr")),
            )
        )
    with db_session(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO weather (
                date, temp_min, temp_max, temp_mean, precip_mm, sunshine_hr
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            params,
        )
    return len(params)


def fetch_weather_df(db_path: Path = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT date, temp_min, temp_max, temp_mean, precip_mm, sunshine_hr FROM weather ORDER BY date ASC"
        ).fetchall()
    if not rows:
        return pd.DataFrame(columns=WEATHER_COLUMNS)
    df = pd.DataFrame([dict(r) for r in rows], columns=WEATHER_COLUMNS)
    df["date"] = df["date"].astype(str)
    return df


def fetch_all_weather_dicts(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT date, temp_min, temp_max, temp_mean, precip_mm, sunshine_hr FROM weather ORDER BY date ASC"
        ).fetchall()
    return [dict(r) for r in rows]


# ── Безопасная разовая миграция старых CSV -> SQLite (CSV сохраняются как бэкап) ──


def _read_visits_csv_safe(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
    out: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return []
        for raw in reader:
            if not raw:
                continue
            if len(raw) < len(VISITS_COLUMNS):
                raw = raw + [""] * (len(VISITS_COLUMNS) - len(raw))
            elif len(raw) > len(VISITS_COLUMNS):
                raw = raw[: len(VISITS_COLUMNS)]
            item = dict(zip(VISITS_COLUMNS, raw))
            try:
                out.append(
                    {
                        "visit_id": int(float(item["visit_id"])),
                        "date": str(item["date"]),
                        "start_time": str(item["start_time"]),
                        "end_time": str(item["end_time"]),
                        "duration_sec": float(item["duration_sec"]),
                        "max_conf": float(item["max_conf"]),
                        "max_birds": int(float(item["max_birds"])),
                        "brightness": float(item["brightness"]),
                        "image_path": str(item.get("image_path") or ""),
                        "species": str(item.get("species") or ""),
                    }
                )
            except Exception:
                continue
    return out


def migrate_csv_to_db(db_path: Path = DB_PATH) -> dict[str, int]:
    """Переносит существующие CSV в SQLite без удаления исходных CSV."""
    init_db(db_path)
    counts = {"bird": 0, "cat": 0, "food": 0, "weather": 0}

    for mode in ("bird", "cat"):
        csv_p = VISITS_DIR / mode / "visits.csv"
        rows = _read_visits_csv_safe(csv_p)
        if rows:
            counts[mode] = upsert_visits_batch(mode, rows, db_path=db_path)

    food_csv = VISITS_DIR / "bird" / "food_log.csv"
    if food_csv.exists() and food_csv.stat().st_size > 0:
        try:
            fdf = pd.read_csv(food_csv)
            frows = fdf.dropna(subset=["timestamp", "food_pct"]).to_dict(orient="records")
            counts["food"] = upsert_food_batch(frows, db_path=db_path)
        except Exception:
            pass

    if WEATHER_CSV.exists() and WEATHER_CSV.stat().st_size > 0:
        try:
            wdf = pd.read_csv(WEATHER_CSV)
            wrows = wdf.dropna(subset=["date"]).to_dict(orient="records")
            counts["weather"] = upsert_weather_rows(wrows, db_path=db_path)
        except Exception:
            pass

    return counts


if __name__ == "__main__":
    res = migrate_csv_to_db()
    print("SQLITE_MIGRATION_OK:", res, "| db:", DB_PATH)
