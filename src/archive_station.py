"""Копии SQLite и снимков без блокировки монитора на время копирования файлов."""
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading

from config import DATA_DIR

ROOT = DATA_DIR / "backups"
_lock = threading.Lock()


def backup(data=DATA_DIR, *, manual=False):
    data = Path(data)
    root = data / "backups"
    root.mkdir(exist_ok=True)
    tag = datetime.now().strftime("manual-%Y%m%d-%H%M%S-%f" if manual else "daily-%Y%m%d")
    dest = root / tag
    if (dest / "manifest.json").exists():
        return dest
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        with closing(sqlite3.connect((data / "birdfeeder.db").as_uri() + "?mode=ro", uri=True)) as src, \
                closing(sqlite3.connect(folder / "birdfeeder.db")) as db:
            src.backup(db)
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Повреждена копия SQLite")
            rows = db.execute("SELECT image_path FROM visits WHERE image_path<>''").fetchall()
        if (data / "config.json").exists():
            shutil.copy2(data / "config.json", folder)
        missing = []
        for (rel,) in rows:
            path = (data.parent / rel).resolve()
            if not path.is_relative_to((data / "visits").resolve()) or not path.is_file():
                missing.append(rel)
                continue
            target = root / "photos" / path.relative_to(data / "visits")
            if target.is_file() and target.stat().st_size == path.stat().st_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = folder / "photo.tmp"
            shutil.copy2(path, partial)
            partial.replace(target)
        (folder / "manifest.json").write_text(json.dumps({
            "created": datetime.now().isoformat(timespec="seconds"),
            "photos": len(rows) - len(missing), "missing": missing,
        }, ensure_ascii=False), encoding="utf-8")
        if not dest.exists():
            folder.rename(dest)
    return dest


def daily_backup():
    if not _lock.acquire(blocking=False):
        return

    def work():
        try:
            print("Копия наблюдений", backup(), flush=True)
        except Exception as exc:
            print("Ошибка резервного копирования", exc, flush=True)
        finally:
            _lock.release()

    threading.Thread(target=work, daemon=True).start()


if __name__ == "__main__":
    print(backup())
