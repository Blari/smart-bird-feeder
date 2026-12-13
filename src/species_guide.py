"""Полевой справочник гостей кормушки и управление медиагалереей (фото и MP4-клипы)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from config import CLIP_REQUEST_PATH, GALLERY_DIR

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".webm"}

SPECIES_CATALOG: list[dict[str, Any]] = [
    {
        "key": "Синица",
        "slug": "great_tit",
        "title": "Большая синица",
        "latin": "Parus major",
        "bel": "Сініца вялікая",
        "badge": "Главный гость",
        "looks": (
            "Глянцевая чёрная шапочка, ярко-белые щёки и лимонно-жёлтая грудка "
            "с широким чёрным «галстуком» вдоль всего животика (у самцов галстук шире)."
        ),
        "diet": "Нежареные семена подсолнечника, несолёное сало, орехи; летом — гусеницы и насекомые.",
        "fact": (
            "Зимой за короткий световой день синице нужно съесть корма почти столько же, сколько весит она сама, "
            "а за ночь она может потерять до 10% массы тела."
        ),
        "always_show": True,
    },
    {
        "key": "Лазоревка",
        "slug": "blue_tit",
        "title": "Обыкновенная лазоревка",
        "latin": "Cyanistes caeruleus",
        "bel": "Сініца-блакітніца",
        "badge": "Редкий красивый гость",
        "looks": (
            "Небесно-голубая шапочка с белым лбом и бровью, тонкая тёмно-синяя полоска "
            "прямо через глаза и чисто-жёлтая грудка без длинного чёрного галстука."
        ),
        "diet": "Семечки подсолнечника, дроблёные орехи, зимой ловко достаёт личинок из-под тонких веток.",
        "fact": (
            "Заметно мельче и проворнее большой синицы (весит всего ~11 г), но при этом очень смелая "
            "и часто сама прогоняет с кормушки более крупных птиц."
        ),
        "always_show": True,
    },
    {
        "key": "Поползень",
        "slug": "nuthatch",
        "title": "Обыкновенный поползень",
        "latin": "Sitta europaea",
        "bel": "Поўзік",
        "badge": "Акробат кормушки",
        "looks": (
            "Сизая голубовато-серая спинка, рыжеватые бока, длинный острый клюв, "
            "короткий хвост и чёткая чёрная полоска через глаз."
        ),
        "diet": "Крупные семечки, фундук, жёлуди; любит забирать сразу по 2–3 семечки и прятать их в трещины коры.",
        "fact": (
            "Единственная птица в наших лесах, которая умеет уверенно бегать по вертикальному стволу дерева "
            "вниз головой, не опираясь на хвост."
        ),
        "always_show": True,
    },
    {
        "key": "Воробей",
        "slug": "sparrow",
        "title": "Воробей",
        "latin": "Passer montanus / domesticus",
        "bel": "Верабей",
        "badge": "Стайный визитёр",
        "looks": (
            "Коричнево-пегая спинка, коренастый клюв для лущения зерна; "
            "у полевого воробья — каштановая шапочка и чёрное пятнышко на белой щеке."
        ),
        "diet": "Просо, овсяные хлопья, крошки зерна и семечки; часто прилетают небольшой дружной стайкой.",
        "fact": (
            "Воробьи общаются короткими сигналами тревоги и сбора — если один разведчик нашёл полную кормушку, "
            "через несколько минут рядом появляется вся компания."
        ),
        "always_show": True,
    },
    {
        "key": "Дубонос",
        "slug": "hawfinch",
        "title": "Обыкновенный дубонос",
        "latin": "Coccothraustes coccothraustes",
        "bel": "Звычайны таўстадзюб",
        "badge": "Редкий гость",
        "looks": "Мощный конический клюв, чёрное пятно под ним и широкая светлая полоса на тёмном крыле.",
        "diet": "Семена деревьев и ядра косточек вишни. У кормушки выбирает семечки подсолнечника.",
        "fact": "Зимой клюв у дубоноса светлый, а к сезону гнездования становится синевато-серым.",
        "always_show": True,
    },
    {
        "key": "Снегирь",
        "slug": "bullfinch",
        "title": "Обыкновенный снегирь",
        "latin": "Pyrrhula pyrrhula",
        "bel": "Гіль",
        "badge": "Зимний гость",
        "looks": (
            "Чёрная шапочка и толстый короткий клюв; у самца — насыщенно-алая грудка, "
            "у самки — спокойная серо-розовая."
        ),
        "diet": "Семена ясеня, клёна, ягоды рябины и семена подсолнечника (ест неторопливо и солидно).",
        "fact": (
            "Снегири живут в Беларуси круглый год, просто летом прячутся в густых хвойных лесах "
            "и выходят ближе к домам и кормушкам только в холода."
        ),
        "always_show": False,
    },
]

_KEY_TO_SLUG = {item["key"]: item["slug"] for item in SPECIES_CATALOG}
_SLUG_TO_ITEM = {item["slug"]: item for item in SPECIES_CATALOG}


def species_to_slug(name: str) -> str:
    clean = str(name or "").strip()
    if clean in _KEY_TO_SLUG:
        return _KEY_TO_SLUG[clean]
    return "other"


def get_species_media(slug: str) -> tuple[list[Path], list[Path]]:
    base = GALLERY_DIR / slug
    p_dir = base / "photos"
    v_dir = base / "videos"
    photos = sorted([p for p in p_dir.iterdir() if p.is_file() and p.suffix.lower() in PHOTO_EXTS]) if p_dir.exists() else []
    videos = sorted([v for v in v_dir.iterdir() if v.is_file() and v.suffix.lower() in VIDEO_EXTS], reverse=True) if v_dir.exists() else []
    return photos, videos


def save_gallery_media(slug: str, filename: str, raw: bytes, kind: str = "photos") -> Path:
    sub = "videos" if kind == "videos" else "photos"
    target_dir = GALLERY_DIR / slug / sub
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    target = target_dir / safe_name
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, target)
    return target


def delete_gallery_media(path: Path) -> None:
    try:
        resolved = path.resolve()
        resolved.relative_to(GALLERY_DIR.resolve())
        resolved.unlink(missing_ok=True)
    except Exception:
        pass


def request_clip_capture(slug: str, seconds: int = 8) -> Path:
    """Пишет короткую команду в live/clip_request.json, которую подхватывает monitor.py."""
    CLIP_REQUEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "slug": slug,
        "seconds": int(seconds),
        "requested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ts": datetime.now().timestamp(),
    }
    tmp = CLIP_REQUEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, CLIP_REQUEST_PATH)
    return CLIP_REQUEST_PATH


def save_frames_as_mp4(
    jpegs: list[bytes],
    out_path: Path,
    fps: float = 10.0,
    max_width: int = 960,
) -> tuple[bool, str]:
    """Кодирует последовательность JPEG-кадров в универсальный H.264 MP4 (играет на iOS/Android/ПК)."""
    if len(jpegs) < 8:
        return False, "Недостаточно кадров в буфере (нужно хотя бы 1–2 секунды эфира)."
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False, "ffmpeg не найден в PATH."

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_path.with_name(out_path.stem + "_tmp.mp4")
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-r",
        f"{max(4.0, min(20.0, fps)):.2f}",
        "-i",
        "-",
        "-vf",
        f"scale='min({int(max_width)},iw)':-2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creation_flags,
        )
        assert proc.stdin is not None
        for jpg in jpegs:
            proc.stdin.write(jpg)
        proc.stdin.close()
        err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace").strip()
        rc = proc.wait(timeout=30)
        if rc != 0 or not tmp_mp4.exists() or tmp_mp4.stat().st_size < 1024:
            tmp_mp4.unlink(missing_ok=True)
            return False, f"Ошибка ffmpeg (код {rc}): {err[:180]}"
        os.replace(tmp_mp4, out_path)
        kb = round(out_path.stat().st_size / 1024.0, 0)
        return True, f"Клип сохранён: {out_path.name} ({kb:.0f} КБ)"
    except Exception as exc:
        tmp_mp4.unlink(missing_ok=True)
        return False, f"Не удалось записать клип: {exc}"
