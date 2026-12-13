"""Интерактивное обучение (Human-in-the-Loop) своего классификатора имён/видов на YOLO-cls."""

from __future__ import annotations

import json
import random
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment]

from config import CUSTOM_CLS_DIR, DATASET_DIR, INBOX_DIR, MODELS_DIR, TRAINER_DIR, ensure_dirs

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def get_inbox_dir(mode: str) -> Path:
    d = INBOX_DIR / mode
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_dataset_dir(mode: str) -> Path:
    d = DATASET_DIR / mode
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_custom_model_paths(mode: str) -> tuple[Path, Path]:
    CUSTOM_CLS_DIR.mkdir(parents=True, exist_ok=True)
    return CUSTOM_CLS_DIR / f"{mode}_cls.pt", CUSTOM_CLS_DIR / f"{mode}_cls.json"


def load_custom_model_meta(mode: str) -> dict[str, Any] | None:
    model_pt, meta_json = get_custom_model_paths(mode)
    if not model_pt.exists() or not meta_json.exists():
        return None
    try:
        return json.loads(meta_json.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_inbox_crop(mode: str, crop_bgr: np.ndarray, max_files: int = 180) -> Path | None:
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 24 or crop_bgr.shape[1] < 24:
        return None
    inbox = get_inbox_dir(mode)
    existing = sorted(inbox.glob("*.jpg"))
    if len(existing) >= max_files:
        for old in existing[: len(existing) - max_files + 1]:
            old.unlink(missing_ok=True)
    fname = inbox / f"crop_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    ok, buf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return None
    fname.write_bytes(buf.tobytes())
    return fname


def list_inbox_crops(mode: str) -> list[Path]:
    inbox = get_inbox_dir(mode)
    return sorted([p for p in inbox.iterdir() if p.suffix.lower() in IMAGE_EXTS], reverse=True)


def label_inbox_crop(crop_path: Path, mode: str, class_name: str | None) -> None:
    """Переносит кроп в папку класса (или удаляет, если class_name is None)."""
    if not crop_path.exists():
        return
    if class_name is None:
        crop_path.unlink(missing_ok=True)
        return
    cls_dir = get_dataset_dir(mode) / class_name.strip()
    cls_dir.mkdir(parents=True, exist_ok=True)
    dst = cls_dir / crop_path.name
    shutil.move(str(crop_path), str(dst))


def save_uploaded_samples(mode: str, class_name: str, uploaded_files: list[Any]) -> int:
    cls_dir = get_dataset_dir(mode) / class_name.strip()
    cls_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for uf in uploaded_files:
        raw = uf.getvalue()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        # Приводим слишком большие фото с телефона к аккуратному размеру <= 640 px
        h, w = img.shape[:2]
        scale = min(1.0, 640.0 / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        out = cls_dir / f"upload_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            out.write_bytes(buf.tobytes())
            saved += 1
    return saved


def list_class_samples(mode: str, class_name: str) -> list[Path]:
    cdir = get_dataset_dir(mode) / class_name.strip()
    if not cdir.exists():
        return []
    return sorted([p for p in cdir.iterdir() if p.suffix.lower() in IMAGE_EXTS], reverse=True)


def move_or_delete_sample(sample_path: Path, mode: str, new_class: str | None) -> None:
    if not sample_path.exists():
        return
    if new_class is None:
        sample_path.unlink(missing_ok=True)
        return
    dst_dir = get_dataset_dir(mode) / new_class.strip()
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / sample_path.name
    if dst != sample_path:
        shutil.move(str(sample_path), str(dst))


def get_dataset_stats(mode: str, configured_classes: list[str] | None = None) -> dict[str, int]:
    root = get_dataset_dir(mode)
    stats: dict[str, int] = {}
    if configured_classes:
        for c in configured_classes:
            stats[c] = 0
    for sub in sorted(root.iterdir()):
        if sub.is_dir():
            cnt = sum(1 for p in sub.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            stats[sub.name] = cnt
    return stats


def _get_base_cls_weights() -> Path:
    """Берёт yolo26n-cls.pt (или откатывается на yolo11n-cls.pt)."""
    for name in ("yolo26n-cls.pt", "yolo11n-cls.pt"):
        p = MODELS_DIR / name
        if p.exists():
            return p
    return MODELS_DIR / "yolo26n-cls.pt"


def split_samples(images: list[Path]) -> tuple[list[Path], list[Path]]:
    """Держим серии соседних кадров вместе, чтобы не завышать оценку."""
    groups = []
    last = None
    for image in sorted(images):
        match = re.match(r"crop_([0-9]{8}_[0-9]{6})", image.name)
        stamp = datetime.strptime(match[1], "%Y%m%d_%H%M%S") if match else None
        if not stamp or not last or (stamp - last).total_seconds() > 60:
            groups.append([])
        groups[-1].append(image)
        last = stamp
    if len(groups) < 2:
        return images, []
    random.Random(42).shuffle(groups)
    groups.sort(key=len)
    # Выбираем целые серии, близкие по сумме к 20% класса.
    goal = max(1, round(len(images) * .2))
    valid = []
    while len(groups) > 1 and len(valid) < goal:
        idx = min(range(len(groups)), key=lambda i: abs(goal - len(valid) - len(groups[i])))
        if valid and len(groups[idx]) > 2 * (goal - len(valid)):
            break
        valid.extend(groups.pop(idx))
    return [p for g in groups for p in g], valid


def train_custom_classifier(mode: str, epochs: int = 18, *, candidate: bool = False) -> tuple[bool, str, dict[str, Any] | None]:
    """Обучает свой лёгкий классификатор YOLO-cls на размеченных фото в data/trainer/dataset/{mode}/."""
    ensure_dirs()
    ds_root = get_dataset_dir(mode)
    class_dirs = [
        d for d in sorted(ds_root.iterdir())
        if d.is_dir() and sum(1 for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS) >= 3
    ]
    if len(class_dirs) < 2:
        return False, "Нужно минимум 2 класса, и в каждом хотя бы по 3 фото (лучше 10–20).", None

    # Используем ASCII-имена папок (cls_00, cls_01...), чтобы Windows/Ultralytics не спотыкались о кириллицу
    split_dir = TRAINER_DIR / f"_split_{mode}"
    if split_dir.exists():
        shutil.rmtree(split_dir, ignore_errors=True)

    id_to_name: dict[str, str] = {}
    counts: dict[str, int] = {}
    rng = random.Random(42)
    val_counts = {}

    for idx, cdir in enumerate(class_dirs):
        key = f"cls_{idx:02d}"
        id_to_name[key] = cdir.name
        imgs = [p for p in cdir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        counts[cdir.name] = len(imgs)
        train_imgs, val_imgs = split_samples(imgs)
        if not val_imgs:
            return False, f"{cdir.name} — нужны фото минимум из двух разных серий с интервалом более минуты.", None
        val_counts[cdir.name] = len(val_imgs)
        if mode == "bird":
            # Ограничиваем перевес самого частого вида, дублируем только обучающие фото.
            train_imgs = rng.sample(train_imgs, min(len(train_imgs), 180))
            train_imgs += rng.choices(train_imgs, k=max(0, 60 - len(train_imgs)))

        t_dst = split_dir / "train" / key
        v_dst = split_dir / "val" / key
        t_dst.mkdir(parents=True, exist_ok=True)
        v_dst.mkdir(parents=True, exist_ok=True)

        for i, p in enumerate(train_imgs):
            shutil.copy2(p, t_dst / f"{i}_{p.name}")
        for p in val_imgs:
            shutil.copy2(p, v_dst / p.name)

    t0 = time.perf_counter()
    base_pt = _get_base_cls_weights()
    try:
        model = YOLO(str(base_pt))
    except Exception:
        base_pt = MODELS_DIR / "yolo11n-cls.pt"
        model = YOLO(str(base_pt))

    run_dir = TRAINER_DIR / "_runs"
    results = model.train(
        data=str(split_dir),
        epochs=epochs,
        imgsz=224,
        batch=16,
        device="cpu",
        workers=0,
        project=str(run_dir),
        name=f"train_{mode}",
        exist_ok=True,
        verbose=False,
        plots=False,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = Path(results.save_dir) / "weights" / "last.pt"
    if not best_pt.exists():
        return False, "Обучение завершилось, но файл весов не найден.", None

    out_pt, out_meta = get_custom_model_paths(mode)
    if candidate:
        out_pt = out_pt.with_stem(out_pt.stem + "_candidate")
        out_meta = out_meta.with_stem(out_meta.stem + "_candidate")
    shutil.copy2(best_pt, out_pt)

    # Маппинг числового индекса модели -> русское имя
    trained_model = YOLO(str(out_pt))
    raw_names = trained_model.names  # {0: 'cls_00', 1: 'cls_01', ...}
    idx_to_ru = {str(k): id_to_name.get(str(v), str(v)) for k, v in raw_names.items()}

    correct = {}
    for key, name in id_to_name.items():
        paths = sorted((split_dir / "val" / key).iterdir())
        predictions = trained_model.predict([str(p) for p in paths], imgsz=224, device="cpu", verbose=False, batch=16)
        correct[name] = sum(raw_names[int(pred.probs.top1)] == key for pred in predictions)
    top1 = round(100 * sum(correct.values()) / sum(val_counts.values()), 1)

    elapsed = round(time.perf_counter() - t0, 1)
    meta = {
        "mode": mode,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "base_model": base_pt.name,
        "epochs": epochs,
        "elapsed_sec": elapsed,
        "accuracy_top1_pct": top1,
        "classes": idx_to_ru,
        "counts": counts,
        "validation_counts": val_counts,
        "validation_correct": correct,
        "split": "series_60s",
    }
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Убираем временную разбивку
    shutil.rmtree(split_dir, ignore_errors=True)
    return True, f"Модель обучена за {elapsed} с! Точность на проверке: {top1 if top1 is not None else '—'}%.", meta
