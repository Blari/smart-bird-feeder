"""Гибридный мониторинг кормушки: OpenCV (движение в ROI) -> YOLO26m/s/n (OpenVINO).

В живом кадре отображает «рентген работы ИИ»:
  - ярко-зелёные рамки: целевой объект (bird / cat)
  - голубые рамки: другие распознанные объекты, отфильтрованные нейросетью (person, chair и т.д.)
  - янтарные рамки: зоны движения детектора OpenCV
  - нижняя панель телеметрии: что прямо сейчас видит нейросеть, задержка мс, статус визита
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from config import (
    BIRD_CLASS_ID,
    CLIP_REQUEST_PATH,
    GALLERY_DIR,
    LIVE_FRAME_PATH,
    LIVE_RAW_FRAME_PATH,
    LIVE_STATUS_PATH,
    ROOT_DIR,
    TARGET_PRESETS,
    REVIEW_BIRD_CLASSES,
    VISITS_COLUMNS,
    YOLO26_OV,
    YOLO26_PT,
    YOLO26M_OV,
    YOLO26M_PT,
    YOLO26S_OV,
    YOLO26S_PT,
    YOLO26X_OV,
    YOLO26X_PT,
    ensure_dirs,
    get_visits_paths,
    load_config,
    roi_to_pixels,
)
from archive_station import daily_backup
from tracking import Track, associate, confirmed
from db import count_visits, mark_minute
from db import insert_visit as db_insert_visit, next_visit_id as db_next_visit_id
from food_meter import append_food_log, compute_seed_profile_and_score, score_to_percent
from species_guide import save_frames_as_mp4, species_to_slug
from trainer import get_custom_model_paths, load_custom_model_meta, save_inbox_crop


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cls_id: int
    label: str
    is_target: bool
    custom_name: str = ""
    custom_conf: float = 0.0


@dataclass
class ActiveVisit:
    start_dt: datetime
    last_seen_dt: datetime
    confirm_frames: int = 0
    max_conf: float = 0.0
    max_birds: int = 0
    brightness_sum: float = 0.0
    best_frame: np.ndarray | None = None
    best_boxes: list[Detection] = field(default_factory=list)
    tracks: list[Track] = field(default_factory=list)
    species_votes: dict[str, int] = field(default_factory=dict)


def load_detector(preferred_device: str, variant: str = "yolo26x") -> tuple[YOLO, str, str]:
    """Загружает YOLO26x / YOLO26m / YOLO26s / YOLO26n (OpenVINO, с откатом на CPU/PyTorch)."""
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    candidates = {
        "yolo26x": (YOLO26X_OV, YOLO26X_PT, "YOLO26x"),
        "yolo26m": (YOLO26M_OV, YOLO26M_PT, "YOLO26m"),
        "yolo26s": (YOLO26S_OV, YOLO26S_PT, "YOLO26s"),
        "yolo26n": (YOLO26_OV, YOLO26_PT, "YOLO26n"),
    }
    ov_path, pt_path, tag = candidates.get(variant, (YOLO26X_OV, YOLO26X_PT, "YOLO26x"))
    if not ov_path.exists() and not pt_path.exists():
        ov_path, pt_path, tag = YOLO26M_OV, YOLO26M_PT, "YOLO26m"
    if not ov_path.exists() and not pt_path.exists():
        ov_path, pt_path, tag = YOLO26S_OV, YOLO26S_PT, "YOLO26s"
    if not ov_path.exists() and not pt_path.exists():
        ov_path, pt_path, tag = YOLO26_OV, YOLO26_PT, "YOLO26n"

    if ov_path.exists():
        model = YOLO(str(ov_path), task="detect")
        for dev in ([preferred_device, "cpu"] if preferred_device != "cpu" else ["cpu"]):
            try:
                model.predict(dummy, device=dev, imgsz=640, verbose=False)
                return model, dev, f"{tag} OpenVINO ({dev.upper()})"
            except Exception as exc:
                print(f"[WARN] OpenVINO на {dev} не запустился ({exc}), пробую запасной вариант...")
    model = YOLO(str(pt_path))
    model.predict(dummy, device="cpu", imgsz=640, verbose=False)
    return model, "cpu", f"{tag} PyTorch (CPU)"


def next_visit_id(mode: str = "bird") -> int:
    return db_next_visit_id(mode)


def append_visit_row(row: dict[str, Any], mode: str = "bird") -> None:
    db_insert_visit(mode, row)


_LAST_DISK_WARN_TS = 0.0


def _warn_disk_once(path: Path, exc: OSError) -> None:
    global _LAST_DISK_WARN_TS
    now_t = time.perf_counter()
    if now_t - _LAST_DISK_WARN_TS >= 60.0:
        _LAST_DISK_WARN_TS = now_t
        print(f"[WARN] Ошибка записи {path.name}: {exc} (пропускаю кадр, мониторинг продолжается)", flush=True)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    for _ in range(4):
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.03)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            _warn_disk_once(path, exc)
            return


def atomic_write_jpg(path: Path, image: np.ndarray, quality: int = 86) -> None:
    tmp = path.with_name(path.stem + "_tmp.jpg")
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return
    raw = buf.tobytes()
    for _ in range(4):
        try:
            tmp.write_bytes(raw)
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.03)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            _warn_disk_once(path, exc)
            return


def within_schedule(now: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    sh, sm = [int(x) for x in start_hhmm.split(":")]
    eh, em = [int(x) for x in end_hhmm.split(":")]
    cur = now.hour * 60 + now.minute
    start, end = sh * 60 + sm, eh * 60 + em
    return start <= cur < end if start < end else cur >= start or cur < end


def detect_motion_opencv_boxes(
    bg_subtractor: cv2.BackgroundSubtractor,
    roi_frame: np.ndarray,
    min_area_pct: float,
) -> tuple[bool, float, list[tuple[int, int, int, int]]]:
    fg = bg_subtractor.apply(roi_frame)
    _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = max(1, roi_frame.shape[0] * roi_frame.shape[1])
    max_pct = 0.0
    m_boxes: list[tuple[int, int, int, int]] = []
    for c in contours:
        area = cv2.contourArea(c)
        pct = 100.0 * area / roi_area
        if pct > max_pct:
            max_pct = pct
        if pct >= min_area_pct:
            x, y, w, h = cv2.boundingRect(c)
            m_boxes.append((x, y, x + w, y + h))
    return max_pct >= min_area_pct, max_pct, m_boxes


def detect_motion_opencv(
    bg_subtractor: cv2.BackgroundSubtractor,
    roi_frame: np.ndarray,
    min_area_pct: float,
) -> tuple[bool, float]:
    """Совместимая обёртка для benchmark.py."""
    m, pct, _ = detect_motion_opencv_boxes(bg_subtractor, roi_frame, min_area_pct)
    return m, pct


def run_yolo_all(
    model: YOLO,
    device: str,
    roi_frame: np.ndarray,
    conf_thresh: float,
    target_class_id: int = BIRD_CLASS_ID,
) -> list[Detection]:
    """Ищет ВСЕ классы COCO в ROI и помечает целевые (bird/cat) и отфильтрованные."""
    results = model.predict(
        roi_frame,
        device=device,
        imgsz=640,
        conf=min(conf_thresh, 0.25),
        verbose=False,
    )
    detections: list[Detection] = []
    if not results:
        return detections
    r = results[0]
    if r.boxes is None:
        return detections
    names = r.names
    for b in r.boxes:
        cls_id = int(b.cls[0].item())
        conf = float(b.conf[0].item())
        is_target = cls_id == target_class_id
        # Для целевого класса применяем порог из config, для посторонних — >= 0.30 чтобы не засорять кадр
        if is_target and conf < conf_thresh:
            continue
        if not is_target and conf < 0.30:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
        label = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(names[cls_id])
        detections.append(Detection(x1, y1, x2, y2, conf, cls_id, label, is_target))
    return detections


def run_yolo_birds(
    model: YOLO,
    device: str,
    roi_frame: np.ndarray,
    conf_thresh: float,
    class_id: int = BIRD_CLASS_ID,
) -> list[tuple[int, int, int, int, float]]:
    """Совместимая обёртка для benchmark.py."""
    dets = run_yolo_all(model, device, roi_frame, conf_thresh, target_class_id=class_id)
    return [(d.x1, d.y1, d.x2, d.y2, d.conf) for d in dets if d.is_target]


def _load_pil_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


_PIL_FONT_TARGET = _load_pil_font(18)


def load_custom_classifier(mode: str, enabled: bool) -> tuple[YOLO | None, dict[str, str]]:
    if not enabled:
        return None, {}
    model_pt, _ = get_custom_model_paths(mode)
    meta = load_custom_model_meta(mode)
    if not model_pt.exists() or not meta:
        return None, {}
    try:
        cls_model = YOLO(str(model_pt))
        classes_map = {str(k): str(v) for k, v in meta.get("classes", {}).items()}
        print(f"Подключён обученный классификатор ({mode}): {list(classes_map.values())}")
        return cls_model, classes_map
    except Exception as exc:
        print(f"[WARN] Не удалось загрузить классификатор {model_pt}: {exc}")
        return None, {}


def extract_padded_crop(roi_frame: np.ndarray, d: Detection, pad_ratio: float = 0.12) -> np.ndarray:
    h, w = roi_frame.shape[:2]
    bw, bh = max(1, d.x2 - d.x1), max(1, d.y2 - d.y1)
    px, py = int(bw * pad_ratio), int(bh * pad_ratio)
    x1 = max(0, d.x1 - px)
    y1 = max(0, d.y1 - py)
    x2 = min(w, d.x2 + px)
    y2 = min(h, d.y2 + py)
    return roi_frame[y1:y2, x1:x2]


def split_species_vote(vote: str) -> tuple[str, str]:
    """Возвращает отдельно вид для статистики и подсказку для ручной проверки."""
    if vote.endswith("?") and vote[:-1] in REVIEW_BIRD_CLASSES:
        return "", vote[:-1]
    return vote, ""


def classify_target_detections(
    cls_model: YOLO | None,
    classes_map: dict[str, str],
    roi_frame: np.ndarray,
    detections: list[Detection],
) -> None:
    if cls_model is None:
        return
    for d in detections:
        if not d.is_target:
            continue
        crop = extract_padded_crop(roi_frame, d)
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            continue
        try:
            res = cls_model.predict(crop, imgsz=224, device="cpu", verbose=False)
            if res and res[0].probs is not None:
                top_idx = int(res[0].probs.top1)
                top_conf = float(res[0].probs.top1conf.item())
                d.custom_name = classes_map.get(str(top_idx), f"class_{top_idx}")
                d.custom_conf = top_conf
                if d.custom_name in REVIEW_BIRD_CLASSES:
                    d.custom_name += "?"
        except Exception:
            pass


def _draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.56,
) -> None:
    # Если есть кириллица — рисуем чисто через Pillow (OpenCV putText не поддерживает UTF-8)
    if any(ord(ch) > 127 for ch in text):
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        bbox = draw.textbbox((0, 0), text, font=_PIL_FONT_TARGET)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        y_top = max(38, y - th - 12)
        bg_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])
        fg_rgb = (fg_bgr[2], fg_bgr[1], fg_bgr[0])
        draw.rounded_rectangle([x, y_top, x + tw + 14, y_top + th + 10], radius=6, fill=bg_rgb)
        draw.text((x + 7, y_top + 3), text, font=_PIL_FONT_TARGET, fill=fg_rgb)
        img[:] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        return

    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y_top = max(36, y - th - 10)
    cv2.rectangle(img, (x, y_top), (x + tw + 12, y_top + th + base + 6), bg_bgr, -1)
    cv2.putText(img, text, (x + 6, y_top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, fg_bgr, 1, cv2.LINE_AA)


def _draw_corners(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int], thickness: int = 3) -> None:
    c = max(10, min(22, (x2 - x1) // 4, (y2 - y1) // 4))
    cv2.line(img, (x1, y1), (x1 + c, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + c), color, thickness)
    cv2.line(img, (x2, y1), (x2 - c, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + c), color, thickness)
    cv2.line(img, (x1, y2), (x1 + c, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - c), color, thickness)
    cv2.line(img, (x2, y2), (x2 - c, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - c), color, thickness)


def draw_overlay(
    frame: np.ndarray,
    roi_px: tuple[int, int, int, int],
    detections: list[Detection],
    status_line: str,
    motion: bool,
    motion_boxes: list[tuple[int, int, int, int]] | None = None,
    ai_footer: str = "",
    food_overlay: tuple[tuple[int, int, int, int], np.ndarray, float] | None = None,
) -> np.ndarray:
    vis = frame.copy()
    rx1, ry1, rx2, ry2 = roi_px

    # 0. Слой корма в лотке (полупрозрачная золотистая подсветка + верхняя граница + процент)
    if food_overlay is not None:
        (tx1, ty1, tx2, ty2), filled_rows, food_pct = food_overlay
        h_img, w_img = vis.shape[:2]
        tx1c, ty1c = max(0, tx1), max(0, ty1)
        tx2c, ty2c = min(w_img, tx2), min(h_img, ty2)
        if tx2c > tx1c and ty2c > ty1c:
            sub = vis[ty1c:ty2c, tx1c:tx2c]
            if filled_rows is not None and len(filled_rows) == sub.shape[0] and np.any(filled_rows):
                gold = np.zeros_like(sub)
                gold[:, :] = (28, 195, 248)  # BGR янтарно-золотой
                sub[filled_rows] = cv2.addWeighted(sub[filled_rows], 0.72, gold[filled_rows], 0.28, 0)
                vis[ty1c:ty2c, tx1c:tx2c] = sub
                # Верхняя линия уровня семечек
                top_idx = int(np.argmax(filled_rows))
                line_y = ty1c + top_idx
                cv2.line(vis, (tx1c, line_y), (tx2c, line_y), (40, 230, 255), 2, cv2.LINE_AA)
            cv2.rectangle(vis, (tx1c, ty1c), (tx2c, ty2c), (35, 190, 245), 1)
            pill_bg = (32, 130, 55) if food_pct >= 50 else ((20, 125, 200) if food_pct >= 20 else (45, 50, 200))
            _draw_label_pill(vis, f"SEED {food_pct:.0f}%", tx1c, ty1c, pill_bg, (255, 255, 255), scale=0.50)

    has_target = any(d.is_target for d in detections)
    roi_color = (74, 222, 128) if has_target else ((38, 191, 251) if motion else (160, 170, 185))
    cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), roi_color, 2)
    cv2.putText(vis, "ROI", (rx1 + 8, max(52, ry1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, roi_color, 2, cv2.LINE_AA)

    # 1. Зоны движения OpenCV (тонкие янтарные рамки)
    if motion_boxes:
        for mx1, my1, mx2, my2 in motion_boxes[:5]:
            cv2.rectangle(vis, (rx1 + mx1, ry1 + my1), (rx1 + mx2, ry1 + my2), (40, 175, 250), 1)

    # 2. Посторонние объекты, которые ИИ видит и отсеивает (голубые тонкие рамки)
    for d in detections:
        if d.is_target:
            continue
        gx1, gy1, gx2, gy2 = rx1 + d.x1, ry1 + d.y1, rx1 + d.x2, ry1 + d.y2
        cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (220, 170, 80), 1)
        _draw_label_pill(vis, f"{d.label} {int(round(d.conf*100))}% (ignore)", gx1, gy1, (90, 68, 35), (235, 240, 250), scale=0.48)

    # 3. Целевые объекты (ярко-зелёная рамка + уголки + жирная плашка, с русским именем если обучен классификатор)
    for d in detections:
        if not d.is_target:
            continue
        gx1, gy1, gx2, gy2 = rx1 + d.x1, ry1 + d.y1, rx1 + d.x2, ry1 + d.y2
        cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (60, 220, 90), 2)
        _draw_corners(vis, gx1, gy1, gx2, gy2, (80, 255, 110), thickness=3)
        if d.custom_name:
            tag_text = f"{d.custom_name} {int(round(d.custom_conf*100))}%"
        else:
            tag_text = f"TARGET: {d.label.upper()} {int(round(d.conf*100))}%"
        _draw_label_pill(vis, tag_text, gx1, gy1, (34, 155, 60), (255, 255, 255), scale=0.58)

    # Верхняя полупрозрачная строка статуса
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (vis.shape[1], 36), (16, 22, 34), -1)
    if ai_footer:
        cv2.rectangle(overlay, (0, vis.shape[0] - 34), (vis.shape[1], vis.shape[0]), (16, 22, 34), -1)
    cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)

    cv2.putText(vis, status_line, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (240, 245, 250), 1, cv2.LINE_AA)
    if ai_footer:
        cv2.putText(vis, ai_footer, (12, vis.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (165, 243, 195) if has_target else (203, 213, 225), 1, cv2.LINE_AA)

    return vis


def _encode_clean_clip_frame(frame: np.ndarray, max_width: int = 960, quality: int = 78) -> bytes | None:
    h, w = frame.shape[:2]
    if w > max_width:
        nh = max(2, int(round(h * (max_width / float(w)))) // 2 * 2)
        small = cv2.resize(frame, (max_width, nh), interpolation=cv2.INTER_AREA)
    else:
        small = frame
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


def _spawn_clip_save(
    ring_snapshot: list[tuple[float, bytes]],
    slug: str,
    seconds: int = 8,
    max_clips: int = 8,
    end_offset_sec: float = 0.0,
) -> None:
    if len(ring_snapshot) < 8:
        return
    t_end = ring_snapshot[-1][0] - max(0.0, float(end_offset_sec))
    cutoff = t_end - max(2.0, float(seconds))
    selected = [(t, b) for (t, b) in ring_snapshot if cutoff <= t <= t_end]
    if len(selected) < 8:
        return
    span = max(0.5, selected[-1][0] - selected[0][0])
    fps = (len(selected) - 1) / span
    jpegs = [b for _, b in selected]
    safe_slug = slug if slug in ("great_tit", "blue_tit", "nuthatch", "sparrow", "bullfinch") else "great_tit"
    out_dir = GALLERY_DIR / safe_slug / "videos"
    out_path = out_dir / f"clip_{datetime.now():%Y%m%d_%H%M%S}.mp4"

    def _worker() -> None:
        ok, msg = save_frames_as_mp4(jpegs, out_path, fps=fps, max_width=960)
        print(f"[CLIP:{safe_slug}] {msg}", flush=True)
        if ok and out_dir.exists():
            clips = sorted([p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"])
            for old in clips[:-max_clips]:
                old.unlink(missing_ok=True)

    threading.Thread(target=_worker, daemon=True).start()


def finalize_visit(
    visit: ActiveVisit,
    visit_id: int,
    roi_px: tuple[int, int, int, int],
    min_confirm_frames: int,
    target_label: str = "bird",
    mode: str = "bird",
) -> bool:
    if visit.confirm_frames < min_confirm_frames or visit.best_frame is None:
        return False

    _, photos_dir = get_visits_paths(mode)
    date_str = visit.start_dt.strftime("%Y-%m-%d")
    day_dir = photos_dir / date_str
    day_dir.mkdir(parents=True, exist_ok=True)
    img_file = day_dir / f"visit_{visit_id:04d}_{visit.start_dt:%H%M%S}.jpg"

    annotated = draw_overlay(
        visit.best_frame,
        roi_px,
        visit.best_boxes,
        f"Visit #{visit_id} | {date_str} {visit.start_dt:%H:%M:%S} | {target_label.upper()} conf={int(round(visit.max_conf*100))}%",
        motion=True,
        ai_footer=f"Saved best frame | duration={max(1.0, (visit.last_seen_dt - visit.start_dt).total_seconds()):.1f}s | count={visit.max_birds}",
    )
    cv2.imwrite(str(img_file), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    dur = max(1.0, round((visit.last_seen_dt - visit.start_dt).total_seconds(), 1))
    avg_brightness = round(visit.brightness_sum / max(1, visit.confirm_frames), 1)
    rel_path = str(img_file.relative_to(ROOT_DIR)).replace("\\", "/")
    top_species = max(visit.species_votes, key=visit.species_votes.get) if visit.species_votes else ""

    species, suggestion = split_species_vote(top_species)
    append_visit_row(
        {
            "visit_id": visit_id,
            "date": date_str,
            "start_time": visit.start_dt.strftime("%H:%M:%S"),
            "end_time": visit.last_seen_dt.strftime("%H:%M:%S"),
            "duration_sec": dur,
            "max_conf": round(visit.max_conf, 3),
            "max_birds": visit.max_birds,
            "brightness": avg_brightness,
            "image_path": rel_path,
            "species": species,
            "suggestion": suggestion,
            "tracks": confirmed(visit.tracks),
        },
        mode=mode,
    )
    print(
        f"[VISIT #{visit_id}] {date_str} {visit.start_dt:%H:%M:%S}-{visit.last_seen_dt:%H:%M:%S} "
        f"({dur:.1f}s) {target_label}={visit.max_birds} conf={visit.max_conf:.2f} bright={avg_brightness}"
    )
    return True


class LiveStreamHub:
    """Потокобезопасный буфер последнего JPEG-кадра для плавного MJPEG-видео в браузере."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jpeg: bytes | None = None
        self._seq: int = 0
        # Сразу кладём стартовый кадр-заглушку, чтобы браузер не получал пустой поток пока грузится YOLO
        placeholder = np.full((360, 640, 3), (34, 22, 16), dtype=np.uint8)
        cv2.putText(
            placeholder,
            "Loading YOLO26 on Intel Arc GPU...",
            (110, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (134, 239, 172),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            placeholder,
            "Live video will appear in a few seconds",
            (125, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )
        self.publish(placeholder, quality=85)

    def publish(self, image: np.ndarray, quality: int = 80) -> None:
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return
        self.publish_jpeg(buf.tobytes())

    def publish_jpeg(self, raw: bytes) -> None:
        with self._cond:
            self._jpeg = raw
            self._seq += 1
            self._cond.notify_all()

    def wait_next(self, last_seq: int, timeout: float = 1.5) -> tuple[bytes | None, int]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return (self._jpeg if self._seq != last_seq else None), self._seq


def start_mjpeg_server(hub: LiveStreamHub, port: int = 8502, clean: LiveStreamHub | None = None) -> ThreadingHTTPServer | None:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            channel = hub
            route = self.path.partition("?")[0]
            local_view = (self.client_address[0] == "127.0.0.1" and
                          self.headers.get("Sec-Fetch-Site", "none") in ("same-site", "same-origin", "none"))
            if route == "/clean" and clean is not None and local_view:
                channel = clean
            elif route != "/stream":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            if route == "/stream":
                self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            seq = 0
            try:
                while True:
                    jpg, seq = channel.wait_next(seq, timeout=2.0)
                    if not jpg:
                        continue
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode()
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                    self.wfile.flush()
            except Exception:
                return

    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), _Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"Живой MJPEG-поток запущен на http://localhost:{port}/stream")
        return server
    except Exception as exc:
        print(f"[WARN] Не удалось запустить MJPEG-поток на порту {port}: {exc}")
        return None


class AsyncYoloWorker:
    """Фоновый поток для тяжёлой YOLO26x, чтобы видеопоток оставался плавным (15–20 FPS)."""

    def __init__(
        self,
        model: YOLO,
        device: str,
        conf_thresh: float,
        target_class_id: int,
        cls_model: YOLO | None,
        cls_map: dict[str, str],
    ) -> None:
        self.model = model
        self.device = device
        self.conf_thresh = conf_thresh
        self.target_class_id = target_class_id
        self.cls_model = cls_model
        self.cls_map = cls_map

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: tuple[np.ndarray, np.ndarray, float] | None = None
        self._result_seq = 0
        self._last_dets: list[Detection] = []
        self._last_ms = 0.0
        self._last_time = 0.0
        self._last_frame: np.ndarray | None = None
        self._last_roi: np.ndarray | None = None
        self._last_brightness = 0.0
        self._calls = 0

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit_if_idle(self, full_frame: np.ndarray, roi_frame: np.ndarray, brightness: float) -> bool:
        with self._lock:
            if self._pending is not None:
                return False
            self._pending = (full_frame.copy(), roi_frame.copy(), brightness)
        self._event.set()
        return True

    def poll(self, seen_seq: int) -> tuple[bool, int, list[Detection], float, float, int, np.ndarray | None, np.ndarray | None, float]:
        with self._lock:
            is_new = self._result_seq != seen_seq
            return (
                is_new,
                self._result_seq,
                list(self._last_dets),
                self._last_ms,
                self._last_time,
                self._calls,
                self._last_frame,
                self._last_roi,
                self._last_brightness,
            )

    def stop(self) -> None:
        self._stop = True
        self._event.set()

    def _loop(self) -> None:
        while not self._stop:
            if not self._event.wait(timeout=0.5):
                continue
            self._event.clear()
            with self._lock:
                job = self._pending
            if job is None:
                continue
            full_frame, roi_frame, brightness = job
            t0 = time.perf_counter()
            try:
                dets = run_yolo_all(
                    self.model,
                    self.device,
                    roi_frame,
                    self.conf_thresh,
                    target_class_id=self.target_class_id,
                )
                classify_target_detections(self.cls_model, self.cls_map, roi_frame, dets)
            except Exception as exc:
                print(f"[WARN] Ошибка в потоке YOLO: {exc}")
                dets = []
            ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._last_dets = dets
                self._last_ms = ms
                self._last_time = time.perf_counter()
                self._last_frame = full_frame
                self._last_roi = roi_frame
                self._last_brightness = brightness
                self._calls += 1
                self._result_seq += 1
                self._pending = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Гибридный мониторинг кормушки (OpenCV + YOLO26)")
    parser.add_argument("--camera", type=int, default=None, help="Индекс USB-камеры")
    parser.add_argument("--source", type=str, default=None, help="Путь к видеофайлу вместо камеры")
    parser.add_argument("--device", type=str, default=None, help="Устройство OpenVINO: xpu или cpu")
    parser.add_argument("--preview", action="store_true", help="Показать окно OpenCV с рамками")
    parser.add_argument("--ignore-schedule", action="store_true", help="Работать вне расписания 07:30-18:00")
    args = parser.parse_args()
    if not args.source and args.preview:
        LIVE_STATUS_PATH.with_name("monitor.stop").unlink(missing_ok=True)

    ensure_dirs()
    cfg = load_config()
    cam_idx = args.camera if args.camera is not None else int(cfg["camera_index"])
    pref_dev = args.device or str(cfg.get("inference_device", "xpu"))
    target_fps = float(cfg.get("target_fps", 4.0))
    frame_interval = 1.0 / max(0.5, target_fps)
    target_mode = str(cfg.get("target_mode", "bird"))
    preset = TARGET_PRESETS.get(target_mode, TARGET_PRESETS["bird"])
    target_class_id = int(preset["class_id"])
    target_label = str(preset["label"])
    variant = str(cfg.get("model_variant", "yolo26m"))
    stream_hub = LiveStreamHub()
    stream_port = int(cfg.get("stream_port", 8502))
    clean_hub = LiveStreamHub() if target_mode == "bird" else None
    mjpeg_server = start_mjpeg_server(stream_hub, port=stream_port, clean=clean_hub)

    print(f"Загружаю детектор {variant.upper()} (цель: {target_label})...")
    model, active_dev, model_label = load_detector(pref_dev, variant=variant)
    cls_model, cls_map = load_custom_classifier(target_mode, bool(cfg.get("use_custom_classifier", True)))
    print(f"Готово: {model_label}")

    source_label = Path(args.source).name if args.source else f"USB Camera #{cam_idx}"
    cap = cv2.VideoCapture(args.source) if args.source else None
    if args.source and not cap.isOpened():
        print(f"Ошибка открытия {source_label}")
        if mjpeg_server is not None:
            mjpeg_server.shutdown()
        return

    bg_sub = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=25, detectShadows=True)
    yolo_worker = AsyncYoloWorker(
        model=model,
        device=active_dev,
        conf_thresh=float(cfg["yolo_conf"]),
        target_class_id=target_class_id,
        cls_model=cls_model,
        cls_map=cls_map,
    )
    visit_id = next_visit_id(target_mode)
    active_visit: ActiveVisit | None = None

    total_frames = 0
    yolo_calls = 0
    seen_yolo_seq = 0
    today_str = datetime.now().strftime("%Y-%m-%d")
    today_visits = count_visits(target_mode, today_str)
    last_minute = None
    retry_delay = 1
    last_schedule_check = 0.0
    stop_request = LIVE_STATUS_PATH.with_name("monitor.stop")
    if not args.source:
        daily_backup()
    last_live_write = 0.0
    last_yolo_ms = 0.0
    last_periodic_yolo = 0.0
    last_detections: list[Detection] = []
    last_yolo_time = 0.0
    last_crop_save = 0.0
    last_food_sample = 0.0
    last_food_log = 0.0
    clip_ring: deque[tuple[float, bytes]] = deque(maxlen=240)
    auto_clip_done: dict[str, str] = {}
    last_clip_check = 0.0
    food_window: deque[float] = deque(maxlen=9)
    food_pct_now: float | None = None
    food_raw_now: float | None = None
    food_filled_rows: np.ndarray | None = None
    food_tray_box: tuple[int, int, int, int] | None = None
    show_food_overlay = bool(cfg.get("show_food_overlay", True))
    roi_px = (0, 0, 100, 100)

    print(f"Мониторинг запущен ({source_label}, {target_fps:.1f} FPS). Нажми Ctrl+C или Q в окне превью для выхода.")

    try:
        while True:
            loop_t0 = time.perf_counter()
            now = datetime.now()

            if not args.source and stop_request.exists():
                break
            if now.strftime("%Y-%m-%d") != today_str:
                if active_visit is not None:
                    if finalize_visit(active_visit, visit_id, roi_px, int(cfg["min_confirm_frames"]), target_label, mode=target_mode):
                        visit_id += 1
                    active_visit = None
                today_str = now.strftime("%Y-%m-%d")
                today_visits = count_visits(target_mode, today_str)
                if not args.source:
                    daily_backup()

            if not args.source and not args.ignore_schedule:
                if loop_t0 - last_schedule_check > 15:
                    saved = load_config()
                    cfg["schedule_start"], cfg["schedule_end"] = saved["schedule_start"], saved["schedule_end"]
                    last_schedule_check = loop_t0
                if not within_schedule(now, cfg["schedule_start"], cfg["schedule_end"]):
                    if active_visit is not None:
                        if finalize_visit(active_visit, visit_id, roi_px, int(cfg["min_confirm_frames"]), target_label, mode=target_mode):
                            visit_id += 1
                            today_visits += 1
                        active_visit = None
                    if cap is not None:
                        cap.release()
                        cap = None
                        clip_ring.clear()
                        last_detections = []
                    atomic_write_json(
                        LIVE_STATUS_PATH,
                        {
                            "state": "sleeping",
                            "updated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
                            "model": model_label,
                            "source": source_label,
                            "schedule": f"{cfg['schedule_start']} - {cfg['schedule_end']}",
                            "today_visits": today_visits,
                        },
                    )
                    time.sleep(2)
                    continue

            try:
                if cap is None:
                    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["frame_width"]))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["frame_height"]))
                    seen_yolo_seq = yolo_worker.poll(seen_yolo_seq)[1]
                ok, frame = cap.read()
            except cv2.error as exc:
                print(f"Камера недоступна: {exc}", flush=True)
                ok = False
            if not ok:
                if args.source:
                    print("Видео закончилось.")
                    break
                if active_visit is not None:
                    if finalize_visit(active_visit, visit_id, roi_px, int(cfg["min_confirm_frames"]), target_label, mode=target_mode):
                        visit_id += 1
                        today_visits += 1
                    active_visit = None
                if cap is not None:
                    cap.release()
                    cap = None
                clip_ring.clear()
                last_detections = []
                atomic_write_json(LIVE_STATUS_PATH, dict(state="reconnecting", updated_at=now.strftime("%Y-%m-%d %H:%M:%S"),
                                                         today_visits=today_visits, retry_sec=retry_delay))
                for _ in range(retry_delay):
                    if stop_request.exists():
                        break
                    time.sleep(1)
                retry_delay = min(30, retry_delay * 2)
                continue

            retry_delay = 1
            minute = now.replace(second=0, microsecond=0)
            if not args.source and minute != last_minute:
                mark_minute(target_mode, now)
                last_minute = minute
            h, w = frame.shape[:2]
            roi_px = roi_to_pixels(cfg["roi"], w, h)
            rx1, ry1, rx2, ry2 = roi_px
            roi_frame = frame[ry1:ry2, rx1:rx2]

            total_frames += 1
            brightness = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())

            motion, motion_pct, motion_boxes = detect_motion_opencv_boxes(
                bg_sub, roi_frame, float(cfg["motion_min_area_pct"])
            )

            # Отправляем кадр в фоновый поток YOLO без торможения 20 FPS видеопотока
            periodic_due = (time.perf_counter() - last_periodic_yolo) >= 2.5
            should_run_yolo = (total_frames == 1) or periodic_due or (total_frames > 10 and (motion or active_visit is not None))
            if should_run_yolo:
                if yolo_worker.submit_if_idle(frame, roi_frame, brightness) and periodic_due:
                    last_periodic_yolo = time.perf_counter()

            is_new_res, seen_yolo_seq, res_dets, res_ms, res_time, yolo_calls, res_frame, res_roi, res_br = yolo_worker.poll(seen_yolo_seq)
            if is_new_res:
                last_detections = res_dets
                last_yolo_ms = res_ms
                last_yolo_time = res_time
            elif time.perf_counter() - last_yolo_time > 3.5:
                last_detections = []

            target_dets = [d for d in last_detections if d.is_target]

            if is_new_res and target_dets and res_frame is not None and res_roi is not None:
                # Сохраняем портрет гостя в inbox для интерактивного обучения раз в 2.5 сек
                if time.perf_counter() - last_crop_save >= 2.5:
                    for td in target_dets:
                        save_inbox_crop(target_mode, extract_padded_crop(res_roi, td))
                    last_crop_save = time.perf_counter()

                max_c = max(d.conf for d in target_dets)
                if active_visit is None:
                    active_visit = ActiveVisit(start_dt=now, last_seen_dt=now)
                if target_mode == "bird" and cfg.get("track_birds", True):
                    associate(active_visit.tracks, now, target_dets)
                active_visit.last_seen_dt = now
                active_visit.confirm_frames += 1
                active_visit.max_birds = max(active_visit.max_birds, len(target_dets))
                active_visit.brightness_sum += res_br
                for td in target_dets:
                    if td.custom_name:
                        active_visit.species_votes[td.custom_name] = active_visit.species_votes.get(td.custom_name, 0) + 1
                if max_c >= active_visit.max_conf:
                    active_visit.max_conf = max_c
                    active_visit.best_frame = res_frame.copy()
                    active_visit.best_boxes = list(last_detections)
            elif active_visit is not None:
                gap = (now - active_visit.last_seen_dt).total_seconds()
                if gap >= float(cfg["visit_gap_sec"]):
                    if finalize_visit(active_visit, visit_id, roi_px, int(cfg["min_confirm_frames"]), target_label, mode=target_mode):
                        visit_id += 1
                        today_visits += 1
                        if target_mode == "bird":
                            top_sp = max(active_visit.species_votes, key=active_visit.species_votes.get) if active_visit.species_votes else ""
                            total_votes = sum(active_visit.species_votes.values())
                            top_votes = active_visit.species_votes.get(top_sp, 0) if top_sp else 0
                            purity = (top_votes / total_votes) if total_votes > 0 else 0.0
                            species, _ = split_species_vote(top_sp)
                            sp_slug = species_to_slug(species) if species else ""
                            v_dur = (active_visit.last_seen_dt - active_visit.start_dt).total_seconds()
                            sp_vdir = GALLERY_DIR / sp_slug / "videos"
                            has_any_clip = sp_vdir.exists() and any(sp_vdir.glob("*.mp4"))
                            is_rare = sp_slug in ("blue_tit", "nuthatch", "sparrow", "bullfinch")
                            if (
                                (is_rare or (sp_slug == "great_tit" and not has_any_clip))
                                and v_dur >= 4.0
                                and active_visit.max_conf >= 0.70
                                and top_votes >= 3
                                and purity >= 0.75
                            ):
                                if auto_clip_done.get(sp_slug) != today_str:
                                    _spawn_clip_save(
                                        list(clip_ring),
                                        sp_slug,
                                        seconds=8,
                                        end_offset_sec=max(0.0, gap - 1.0),
                                    )
                                    auto_clip_done[sp_slug] = today_str
                    active_visit = None

            skip_pct = 100.0 * (1.0 - yolo_calls / max(1, total_frames))
            state = "bird_detected" if target_dets else ("visit_active" if active_visit else ("motion" if motion else "idle"))

            if last_detections:
                summary_items = [
                    f"{d.label}({int(round(d.conf*100))}%){'*' if d.is_target else ''}"
                    for d in sorted(last_detections, key=lambda x: (-int(x.is_target), -x.conf))[:5]
                ]
                sees_str = "AI sees: " + ", ".join(summary_items)
            else:
                sees_str = "AI sees: nothing in ROI (quiet)"

            visit_info = ""
            if active_visit is not None:
                v_sec = (now - active_visit.start_dt).total_seconds()
                visit_info = f" | ACTIVE VISIT #{visit_id} ({v_sec:.1f}s)"

            # Замеряем уровень корма на самом первом кадре и затем каждые 15 с в тихие моменты (без птиц и движения)
            if target_mode == "bird":
                now_perf = time.perf_counter()
                is_quiet = (not target_dets) and (not motion) and (active_visit is None)
                if food_pct_now is None or (is_quiet and (now_perf - last_food_sample >= 15.0)):
                    raw_f, filled_rows, tray_box = compute_seed_profile_and_score(
                        frame, cfg.get("tray_roi", [0.38, 0.55, 0.66, 0.81])
                    )
                    food_window.append(raw_f)
                    med_raw = float(np.median(list(food_window)))
                    food_raw_now = round(med_raw, 4)
                    food_pct_now = score_to_percent(
                        med_raw,
                        float(cfg.get("food_cal_empty", 0.10)),
                        float(cfg.get("food_cal_full", 0.82)),
                    )
                    food_filled_rows = filled_rows
                    food_tray_box = tray_box
                    last_food_sample = now_perf
                    if is_quiet and (now_perf - last_food_log >= 300.0 or last_food_log == 0.0):
                        append_food_log(food_pct_now, food_raw_now, brightness, now=now)
                        last_food_log = now_perf

            food_ov = (
                (food_tray_box, food_filled_rows, food_pct_now)
                if (target_mode == "bird" and show_food_overlay and food_tray_box is not None and food_filled_rows is not None and food_pct_now is not None)
                else None
            )
            food_tag = f" | Seed:{food_pct_now:.0f}%" if (target_mode == "bird" and food_pct_now is not None) else ""
            status_line = (
                f"{now:%H:%M:%S} | {model_label} ({last_yolo_ms:.0f} ms) | "
                f"{target_label.upper()}:{len(target_dets)} | Skip:{skip_pct:.1f}% | Visits:{today_visits}{food_tag}"
            )
            ai_footer = f"OpenCV motion: {motion_pct:.2f}% | {sees_str}{visit_info}"
            annotated = draw_overlay(
                frame,
                roi_px,
                last_detections,
                status_line,
                motion,
                motion_boxes=motion_boxes,
                ai_footer=ai_footer,
                food_overlay=food_ov,
            )

            # Каждый кадр мгновенно уходит в плавный MJPEG-поток (без записи на диск)
            stream_hub.publish(annotated, quality=80)

            # Кольцевой буфер чистых кадров (последние ~10–12 сек) для 8-сек MP4-клипов в «Наши гости»
            if target_mode == "bird":
                clean_jpg = _encode_clean_clip_frame(frame, max_width=960, quality=78)
                if clean_jpg is not None:
                    clean_hub.publish_jpeg(clean_jpg)
                    clip_ring.append((time.perf_counter(), clean_jpg))
                now_c = time.perf_counter()
                if now_c - last_clip_check >= 0.4:
                    last_clip_check = now_c
                    if CLIP_REQUEST_PATH.exists():
                        try:
                            req = json.loads(CLIP_REQUEST_PATH.read_text(encoding="utf-8"))
                            CLIP_REQUEST_PATH.unlink(missing_ok=True)
                            req_slug = str(req.get("slug") or "great_tit")
                            req_sec = int(req.get("seconds") or 8)
                            _spawn_clip_save(list(clip_ring), req_slug, seconds=req_sec)
                        except Exception as exc:
                            print(f"[CLIP] Ошибка чтения запроса: {exc}", flush=True)
                            CLIP_REQUEST_PATH.unlink(missing_ok=True)

            if time.perf_counter() - last_live_write >= 1.5 or target_dets:
                atomic_write_jpg(LIVE_FRAME_PATH, annotated)
                if not target_dets:
                    atomic_write_jpg(LIVE_RAW_FRAME_PATH, frame)
                status_payload: dict[str, Any] = {
                    "state": state,
                    "updated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "model": model_label,
                    "source": source_label,
                    "brightness": round(brightness, 1),
                    "motion_pct": round(motion_pct, 2),
                    "birds_now": len(target_dets),
                    "yolo_last_ms": round(last_yolo_ms, 1),
                    "total_frames": total_frames,
                    "yolo_calls": yolo_calls,
                    "hybrid_skip_pct": round(skip_pct, 1),
                    "today_visits": today_visits,
                    "ai_sees": sees_str,
                    "stream_port": stream_port,
                    "clean_stream": clean_hub is not None,
                }
                if food_pct_now is not None:
                    status_payload["food_pct"] = food_pct_now
                    status_payload["food_raw_score"] = food_raw_now
                atomic_write_json(LIVE_STATUS_PATH, status_payload)
                last_live_write = time.perf_counter()

            if args.preview:
                cv2.imshow("BirdFeederNPK Monitor ([Q] quit)", annotated)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                    break

            if not args.source:
                elapsed = time.perf_counter() - loop_t0
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)

    except KeyboardInterrupt:
        print("\nОстановка мониторинга...")
    finally:
        if active_visit is not None:
            if finalize_visit(active_visit, visit_id, roi_px, int(cfg["min_confirm_frames"]), target_label, mode=target_mode):
                today_visits += 1
        yolo_worker.stop()
        if mjpeg_server is not None:
            try:
                mjpeg_server.shutdown()
            except Exception:
                pass
        if cap is not None:
            cap.release()
        if not args.source:
            stop_request.unlink(missing_ok=True)
        if args.preview:
            cv2.destroyAllWindows()
        atomic_write_json(
            LIVE_STATUS_PATH,
            {
                "state": "stopped",
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model": model_label,
                "source": source_label,
                "total_frames": total_frames,
                "yolo_calls": yolo_calls,
                "hybrid_skip_pct": round(100.0 * (1.0 - yolo_calls / max(1, total_frames)), 1),
                "today_visits": today_visits,
            },
        )
        print("Мониторинг завершён.")


if __name__ == "__main__":
    main()
