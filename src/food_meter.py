"""Визуальный OpenCV-датчик наполненности прозрачной кормушки семечками.

Принцип (инвариантный к смене яркости между утром, днём и пасмурной погодой):
1. Вырезаем прямоугольник лотка с семечками (`tray_roi`) и нормируем его локальный контраст (5–95 перцентиль).
2. Для каждой горизонтальной строки сверху вниз считаем комбинированный профиль:
   60% энергии градиента Sobel (резкие контуры семечек в фокусе) + 40% доли тёмных пикселей.
3. Доля строк, где профиль превышает порог (0.48), даёт сырой уровень заполнения `raw_score` (0..1).
4. Переводим `raw_score` в 0..100% по калибровке `food_cal_empty` и `food_cal_full`.
"""

from __future__ import annotations

import csv
from datetime import datetime
from typing import Any

import cv2
import numpy as np
import pandas as pd

from config import VISITS_DIR, roi_to_pixels
from db import fetch_food_df, insert_food_log

FOOD_LOG_CSV = VISITS_DIR / "bird" / "food_log.csv"
FOOD_LOG_COLUMNS = ["timestamp", "date", "hour", "food_pct", "raw_score", "brightness"]


def compute_seed_profile_and_score(
    frame_bgr: np.ndarray,
    tray_roi: list[float],
) -> tuple[float, np.ndarray, tuple[int, int, int, int]]:
    """Возвращает (raw_score 0..1, булев вектор заполненных строк лотка, пиксельные координаты лотка)."""
    h, w = frame_bgr.shape[:2]
    tx1, ty1, tx2, ty2 = roi_to_pixels(tray_roi, w, h)
    tray_bgr = frame_bgr[ty1:ty2, tx1:tx2]
    if tray_bgr.size == 0 or tray_bgr.shape[0] < 12 or tray_bgr.shape[1] < 12:
        return 0.0, np.zeros((1,), dtype=bool), (tx1, ty1, tx2, ty2)

    tray = cv2.cvtColor(tray_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p5, p95 = np.percentile(tray, [5, 95])
    contrast = float(p95 - p5)
    # Если лоток совершенно пустой и однородный (нет контраста семечек) -> ~0
    if contrast < 14.0:
        return 0.0, np.zeros((tray.shape[0],), dtype=bool), (tx1, ty1, tx2, ty2)

    norm = np.clip((tray - p5) / contrast, 0.0, 1.0).astype(np.float32)
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    row_energy = mag.mean(axis=1)
    row_dark = (norm < 0.45).mean(axis=1)
    e_norm = row_energy / max(1e-5, float(np.percentile(row_energy, 95)))
    profile = 0.6 * e_norm + 0.4 * row_dark

    # Сглаживаем профиль по вертикали, чтобы убрать случайные одиночные блики
    k = max(3, (len(profile) // 16) | 1)
    smooth = np.convolve(profile, np.ones(k) / k, mode="same")
    filled_rows = smooth > 0.48
    raw_score = float(filled_rows.mean())
    return round(raw_score, 4), filled_rows, (tx1, ty1, tx2, ty2)


def score_to_percent(raw_score: float, cal_empty: float, cal_full: float) -> float:
    span = max(0.05, float(cal_full) - float(cal_empty))
    pct = (float(raw_score) - float(cal_empty)) / span * 100.0
    return round(max(0.0, min(100.0, pct)), 1)


def measure_food_level(frame_bgr: np.ndarray, cfg: dict[str, Any]) -> tuple[float, float]:
    """Возвращает (food_pct 0..100, raw_score 0..1)."""
    tray_roi = cfg.get("tray_roi", [0.38, 0.55, 0.66, 0.81])
    raw_score, _, _ = compute_seed_profile_and_score(frame_bgr, tray_roi)
    pct = score_to_percent(
        raw_score,
        float(cfg.get("food_cal_empty", 0.10)),
        float(cfg.get("food_cal_full", 0.82)),
    )
    return pct, raw_score


def render_tray_preview(frame_bgr: np.ndarray, cfg: dict[str, Any], tray_roi: list[float]) -> tuple[np.ndarray, float, float]:
    """Рисует наглядное превью лотка с золотистой подсветкой распознанного слоя семечек (RGB)."""
    raw_score, filled_rows, (tx1, ty1, tx2, ty2) = compute_seed_profile_and_score(frame_bgr, tray_roi)
    pct = score_to_percent(
        raw_score,
        float(cfg.get("food_cal_empty", 0.10)),
        float(cfg.get("food_cal_full", 0.82)),
    )
    vis = frame_bgr.copy()
    sub = vis[ty1:ty2, tx1:tx2]
    if len(filled_rows) == sub.shape[0]:
        gold = np.zeros_like(sub)
        gold[:, :] = (30, 190, 245)  # BGR золотисто-янтарный
        sub[filled_rows] = cv2.addWeighted(sub[filled_rows], 0.60, gold[filled_rows], 0.40, 0)
        vis[ty1:ty2, tx1:tx2] = sub

    cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (30, 190, 245), 3)
    cv2.putText(
        vis,
        f"SEED TRAY: {pct:.0f}% (raw={raw_score:.2f})",
        (tx1, max(28, ty1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (30, 190, 245),
        2,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), pct, raw_score


def append_food_log(food_pct: float, raw_score: float, brightness: float, now: datetime | None = None) -> None:
    dt = now or datetime.now()
    hour_val = round(dt.hour + dt.minute / 60.0, 3)
    insert_food_log(
        {
            "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "date": dt.strftime("%Y-%m-%d"),
            "hour": hour_val,
            "food_pct": round(food_pct, 1),
            "raw_score": round(raw_score, 4),
            "brightness": round(brightness, 1),
        }
    )


def load_food_log() -> pd.DataFrame:
    return fetch_food_df()
