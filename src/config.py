"""Общие пути и настройки проекта BirdFeederNPK."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
VISITS_DIR = DATA_DIR / "visits"
PHOTOS_DIR = VISITS_DIR / "photos"
BENCHMARK_DIR = DATA_DIR / "benchmark"
LIVE_DIR = DATA_DIR / "live"
GALLERY_DIR = DATA_DIR / "gallery"
TRAINER_DIR = DATA_DIR / "trainer"
INBOX_DIR = TRAINER_DIR / "inbox"
DATASET_DIR = TRAINER_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
CUSTOM_CLS_DIR = MODELS_DIR / "custom_cls"

CONFIG_PATH = DATA_DIR / "config.json"
DB_PATH = DATA_DIR / "birdfeeder.db"
VISITS_CSV = VISITS_DIR / "visits.csv"
WEATHER_CSV = DATA_DIR / "weather.csv"
BENCHMARK_CSV = BENCHMARK_DIR / "benchmark_results.csv"
LIVE_FRAME_PATH = LIVE_DIR / "frame.jpg"
LIVE_RAW_FRAME_PATH = LIVE_DIR / "frame_raw.jpg"
LIVE_STATUS_PATH = LIVE_DIR / "status.json"
CLIP_REQUEST_PATH = LIVE_DIR / "clip_request.json"

YOLO26_PT = MODELS_DIR / "yolo26n.pt"
YOLO26_OV = MODELS_DIR / "yolo26n_openvino_model"
YOLO26S_PT = MODELS_DIR / "yolo26s.pt"
YOLO26S_OV = MODELS_DIR / "yolo26s_openvino_model"
YOLO26M_PT = MODELS_DIR / "yolo26m.pt"
YOLO26M_OV = MODELS_DIR / "yolo26m_openvino_model"
YOLO26X_PT = MODELS_DIR / "yolo26x.pt"
YOLO26X_OV = MODELS_DIR / "yolo26x_openvino_model"
YOLO11_PT = MODELS_DIR / "yolo11n.pt"

BIRD_CLASS_ID = 14  # COCO class id for "bird"
TARGET_PRESETS: dict[str, dict[str, Any]] = {
    "bird": {"class_id": 14, "label": "bird", "title": "🐦 Птицы (рабочий)"},
    "cat": {"class_id": 15, "label": "cat", "title": "🐱 Коты (тест)"},
}

VISITS_COLUMNS = [
    "visit_id",
    "date",
    "start_time",
    "end_time",
    "duration_sec",
    "max_conf",
    "max_birds",
    "brightness",
    "image_path",
    "species",
]

# Виды с малым числом независимых серий учитываются после проверки.
REVIEW_BIRD_CLASSES = ("Лазоревка", "Дубонос")
DEFAULT_BIRD_CLASSES = ["Синица", "Воробей", "Поползень", *REVIEW_BIRD_CLASSES, "Снегирь", "Другая птица"]

DEFAULT_CONFIG: dict[str, Any] = {
    "city": "Minsk",
    "region": "Belarus",
    "timezone": "Europe/Minsk",
    "latitude": 53.9006,
    "longitude": 27.5590,
    "camera_index": 0,
    "frame_width": 1280,
    "frame_height": 720,
    "target_fps": 12.0,
    "stream_port": 8502,
    "schedule_start": "07:30",
    "schedule_end": "18:00",
    # Нормализованные координаты зоны кормушки [x1, y1, x2, y2] от 0.0 до 1.0
    "roi": [0.15, 0.15, 0.85, 0.85],
    # Зона лотка с семечками для датчика наполненности [x1, y1, x2, y2]
    "tray_roi": [0.38, 0.55, 0.66, 0.81],
    # Калибровка датчика корма (доля заполненных строк профиля текстуры/яркости)
    "food_cal_empty": 0.10,
    "food_cal_full": 0.82,
    # Подсвечивать распознанный слой семечек прямо на живом видео
    "show_food_overlay": True,
    # Порог площади движения OpenCV (% от площади ROI)
    "motion_min_area_pct": 0.4,
    # Порог уверенности YOLO для детекции
    "yolo_conf": 0.20,
    # Модель детекции: "yolo26x" (флагман 55M), "yolo26m" (20M), "yolo26s" (9.5M), "yolo26n" (2.4M)
    "model_variant": "yolo26x",
    # Устройство OpenVINO: "xpu" (Intel Arc GPU) или "cpu"
    "inference_device": "xpu",
    # Пауза между кадрами с птицей (сек), в пределах которой это один визит
    "visit_gap_sec": 6.0,
    # Минимальное число подтверждённых кадров YOLO, чтобы засчитать визит
    "min_confirm_frames": 2,
    # Кого ищем: "bird" (класс 14) или "cat" (класс 15 — для вечернего теста)
    "target_mode": "bird",
    # Использовать ли обученный классификатор имён/видов, если он готов
    "use_custom_classifier": True,
    # Настраиваемые имена/виды для интерактивного обучения (отдельно для птиц и котов)
    "custom_classes": {
        "bird": DEFAULT_BIRD_CLASSES,
        "cat": ["Васька", "Мини", "Третий кот"],
    },
    # Тема интерфейса: "light" или "dark"
    "ui_theme": "light",
    # Автообновление виджетов эфира в браузере
    "auto_refresh": True,
}


def get_visits_paths(mode: str = "bird") -> tuple[Path, Path]:
    """Раздельные пути для лога и фото: data/visits/bird/ и data/visits/cat/."""
    safe_mode = "cat" if mode == "cat" else "bird"
    base = VISITS_DIR / safe_mode
    photos = base / "photos"
    base.mkdir(parents=True, exist_ok=True)
    photos.mkdir(parents=True, exist_ok=True)
    return base / "visits.csv", photos


def ensure_dirs() -> None:
    for d in (
        DATA_DIR,
        VISITS_DIR,
        PHOTOS_DIR,
        BENCHMARK_DIR,
        LIVE_DIR,
        TRAINER_DIR,
        INBOX_DIR,
        DATASET_DIR,
        MODELS_DIR,
        CUSTOM_CLS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
    get_visits_paths("bird")
    get_visits_paths("cat")


def load_config() -> dict[str, Any]:
    ensure_dirs()
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception:
            pass
    else:
        save_config(cfg)
    return cfg


def save_config(cfg: dict[str, Any]) -> None:
    ensure_dirs()
    CONFIG_PATH.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def roi_to_pixels(roi: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(width - 2, int(round(roi[0] * width))))
    y1 = max(0, min(height - 2, int(round(roi[1] * height))))
    x2 = max(x1 + 2, min(width, int(round(roi[2] * width))))
    y2 = max(y1 + 2, min(height, int(round(roi[3] * height))))
    return x1, y1, x2, y2
