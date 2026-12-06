"""Выбор прямоугольной зоны кормушки (ROI) мышкой и сохранение в data/config.json.

Запуск:
    python src/select_roi.py              # с камеры из config.json (или последней найденной)
    python src/select_roi.py 1            # с камеры по индексу 1
    python src/select_roi.py path/img.jpg # по сохранённому снимку
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

from config import load_config, save_config


def grab_frame(source: str | int) -> tuple[object | None, int | None]:
    if isinstance(source, str) and Path(source).exists():
        img = cv2.imread(source)
        return img, None

    cam_idx = int(source)
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    cfg = load_config()
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["frame_height"])
    if not cap.isOpened():
        return None, cam_idx
    # Пропускаем несколько кадров, чтобы стабилизировалась автоэкспозиция
    frame = None
    for _ in range(10):
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    return frame, cam_idx


def main() -> None:
    cfg = load_config()
    src: str | int = sys.argv[1] if len(sys.argv) > 1 else cfg["camera_index"]
    if isinstance(src, str) and src.isdigit():
        src = int(src)

    frame, cam_idx = grab_frame(src)
    if frame is None:
        print(f"Не удалось получить кадр из источника: {src}")
        return

    h, w = frame.shape[:2]
    print("Выдели мышкой прямоугольник вокруг кормушки и нажми ENTER или SPACE (ESC — отмена).")
    x, y, rw, rh = cv2.selectROI("Select Feeder ROI (ENTER = save, ESC = cancel)", frame, showCrosshair=True)
    cv2.destroyAllWindows()

    if rw <= 10 or rh <= 10:
        print("Отменено: зона не выбрана.")
        return

    roi = [
        round(x / w, 4),
        round(y / h, 4),
        round((x + rw) / w, 4),
        round((y + rh) / h, 4),
    ]
    cfg["roi"] = roi
    if cam_idx is not None:
        cfg["camera_index"] = cam_idx
    save_config(cfg)
    print(f"Сохранено в data/config.json -> roi={roi}, camera_index={cfg['camera_index']}")


if __name__ == "__main__":
    main()
