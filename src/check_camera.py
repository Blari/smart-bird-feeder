"""Быстрая проверка подключённой USB-камеры перед стартом мониторинга.

Запуск:
    D:\\Work\\BirdFeederNPK\\.venv\\Scripts\\python.exe src\\check_camera.py [индекс_камеры]

Клавиши:
    S — сохранить тестовый кадр в data/benchmark/
    Q или Esc — выход
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

BENCH_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmark"
BENCH_DIR.mkdir(parents=True, exist_ok=True)


def list_cameras(max_index: int = 5) -> list[int]:
    found = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(idx)
            cap.release()
    return found


def main() -> None:
    if len(sys.argv) > 1:
        cam_idx = int(sys.argv[1])
    else:
        cams = list_cameras()
        print(f"Найденные камеры (индексы): {cams}")
        if not cams:
            print("Камеры не найдены. Проверь подключение USB.")
            return
        # Если подключена внешняя USB-камера (индекс 1), берём её, иначе встроенную (0)
        cam_idx = cams[-1]
        print(f"Открываю камеру с индексом {cam_idx} (можно указать другой аргументом: python src/check_camera.py 0)")

    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print(f"Не удалось открыть камеру {cam_idx}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Камера {cam_idx} открыта: {w}x{h}. Нажми S для снимка, Q для выхода.")

    prev_t = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Потерян кадр с камеры")
                break

            now = time.perf_counter()
            dt = now - prev_t
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            prev_t = now

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(gray.mean())

            preview = frame.copy()
            cv2.putText(
                preview,
                f"Cam {cam_idx} | {w}x{h} | FPS: {fps:.1f} | Brightness: {brightness:.0f}/255 | [S] shot [Q] quit",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            cv2.imshow("BirdFeeder Camera Check", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                fname = BENCH_DIR / f"test_shot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(fname), frame)
                print(f"Сохранён кадр: {fname}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
