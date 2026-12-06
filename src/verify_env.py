import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from ultralytics import YOLO

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PT_PATH = MODELS_DIR / "yolo26n.pt"
OV_DIR = MODELS_DIR / "yolo26n_openvino_model"


def bench_ultralytics(model: YOLO, dummy: np.ndarray, device: str, runs: int = 10) -> float:
    model.predict(dummy, device=device, imgsz=640, verbose=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(dummy, device=device, imgsz=640, verbose=False)
    return (time.perf_counter() - t0) * 1000 / runs


def main() -> None:
    core = ov.Core()
    print(f"OpenCV: {cv2.__version__} | OpenVINO: {ov.__version__}")
    print(f"OpenVINO devices: {core.available_devices}")

    pt_model = YOLO(str(PT_PATH))
    pt_ms = bench_ultralytics(pt_model, np.zeros((480, 640, 3), dtype=np.uint8), device="cpu")
    print(f"YOLO26n PyTorch CPU:        {pt_ms:.1f} ms/frame ({1000/pt_ms:.1f} FPS)")
    print(f"Weights: {PT_PATH} ({PT_PATH.stat().st_size / 1e6:.2f} MB)")

    if not OV_DIR.exists():
        print("Exporting YOLO26n to OpenVINO (static 640x640)...")
        exported = pt_model.export(format="openvino", imgsz=640, dynamic=False)
        print(f"Exported to: {exported}")

    ov_model = YOLO(str(OV_DIR), task="detect")
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)

    for dev in ["cpu", "xpu"]:
        try:
            ms = bench_ultralytics(ov_model, dummy, device=dev)
            print(f"YOLO26n OpenVINO {dev:4s}: {ms:.1f} ms/frame ({1000/ms:.1f} FPS)")
        except Exception as exc:
            print(f"YOLO26n OpenVINO {dev:4s}: FAILED ({exc})")


if __name__ == "__main__":
    main()
