"""Download official models and convert them for Intel graphics (OpenVINO).

    python evaluation/export_models.py            convert everything
    python evaluation/export_models.py yolo26m    convert one model

Needs requirements-dev.txt. The app itself only needs the converted files in models/.
"""

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "data" / "weights"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data" / "ultralytics"))

from vision.detectors import COCO80, MODELS_DIR  # noqa: E402

# "found" is the share of objects each model found in our accuracy test (docs/BENCHMARK.md).
# The YOLO26 models are stored in 8 bits, tuned on 300 sample photos: about 30% faster for less than
# one point of accuracy. YOLO11n is left as the guide has it.
YOLO_MODELS = {
    "yolo11n": dict(title="YOLO11n (guide baseline)", found=40.8, auto=False),
    "yolo26n": dict(title="YOLO26n (smallest)", found=41.3),
    "yolo26s": dict(title="YOLO26s (fast)", found=49.1),
    "yolo26m": dict(title="YOLO26m (balanced)", found=53.1),
}
RFDETR_MODELS = {"rfdetr_s": dict(title="RF-DETR Small (most accurate)", found=57.5)}


def publish(xml: Path, key: str, info: dict) -> None:
    """Copy a converted model into models/<key>/ with a description the app can read."""
    folder = MODELS_DIR / key
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(xml, folder / "model.xml")
    shutil.copy(xml.with_suffix(".bin"), folder / "model.bin")
    (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{key}: ready, {(folder / 'model.bin').stat().st_size / 1e6:.0f} MB")


def calibration_data() -> Path:
    """Sample photos that show the converter which number ranges the model really uses."""
    from evaluation.evaluate import download

    folder = ROOT / "data" / "photos"
    download(
        json.loads((ROOT / "evaluation" / "calibration_photos.json").read_text()), folder / "calibration", "train2017"
    )
    description = folder / "calibration.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(COCO80))
    description.write_text(f"path: {folder.as_posix()}\ntrain: calibration\nval: calibration\nnames:\n{names}\n")
    return description


def convert_yolo(key: str) -> None:
    from ultralytics import YOLO

    folder = WORK / key
    folder.mkdir(parents=True, exist_ok=True)
    options = dict(quantize=16) if key == "yolo11n" else dict(quantize=8, data=str(calibration_data()), batch=1)
    os.chdir(folder)
    # dynamic=True lets one file serve landscape, upright and square pictures.
    exported = Path(YOLO(f"{key}.pt").export(format="openvino", imgsz=640, dynamic=True, **options))
    publish(next((folder / exported).glob("*.xml")), key, dict(YOLO_MODELS[key], family="yolo", labels=list(COCO80)))


def convert_rfdetr(key: str) -> None:
    from rfdetr import RFDETRSmall

    folder = WORK / key
    folder.mkdir(parents=True, exist_ok=True)
    RFDETRSmall().export(format="openvino", output_dir=str(folder))
    publish(next(folder.glob("*.xml")), key, dict(RFDETR_MODELS[key], family="rfdetr", labels=list(COCO80)))


if __name__ == "__main__":
    for name in sys.argv[1:] or [*YOLO_MODELS, *RFDETR_MODELS]:
        convert_rfdetr(name) if name in RFDETR_MODELS else convert_yolo(name)
