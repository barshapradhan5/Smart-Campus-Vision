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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "data" / "weights"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data" / "ultralytics"))

from vision.detectors import COCO80, MODELS_DIR  # noqa: E402

# "found" is the share of objects each model found in our accuracy test (docs/BENCHMARK.md).
# The YOLO26 models are stored in 8 bits, tuned on 300 sample photos: about 30% faster for less than
# one point of accuracy. The YOLO11 models are left as the workshop has them.
YOLO_MODELS = {
    "yolo11n": dict(title="YOLO11n (guide baseline)", found=40.8, auto=False),
    "yolo11s": dict(title="YOLO11s", found=48.0, auto=False),
    "yolo26n": dict(title="YOLO26n (smallest)", found=41.3),
    "yolo26s": dict(title="YOLO26s (fast)", found=49.1),
    "yolo26m": dict(title="YOLO26m (balanced)", found=53.1),
}
RFDETR_MODELS = {"rfdetr_s": dict(title="RF-DETR Small (most accurate)", found=57.0)}
# Two models that know other names than the usual 80. Their names are also in the workshop's entry form.
CAMPUS_LIST = dict(title="Campus list (YOLOE-11s)", found=36.0, auto=False)
OPEN_IMAGES = dict(title="Open Images (601 types)", found=29.0, auto=False)
# Both together: the first model is believed about everyday objects, the second adds pens, markers and more.
PAIR = dict(title="YOLO26s + campus list", family="pair", parts=["campus81_s", "campus_list"], labels=[], found=48.9)
# Open Images names that mean the same thing in this app. The others keep their own name.
SAME_THING = {
    "person": ("Person", "Man", "Woman", "Boy", "Girl", "Human body"),
    "cell phone": ("Mobile phone",),
    "tv": ("Television", "Computer monitor"),
    "mouse": ("Computer mouse",),
    "mouse (animal)": ("Mouse",),
    "keyboard": ("Computer keyboard",),
    "cup": ("Coffee cup", "Mug"),
    "clock": ("Clock", "Wall clock", "Alarm clock", "Digital clock"),
    "couch": ("Couch", "Studio couch", "Sofa bed", "Loveseat"),
    "car": ("Car", "Taxi", "Limousine"),
    "remote": ("Remote control",),
    "microwave": ("Microwave oven",),
    "bin": ("Waste container",),
}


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
    small = key.startswith("yolo26")
    options = dict(quantize=8, data=str(calibration_data()), batch=1) if small else dict(quantize=16)
    os.chdir(folder)
    # dynamic=True lets one file serve landscape, upright and square pictures.
    exported = Path(YOLO(f"{key}.pt").export(format="openvino", imgsz=640, dynamic=True, **options))
    publish(next((folder / exported).glob("*.xml")), key, dict(YOLO_MODELS[key], family="yolo", labels=list(COCO80)))


def last_step(xml: Path):
    """The converted model with the two things we need from its end: the boxes and the scores per name."""
    from vision.detectors import openvino_core

    graph = openvino_core().read_model(xml)
    boxes, scores = graph.output(0).get_node().input_value(0).get_node().input_values()[:2]
    return graph, boxes, scores


def publish_with_scores(graph, boxes, scores, key: str, info: dict) -> None:
    """Save the model so that it returns exactly these scores. Outlines (masks) are left out: we show boxes."""
    import openvino as ov
    from openvino import opset13 as ops

    xml = WORK / key / "one_row_per_name.xml"
    ov.save_model(ov.Model([ops.concat([boxes, scores], 1).output(0)], graph.get_parameters()), xml)
    publish(xml, key, info)


def convert_open_images(key: str) -> None:
    """601 names. Names for the same thing share one row, and body parts are left out: this app counts things.

    Doing this inside the model keeps the app simple: "man" and "woman" arrive as "person", like everywhere else.
    """
    from openvino import opset13 as ops
    from ultralytics import YOLO

    folder = WORK / key
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)
    model = YOLO("yolov8s-oiv7.pt")
    exported = Path(model.export(format="openvino", imgsz=640, dynamic=True, quantize=16))
    names = list(model.names.values())
    merged = {name: [names.index(word) for word in words] for name, words in SAME_THING.items()}
    taken = {i for numbers in merged.values() for i in numbers}
    alone = {n.lower(): i for i, n in enumerate(names) if i not in taken and n[:6] != "Human " and n != "Clothing"}
    graph, boxes, scores = last_step(next((folder / exported).glob("*.xml")))
    longest = max(len(numbers) for numbers in merged.values())
    table = np.array([(numbers * longest)[:longest] for numbers in merged.values()])
    best = ops.reduce_max(ops.gather(scores, table, 1), 2)  # a shared row takes the best of its names
    rows = ops.concat([ops.gather(scores, np.array(list(alone.values())), 1), best], 1)
    publish_with_scores(graph, boxes, rows, key, dict(OPEN_IMAGES, family="yolo", labels=[*alone, *merged]))


def convert_campus_list(key: str) -> None:
    """YOLOE with our list of campus objects, and the word vectors learned by training/campus_words.py."""
    import torch
    from openvino import opset13 as ops
    from ultralytics import YOLOE

    folder, words = WORK / key, np.load(ROOT / "training" / "campus_words.npz")
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)
    names = [str(n) for n in words["names"]]
    model = YOLOE("yoloe-11s-seg.pt")
    model.set_classes(names, torch.from_numpy(words["vectors"])[None])
    exported = Path(model.export(format="openvino", imgsz=640, dynamic=True, quantize=16))
    graph, boxes, scores = last_step(next((folder / exported).glob("*.xml")))
    before_sigmoid = scores.get_node().input_value(0)
    moved = ops.sigmoid(ops.add(before_sigmoid, words["shifts"][None, :, None].astype(np.float32)))
    whole = [n for n in names if n not in COCO80]  # small single things, often held close to the camera
    publish_with_scores(graph, boxes, moved, key, dict(CAMPUS_LIST, family="yolo", labels=names, whole=whole))


def describe_pair(key: str) -> None:
    """A pair has no model file of its own, only a description that names its two models."""
    (MODELS_DIR / key).mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / key / "info.json").write_text(json.dumps(dict(PAIR, auto=False), indent=2), encoding="utf-8")
    print(f"{key}: ready, uses {' and '.join(PAIR['parts'])}")


def convert_rfdetr(key: str) -> None:
    import nncf
    import openvino as ov
    from rfdetr import RFDETRSmall

    folder = WORK / key
    small = folder / "small" / "model.xml"
    small.parent.mkdir(parents=True, exist_ok=True)
    RFDETRSmall().export(format="openvino", output_dir=str(folder))
    # Only the stored numbers shrink to 8 bits, the calculation stays as it was: half the file, the same answers.
    ov.save_model(nncf.compress_weights(ov.Core().read_model(next(folder.glob("*.xml")))), small)
    publish(small, key, dict(RFDETR_MODELS[key], family="rfdetr", labels=list(COCO80)))


CONVERTERS = {
    **dict.fromkeys(YOLO_MODELS, convert_yolo),
    **dict.fromkeys(RFDETR_MODELS, convert_rfdetr),
    "campus_list": convert_campus_list,
    "open_images": convert_open_images,
    "yolo26s_campus": describe_pair,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or CONVERTERS:
        CONVERTERS[name](name)
