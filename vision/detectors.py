"""Detection models behind one simple interface.

Every model answers the same question, `detect(picture)`, so the rest of the app does not care
whether YOLO or RF-DETR is running. OpenVINO runs them on Intel graphics or on the CPU.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "cache"

SCORE_FLOOR = 0.10  # weak boxes are kept for the tracker: half-hidden objects score low
OVERLAP_LIMIT = 0.70  # above this overlap, two boxes of one kind are treated as duplicates

COCO80 = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,"
    "parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,"
    "tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,"
    "tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,"
    "hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,"
    "cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush"
).split(",")

# RF-DETR uses the original COCO numbering, which has gaps (there is no object 12, 26, 29...).
_GAPS = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
_FROM_COCO91 = {original: i for i, original in enumerate(n for n in range(1, 91) if n not in _GAPS)}


@dataclass(frozen=True)
class ModelInfo:
    """Read from models/<name>/info.json."""

    key: str
    title: str
    family: str  # "yolo" or "rfdetr"
    labels: tuple[str, ...]
    found: float  # share of objects found in our accuracy test; used to rank models
    auto: bool = True  # may the app choose this model by itself?
    replaces: str | None = None  # an own-trained model takes the place of the one it grew from
    limits: dict[str, float] = field(default_factory=dict)  # objects that need a stricter limit than the slider

    @classmethod
    def load(cls, folder: Path) -> ModelInfo:
        data = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}  # a file from a newer version may hold more; that must not stop the app
        return cls(key=folder.name, **{k: v for k, v in data.items() if k in known} | {"labels": tuple(data["labels"])})


def available_models(models_dir: Path = MODELS_DIR) -> dict[str, ModelInfo]:
    """Every converted model on this computer, most accurate first."""
    infos = [ModelInfo.load(p.parent) for p in models_dir.glob("*/info.json") if (p.parent / "model.xml").exists()]
    return {i.key: i for i in sorted(infos, key=lambda i: (-i.found, i.key))}


@lru_cache(maxsize=1)
def openvino_core():
    import openvino as ov

    core = ov.Core()
    CACHE_DIR.mkdir(exist_ok=True)
    core.set_property({"CACHE_DIR": str(CACHE_DIR / "openvino")})  # makes every start after the first one fast
    return core


def input_shape_for(width: int, height: int) -> tuple[int, int]:
    """Model input (height, width) that wastes the least space on empty borders."""
    ratio = width / height
    if ratio >= 1.5:
        return 384, 640
    if ratio <= 1 / 1.5:
        return 640, 384
    return 640, 640


def letterbox(picture: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Fit the picture into the model input without stretching it. Returns (tensor, scale, (left, top))."""
    height, width = picture.shape[:2]
    scale = min(shape[0] / height, shape[1] / width)
    new_w, new_h = round(width * scale), round(height * scale)
    left, top = (shape[1] - new_w) // 2, (shape[0] - new_h) // 2
    canvas = np.full((*shape, 3), 114, np.uint8)
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(picture, (new_w, new_h))
    tensor = canvas[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(tensor), scale, (left, top)


def decode_yolo(
    output: np.ndarray, scale: float, pad: tuple[int, int], min_score: float, overlap: float = OVERLAP_LIMIT
) -> sv.Detections:
    """Raw YOLO output (4 box numbers + one score per object type, per candidate) to clean boxes."""
    scores = output[4:].max(axis=0)
    keep = scores >= min_score
    if not keep.any():
        return sv.Detections.empty()
    classes, scores = output[4:, keep].argmax(axis=0), scores[keep]
    cx, cy, w, h = output[:4, keep]
    left, top = cx - w / 2, cy - h / 2
    # Shift each object type to its own area, so only boxes of the SAME type can remove each other.
    shifted = np.stack([left + classes * 4096, top, w, h], axis=1)
    best = np.array(cv2.dnn.NMSBoxes(shifted.tolist(), scores.tolist(), min_score, overlap)).flatten().astype(int)
    boxes = np.stack([left - pad[0], top - pad[1], left + w - pad[0], top + h - pad[1]], axis=1) / scale
    return sv.Detections(
        xyxy=boxes[best].astype(np.float32), confidence=scores[best].astype(np.float32), class_id=classes[best]
    )


def decode_rfdetr(boxes: np.ndarray, logits: np.ndarray, width: int, height: int, min_score: float) -> sv.Detections:
    """RF-DETR predicts a fixed set of objects, so no duplicate removal is needed."""
    scores = 1 / (1 + np.exp(-logits.astype(np.float32)))
    original, best = scores.argmax(axis=1), scores.max(axis=1)
    keep = [i for i in np.flatnonzero(best >= min_score) if int(original[i]) in _FROM_COCO91]
    if not keep:
        return sv.Detections.empty()
    cx, cy, w, h = boxes[keep].T
    xyxy = np.stack([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height], axis=1)
    return sv.Detections(
        xyxy=xyxy.astype(np.float32),
        confidence=best[keep].astype(np.float32),
        class_id=np.array([_FROM_COCO91[int(original[i])] for i in keep]),
    )


class Detector:
    """One converted model, ready to use on one device."""

    def __init__(self, folder: Path, device: str = "GPU", threads: int | None = None) -> None:
        self.folder, self.device = Path(folder), device
        self.info = ModelInfo.load(self.folder)
        self.labels = self.info.labels
        self._settings = {"PERFORMANCE_HINT": "LATENCY"}
        if threads and device == "CPU":
            self._settings["INFERENCE_NUM_THREADS"] = threads
        self._requests: dict[tuple[int, int], object] = {}
        self._lock = threading.Lock()

    def _request(self, shape: tuple[int, int]):
        """Prepare the model for one input shape the first time that shape is needed."""
        if shape not in self._requests:
            core = openvino_core()
            model = core.read_model(self.folder / "model.xml")
            if model.input(0).get_partial_shape().is_dynamic:
                model.reshape([1, 3, *shape])
            self._requests[shape] = core.compile_model(model, self.device, self._settings).create_infer_request()
        return self._requests[shape]

    def detect(self, picture: np.ndarray, min_score: float = SCORE_FLOOR) -> sv.Detections:
        """Find objects in one BGR picture. Boxes come back in that picture's pixels."""
        height, width = picture.shape[:2]
        with self._lock:
            if self.info.family == "rfdetr":
                return self._detect_rfdetr(picture, width, height, min_score)
            shape = input_shape_for(width, height)
            tensor, scale, pad = letterbox(picture, shape)
            request = self._request(shape)
            request.infer({0: tensor})
            found = decode_yolo(np.array(request.get_output_tensor(0).data[0]), scale, pad, min_score)
            return above_own_limit(found, self.labels, self.info.limits)

    def _detect_rfdetr(self, picture: np.ndarray, width: int, height: int, min_score: float) -> sv.Detections:
        side = 512  # RF-DETR Small always looks at a 512 x 512 picture
        tensor = cv2.resize(picture, (side, side))[:, :, ::-1].astype(np.float32) / 255.0
        tensor = (tensor - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        request = self._request((side, side))
        request.infer({0: np.ascontiguousarray(tensor.transpose(2, 0, 1)[None], dtype=np.float32)})
        outputs = [np.array(t.data[0]) for t in request.output_tensors]
        boxes = next(o for o in outputs if o.shape[-1] == 4)
        logits = next(o for o in outputs if o.shape[-1] != 4)
        return decode_rfdetr(boxes, logits, width, height, max(min_score, 0.25))

    def label(self, class_id: int) -> str:
        return self.labels[int(class_id)]


def above_own_limit(found: sv.Detections, labels: tuple[str, ...], limits: dict[str, float]) -> sv.Detections:
    """A newly trained object is reported too easily, so it has to be surer than the others to be shown."""
    if not limits or not len(found):
        return found
    needed = np.array([limits.get(labels[c], 0.0) for c in found.class_id])
    return found[found.confidence >= needed]


def one_name_per_object(found: sv.Detections) -> sv.Detections:
    """A doubtful model may box one thing twice, for example as "dog" and as "cat". Keep only the surer box."""
    if not len(found):
        return found
    return found.with_nms(0.6).with_nms(0.7, class_agnostic=True)


def open_detector(key: str, device: str = "GPU", threads: int | None = None) -> Detector:
    """Open a model on Intel graphics if possible, otherwise on the CPU. Check `.device` for the result."""
    blank = np.zeros((720, 1280, 3), np.uint8)
    for option in dict.fromkeys([device, "CPU"]):
        try:
            detector = Detector(MODELS_DIR / key, option, threads)
            detector.detect(blank)
            return detector
        except RuntimeError:
            if option == "CPU":
                raise
    raise RuntimeError(f"Could not open model {key!r}")
