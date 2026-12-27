"""Teaches YOLO an 81st object, the ID card, without changing the first 80.

A YOLO model has a body that understands pictures and a head that names objects. We freeze the body
and train only a NEW head, for one object. Then we join both heads onto the one body:

    picture -> body -> original head -> the 80 COCO objects, exactly as before
                    -> new head      -> the ID card, number 81

Training the whole model on ID cards alone would make it forget everything else.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import torch
from torch import nn
from ultralytics.nn.modules import Detect
from ultralytics.utils.tal import dist2bbox, make_anchors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision.detectors import COCO80, MODELS_DIR, letterbox  # noqa: E402

LABELS = [*COCO80, "id card"]


def train_new_head(size: str, data: Path, out: Path, epochs: int = 30, **options) -> Path:
    """Train a one-object head on a frozen body, for example size="yolo26m". Returns the best weights."""
    from ultralytics import YOLO

    model = YOLO(f"{size}.pt")
    body_layers = len(model.model.model) - 1  # everything except the head
    settings = dict(imgsz=640, batch=32, freeze=body_layers, close_mosaic=5, patience=10, plots=True, exist_ok=True)
    model.train(data=str(data), epochs=epochs, project=str(out), name=size, **{**settings, **options})
    return out / size / "weights" / "best.pt"


class TwoHeads(Detect):
    """The original head and the new head, giving one answer with 81 names.

    It counts as a `Detect` head so that the 8-bit converter keeps the final arithmetic exact.
    Box positions (0 to 640) and scores (0 to 1) must not share one 8-bit scale.
    """

    def __init__(self, old: Detect, new: Detect) -> None:
        nn.Module.__init__(self)
        self.old_boxes, self.old_names, self.old_dfl = old.cv2, old.cv3, old.dfl
        self.new_boxes, self.new_names, self.new_dfl = new.cv2, new.cv3, new.dfl
        self.stride = old.stride

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        anchors, strides = (a.transpose(0, 1) for a in make_anchors(features, self.stride, 0.5))

        def read(layers: nn.ModuleList) -> torch.Tensor:
            return torch.cat([layer(f).flatten(2) for layer, f in zip(layers, features)], dim=2)

        def place(raw: torch.Tensor) -> torch.Tensor:
            return dist2bbox(raw, anchors.unsqueeze(0), xywh=True, dim=1) * strides

        old_scores, new_scores = read(self.old_names).sigmoid(), read(self.new_names).sigmoid()
        boxes = torch.cat([place(self.old_dfl(read(self.old_boxes))), place(self.new_dfl(read(self.new_boxes)))], dim=2)
        first_80 = torch.cat([old_scores, torch.zeros_like(old_scores)], dim=2)
        number_81 = torch.cat([torch.zeros_like(new_scores), new_scores], dim=2)
        return torch.cat([boxes, first_80, number_81], dim=1)


class JoinedModel(nn.Module):
    """One body, two heads, 81 names."""

    def __init__(self, original: nn.Module, extra: nn.Module) -> None:
        super().__init__()
        self.body = nn.ModuleList(list(original.model)[:-1])
        self.head = TwoHeads(original.model[-1], extra.model[-1])
        self.keep, self.inputs = set(original.save), original.model[-1].f
        self.stride = original.stride

    def forward(self, picture: torch.Tensor) -> torch.Tensor:
        kept, x = [], picture
        for layer in self.body:
            if layer.f != -1:
                x = kept[layer.f] if isinstance(layer.f, int) else [x if j == -1 else kept[j] for j in layer.f]
            x = layer(x)
            kept.append(x if layer.i in self.keep else None)
        return self.head([kept[j] for j in self.inputs])


def join(original: nn.Module, extra: nn.Module) -> JoinedModel:
    """Put the new head next to the original one. Both must share the same body."""
    for before, after in zip(list(original.model)[:-1], list(extra.model)[:-1]):
        ours, theirs = before.state_dict(), after.state_dict()
        if ours.keys() != theirs.keys() or any(
            not torch.allclose(ours[k].float(), theirs[k].float(), atol=1e-3)
            for k in ours
            if ours[k].is_floating_point()
        ):
            raise ValueError("The two models do not have the same body, so their heads cannot be joined.")
    return JoinedModel(original, extra).eval()


def publish(size: str, new_head: Path, found: float, sample_photos: Path) -> Path:
    """Join, compress to 8 bits and place the result in models/, where the app finds it by itself."""
    import nncf
    import openvino as ov
    from ultralytics import YOLO
    from ultralytics.utils.export.openvino import torch2openvino

    original, extra = (YOLO(str(w)).model.float().eval() for w in (f"{size}.pt", new_head))
    photos = sorted(sample_photos.glob("*.jpg"))[:: max(1, len(list(sample_photos.glob("*.jpg"))) // 300)][:300]
    samples = nncf.Dataset(photos, lambda path: letterbox(cv2.imread(str(path)), (640, 640))[0])
    joined = join(original, extra)
    for model in (original, extra):  # merge helper layers first, or the 8-bit converter skips them
        model.fuse(verbose=False)
    converted = torch2openvino(
        joined, torch.zeros(1, 3, 384, 640), dynamic=True, quantize=8, calibration_dataset=samples
    )
    folder = MODELS_DIR / f"campus81_{size[-1]}"
    folder.mkdir(parents=True, exist_ok=True)
    ov.save_model(converted, folder / "model.xml", compress_to_fp16=True)
    info = dict(
        title=f"YOLO26{size[-1]} + ID card (my training)", family="yolo", labels=LABELS, found=found, replaces=size
    )
    info["limits"] = {"id card": 0.7}  # the lowest limit without a false card on the practice photos, see MODEL_CARD.md
    (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return folder


def score_on_unseen_cards(new_head: Path, data: Path) -> dict[str, float]:
    """Score the new head on real photos of card designs that were never used for training."""
    from ultralytics import YOLO

    result = YOLO(str(new_head)).val(data=str(data), split="test", imgsz=640, plots=False, verbose=False).box
    return {
        "average precision (AP50)": round(float(result.map50), 3),
        "cards found (recall)": round(float(result.mr), 3),
        "correct when it says ID card (precision)": round(float(result.mp), 3),
    }


def objects_kept(model_folder: Path, original_folder: Path, photos: list[Path]) -> float:
    """Share of the original model's detections that the finished 81-object model also gives (0 to 1)."""
    from vision.detectors import Detector

    before, after = Detector(original_folder, "CPU"), Detector(model_folder, "CPU")
    wanted = kept = 0
    for path in photos:
        picture = cv2.imread(str(path))
        old, new = before.detect(picture), after.detect(picture)
        for box, name, score in zip(old.xyxy, old.class_id, old.confidence) if len(old) else []:
            if score < 0.5:
                continue
            wanted += 1
            if len(new):
                left, top = torch.tensor(new.xyxy[:, :2]).maximum(torch.tensor(box[:2])).T
                right, bottom = torch.tensor(new.xyxy[:, 2:]).minimum(torch.tensor(box[2:])).T
                shared = (right - left).clamp(0) * (bottom - top).clamp(0)
                areas = torch.tensor((new.xyxy[:, 2:] - new.xyxy[:, :2]).prod(1)) + (box[2:] - box[:2]).prod()
                same = (shared / (areas - shared) > 0.7).numpy() & (new.class_id == name) & (new.confidence > 0.35)
                kept += bool(same.any())
    return kept / max(1, wanted)


def false_alarms(model_folder: Path, photos: list[Path], slider: float = 0.5) -> int:
    """How many ordinary photos without a card make the finished model shout "ID card"?"""
    from vision.detectors import Detector

    detector, card = Detector(model_folder, "CPU"), LABELS.index("id card")
    alarms = 0
    for path in photos:
        found = detector.detect(cv2.imread(str(path)))
        alarms += bool(len(found) and ((found.class_id == card) & (found.confidence >= slider)).any())
    return alarms


def nvidia_speed(size: str) -> float:
    """Milliseconds per picture on an NVIDIA GPU, for the interview question about GPUs."""
    from ultralytics import YOLO

    model, picture = YOLO(f"{size}.pt"), torch.rand(1, 3, 384, 640, device="cuda").half()
    network = model.model.half().cuda().eval()
    with torch.no_grad():
        for _ in range(20):
            network(picture)
        torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(100):
            network(picture)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / 100
