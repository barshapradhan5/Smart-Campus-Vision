"""How many objects does each model really find?

    python evaluation/evaluate.py                    every converted model
    python evaluation/evaluate.py yolo26m yolo11n    only these

Uses 300 public photos of desks and classrooms that none of the models was trained on. To be fair,
every model may raise one false alarm per photo on average; we then compare what it finds.
"""

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision.detectors import COCO80, available_models, open_detector  # noqa: E402

PHOTOS = ROOT / "data" / "photos" / "test"
# The 26 object types the student guide lists as likely on campus.
CAMPUS = {
    COCO80.index(n)
    for n in "person,chair,laptop,mouse,keyboard,cell phone,book,clock,tv,scissors,backpack,handbag,umbrella,bottle,"
    "cup,banana,apple,bicycle,car,motorcycle,bus,truck,bench,dog,cat,bird".split(",")
}


def download(names: list[str], folder: Path, part: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def one(name: str) -> None:
        if not (folder / f"{name}.jpg").exists():
            address = f"https://s3.amazonaws.com/images.cocodataset.org/{part}/{name}.jpg"
            urllib.request.urlretrieve(address, folder / f"{name}.jpg")

    with ThreadPoolExecutor(24) as pool:
        list(pool.map(one, names))


def overlaps(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every pair: shared area over total area, and shared area over the area of a."""
    left_top, right_bottom = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(right_bottom - left_top, 0, None).prod(axis=2)
    area_a, area_b = (a[:, 2:] - a[:, :2]).prod(axis=1), (b[:, 2:] - b[:, :2]).prod(axis=1)
    return shared / (area_a[:, None] + area_b[None] - shared + 1e-9), shared / (area_a[:, None] + 1e-9)


def load_truth(labels: dict[str, list]) -> dict[str, dict]:
    truth = {}
    for name, objects in labels.items():
        height, width = cv2.imread(str(PHOTOS / f"{name}.jpg")).shape[:2]
        rows = np.array([o for o in objects if o[0] in CAMPUS], float).reshape(-1, 5)
        cx, cy, w, h = rows[:, 1] * width, rows[:, 2] * height, rows[:, 3] * width, rows[:, 4] * height
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        covered = np.zeros(len(boxes))
        if len(boxes) > 1:
            share = overlaps(boxes, boxes)[1]
            np.fill_diagonal(share, 0)
            covered = share.max(axis=1)
        truth[name] = dict(classes=rows[:, 0].astype(int), boxes=boxes, covered=covered, small=w * h < 32 * 32)
    return truth


def evaluate(key: str, truth: dict[str, dict]) -> dict:
    detector = open_detector(key)
    # Models with their own word list are compared by name: only names that COCO has too can be checked.
    coco = np.array([COCO80.index(n) if n in COCO80 else -1 for n in detector.labels])
    answers = []  # (score, photo, matched object or -1)
    for name, real in truth.items():
        found = detector.detect(cv2.imread(str(PHOTOS / f"{name}.jpg")))
        kinds = coco[found.class_id] if len(found) else []
        used: set[int] = set()
        for i in np.argsort(-found.confidence) if len(found) else []:
            if kinds[i] not in CAMPUS:
                continue
            match = -1
            if len(real["boxes"]):
                same = overlaps(found.xyxy[i : i + 1], real["boxes"])[0][0] * (real["classes"] == kinds[i])
                same[list(used)] = 0
                if same.max() >= 0.5:
                    match = int(same.argmax())
                    used.add(match)
            answers.append((float(found.confidence[i]), name, match))
    answers.sort(key=lambda a: -a[0])
    hits, false_alarms, cut_off = set(), 0, 1.0
    for score, name, match in answers:
        false_alarms += match < 0
        if false_alarms > len(truth):
            break
        cut_off = score
        if match >= 0:
            hits.add((name, match))

    def share(condition) -> float:
        wanted = [(n, i) for n, t in truth.items() for i in range(len(t["classes"])) if condition(t, i)]
        return round(100 * sum(w in hits for w in wanted) / len(wanted), 1)

    return dict(
        model=key,
        found=share(lambda t, i: True),
        overlapped=share(lambda t, i: t["covered"][i] >= 0.5),
        small=share(lambda t, i: t["small"][i]),
        slider_used=round(cut_off, 2),
    )


if __name__ == "__main__":
    photos = json.loads((Path(__file__).parent / "test_photos.json").read_text())
    download(list(photos), PHOTOS, "val2017")
    real_objects = load_truth(photos)
    print(f"{len(photos)} photos, {sum(len(t['classes']) for t in real_objects.values())} objects")
    print(f"{'model':14}{'found':>8}{'overlapped':>12}{'small':>8}{'slider':>8}")
    for name in sys.argv[1:] or available_models():
        r = evaluate(name, real_objects)
        print(f"{r['model']:14}{r['found']:>7}%{r['overlapped']:>11}%{r['small']:>7}%{r['slider_used']:>8}", flush=True)
