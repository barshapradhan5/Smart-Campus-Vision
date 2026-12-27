"""Builds the training photos for the 81st object, the ID card.

No real person's card is used anywhere:
  * MIDV-2020 provides photos of mock ID cards with computer-generated faces
    (CC BY-SA 2.5, faces by Generated Photos, ftp://smartengines.com/midv-2020/).
  * Made-up campus cards are drawn here, because student cards look different from national ones.
Cards are also pasted into ordinary desk photos at many sizes and angles, some partly covered.

    python training/fetch_midv.py data/midv      download the mock cards (2.7 GB)
    python training/photos.py data/midv          build data/id_card_dataset.zip
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Two card designs are kept only for testing, so the test shows whether the model learned
# "an ID card" and not "these three cards".
TRAIN_DESIGNS, TEST_DESIGNS = ("alb_id", "esp_id", "est_id"), ("fin_id", "svk_id")
COLLEGES = ("GREENFIELD COLLEGE", "NORTH LAKE UNIVERSITY", "CITY INSTITUTE", "RIVERSIDE CAMPUS", "HILLTOP TECH")
FIELDS = ("Name", "Roll No", "Course", "Valid till", "Dept", "Blood group", "Phone", "Batch")

Box = tuple[int, int, int, int]


def card_box(corners: np.ndarray, width: int, height: int) -> Box:
    """The upright box around four card corners, cut off at the picture's edge."""
    x1, y1 = np.clip(corners.min(axis=0), 0, [width, height])
    x2, y2 = np.clip(corners.max(axis=0), 0, [width, height])
    return int(x1), int(y1), int(x2), int(y2)


def make_campus_card(rng: np.random.Generator, face: np.ndarray) -> np.ndarray:
    """Draw a made-up student card: coloured band, photo, text lines and a barcode."""
    upright = rng.random() < 0.55
    width, height = (400, 640) if upright else (640, 400)
    paper = tuple(int(v) for v in rng.integers(225, 256, 3))
    band = tuple(int(v) for v in rng.integers(10, 190, 3))
    card = Image.new("RGB", (width, height), paper)
    pen = ImageDraw.Draw(card)
    band_height = int(height * rng.uniform(0.14, 0.24))
    pen.rectangle([0, 0, width, band_height], fill=band)
    pen.text(
        (18, band_height * 0.28), str(rng.choice(COLLEGES)), fill="white", font=ImageFont.load_default(width // 16)
    )
    if rng.random() < 0.5:
        pen.rectangle([0, height - 26, width, height], fill=band)

    face_width = int(width * (rng.uniform(0.38, 0.5) if upright else rng.uniform(0.24, 0.32)))
    face_height = int(face_width * 1.25)
    portrait = Image.fromarray(cv2.resize(face, (face_width, face_height))[:, :, ::-1])
    left = (width - face_width) // 2 if upright else (22 if rng.random() < 0.6 else width - face_width - 22)
    top = band_height + 18
    card.paste(portrait, (left, top))

    text_left = 26 if upright or left > width / 2 else face_width + 50
    text_top = top + face_height + 14 if upright else top + 4
    size = int(rng.integers(17, 25))
    for field in rng.choice(FIELDS, size=int(rng.integers(3, 6)), replace=False):
        value = "".join(rng.choice(list("ABCDEFGHKLMNPRSTUVWXYZ0123456789"), int(rng.integers(5, 12))))
        pen.text((text_left, text_top), f"{field}: {value}", fill=(30, 30, 45), font=ImageFont.load_default(size))
        text_top += int(size * 1.45)
    if rng.random() < 0.6:
        x, bar_top = 30, height - 74
        while x < width * 0.62:
            bar = int(rng.integers(1, 5))
            pen.rectangle([x, bar_top, x + bar, bar_top + 38], fill="black")
            x += bar + int(rng.integers(2, 6))
    return np.array(card)[:, :, ::-1].copy()


def paste_card(
    background: np.ndarray,
    card: np.ndarray,
    rng: np.random.Generator,
    width_share: float | None = None,
    cover: float = 0.0,
) -> tuple[np.ndarray, Box]:
    """Place a card in a photo with a random angle, tilt, light and sharpness. Returns the visible box.

    `cover` hides that share of the card, as if something lay in front of it.
    """
    height, width = background.shape[:2]
    card_h, card_w = card.shape[:2]
    share = width_share or float(np.exp(rng.uniform(np.log(0.06), np.log(0.5))))  # small cards as often as large
    scale = share * width / max(card_h, card_w)
    half = np.array([card_w, card_h]) * scale / 2
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * half
    angle = np.deg2rad(rng.normal(0, 16) if rng.random() < 0.8 else rng.uniform(-180, 180))
    corners = corners @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    corners += rng.uniform(-0.09, 0.09, (4, 2)) * 2 * half.min()  # tilt towards or away from the camera
    room = np.abs(corners).max(axis=0) * 0.8
    middle = [rng.uniform(min(r, s / 2), max(s - r, s / 2)) for r, s in zip(room, (width, height))]
    corners += middle

    shape = np.zeros((card_h, card_w), np.uint8)
    radius = int(0.045 * max(card_h, card_w))
    cv2.rectangle(shape, (radius, 0), (card_w - radius, card_h), 255, -1)
    cv2.rectangle(shape, (0, radius), (card_w, card_h - radius), 255, -1)
    for x in (radius, card_w - radius):
        for y in (radius, card_h - radius):
            cv2.circle(shape, (x, y), radius, 255, -1)
    if cover > 0:
        side = int(rng.integers(4))
        if side == 0:
            shape[: int(card_h * cover)] = 0
        elif side == 1:
            shape[int(card_h * (1 - cover)) :] = 0
        elif side == 2:
            shape[:, : int(card_w * cover)] = 0
        else:
            shape[:, int(card_w * (1 - cover)) :] = 0

    source = np.float32([[0, 0], [card_w, 0], [card_w, card_h], [0, card_h]])
    move = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
    smooth = max(0.0, 0.45 / scale - 0.45)  # avoids jagged edges when a big card is shrunk a lot
    soft = cv2.GaussianBlur(card, (0, 0), smooth) if smooth > 0.3 else card
    placed = cv2.warpPerspective(soft, move, (width, height), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(shape, move, (width, height)).astype(np.float32)[:, :, None] / 255
    light = rng.uniform(0.6, 1.12) * (1 + rng.uniform(-0.07, 0.07, 3))
    placed = np.clip(placed * light + rng.uniform(-8, 12), 0, 255)
    picture = (background * (1 - mask) + placed * mask).astype(np.uint8)
    rows, columns = np.nonzero(mask[:, :, 0] > 0.5)
    if not len(rows):
        return background, (0, 0, 0, 0)
    return picture, (int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1)


def _shrink(picture: np.ndarray, longest: int) -> np.ndarray:
    scale = longest / max(picture.shape[:2])
    return cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else picture


class _Set:
    """One part of the dataset (train, val or test) in YOLO's folder layout."""

    def __init__(self, root: Path, part: str) -> None:
        self.pictures, self.labels, self.count = root / "images" / part, root / "labels" / part, 0
        for folder in (self.pictures, self.labels):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)

    def add(self, name: str, picture: np.ndarray, boxes: list[Box]) -> None:
        height, width = picture.shape[:2]
        rows = [
            f"0 {(x1 + x2) / 2 / width:.5f} {(y1 + y2) / 2 / height:.5f} "
            f"{(x2 - x1) / width:.5f} {(y2 - y1) / height:.5f}"
            for x1, y1, x2, y2 in boxes
            if x2 - x1 > 5 and y2 - y1 > 5
        ]
        cv2.imwrite(str(self.pictures / f"{name}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
        (self.labels / f"{name}.txt").write_text("\n".join(rows))
        self.count += 1


def _midv_photo(source: Path, design: str, number: int, notes: dict) -> tuple[np.ndarray, Box] | None:
    path = source / "photos" / design / f"{number:02d}.jpg"
    if not path.exists() or path.name not in notes:
        return None
    picture, scale = cv2.imread(str(path)), float(path.with_suffix(".scale").read_text())
    outline = next(
        r["shape_attributes"] for r in notes[path.name] if r["region_attributes"].get("field_name") == "doc_quad"
    )
    corners = np.stack([outline["all_points_x"], outline["all_points_y"]], axis=1) * scale
    small = _shrink(picture, 960)
    corners *= small.shape[1] / picture.shape[1]
    return small, card_box(corners, small.shape[1], small.shape[0])


def _notes(folder: Path, design: str) -> dict[str, list]:
    data = json.loads((folder / f"{design}.json").read_text(encoding="utf-8"))["_via_img_metadata"]
    return {entry["filename"]: entry["regions"] for entry in data.values()}


def build(source: Path, out: Path, pasted: int = 2400, plain: int = 400, seed: int = 11) -> Path:
    """Create the whole dataset. Returns the path of data.yaml."""
    rng = np.random.default_rng(seed)
    backgrounds = sorted((ROOT / "data" / "photos" / "backgrounds").glob("*.jpg"))
    cards, faces = [], []
    for design in TRAIN_DESIGNS:
        notes = _notes(source / "ann_tpl" / "annotations", design)
        for path in sorted((source / "templates" / design).glob("*.jpg")):
            template, scale = cv2.imread(str(path)), float(path.with_suffix(".scale").read_text())
            cards.append(template)
            for region in notes.get(path.name, []):
                if region["region_attributes"].get("field_name") == "photo":
                    x, y, w, h = (int(region["shape_attributes"][k] * scale) for k in ("x", "y", "width", "height"))
                    faces.append(template[y : y + h, x : x + w])

    train, val, test = _Set(out, "train"), _Set(out, "val"), _Set(out, "test")
    for design in (*TRAIN_DESIGNS, *TEST_DESIGNS):
        notes = _notes(source / "ann_photo" / "annotations", design)
        for number in range(100):
            sample = _midv_photo(source, design, number, notes)
            if sample is not None:
                part = test if design in TEST_DESIGNS else val if number % 10 == 0 else train
                part.add(f"{design}_{number:02d}", sample[0], [sample[1]])

    def background() -> np.ndarray:
        return _shrink(cv2.imread(str(backgrounds[rng.integers(len(backgrounds))])), 800)

    for i in range(pasted):
        picture, boxes = background(), []
        for _ in range(1 if rng.random() < 0.75 else 2):
            made_up = rng.random() < 0.6
            card = (
                make_campus_card(rng, faces[rng.integers(len(faces))]) if made_up else cards[rng.integers(len(cards))]
            )
            cover = float(rng.uniform(0.1, 0.5)) if rng.random() < 0.3 else 0.0
            picture, box = paste_card(picture, card, rng, cover=cover)
            boxes.append(box)
        if rng.random() < 0.35:
            picture = cv2.GaussianBlur(picture, (0, 0), float(rng.uniform(0.4, 1.4)))
        (val if i % 15 == 0 else train).add(f"pasted_{i:04d}", picture, boxes)
    for i in range(plain):  # photos without any card teach the model what is NOT an ID card
        train.add(f"plain_{i:04d}", background(), [])

    # Photos for the final check: no card in them, and never used in training.
    check = out / "images" / "check"
    shutil.rmtree(check, ignore_errors=True)
    check.mkdir(parents=True)
    for path in sorted((ROOT / "data" / "photos" / "test").glob("*.jpg"))[:150]:
        shutil.copy(path, check / path.name)

    out.joinpath("data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: id card\n"
    )
    out.joinpath("SOURCES.txt").write_text(
        "ID cards: MIDV-2020, CC BY-SA 2.5, mock documents; faces by Generated Photos (https://generated.photos).\n"
        "Backgrounds: COCO 2017 training photos (https://cocodataset.org).\n"
        "For training only. Do not publish this folder.\n"
    )
    print(f"train {train.count}, val {val.count}, test {test.count} photos in {out}")
    return out / "data.yaml"


if __name__ == "__main__":
    from evaluation.evaluate import download

    download(
        json.loads((ROOT / "evaluation" / "background_photos.json").read_text()),
        ROOT / "data" / "photos" / "backgrounds",
        "train2017",
    )
    target = ROOT / "data" / "id_card_dataset"
    build(Path(sys.argv[1]), target)
    print("Packed:", shutil.make_archive(str(target), "zip", target))
