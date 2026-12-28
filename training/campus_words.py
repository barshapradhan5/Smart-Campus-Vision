"""Teaches the campus list model better names. The model itself is not changed.

YOLOE compares everything it sees with word vectors: 512 numbers that stand for a word such as "pen". In our
test it drew correct boxes around pens but called them "toothbrush". So the boxes were right and the names were
wrong. This script freezes the whole model and learns only the word vectors in CAMPUS_LIST from public photos.

    python training/campus_words.py photos    choose and download the photos (about 2 minutes)
    python training/campus_words.py learn     learn the vectors (about 3 minutes) -> training/campus_words.npz

evaluation/export_models.py then builds them into models/campus_list. Needs requirements-dev.txt.
Photos and labels: COCO and LVIS (CC BY 4.0), Open Images (CC BY 4.0); ID cards: see training/photos.py.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision.detectors import COCO80, input_shape_for, letterbox, openvino_core  # noqa: E402

DATA = ROOT / "data" / "campus"
WEIGHTS = ROOT / "data" / "weights" / "campus_list"
RESULT = ROOT / "training" / "campus_words.npz"
SORTED = ROOT / "training" / "marker_photos.json"  # markers that Open Images calls "pen", sorted out by eye

# The name shown in the app -> (the word YOLOE starts from, what LVIS calls it; "" = COCO or our own photos have it).
CAMPUS_LIST = {
    "person": ("person", ""), "chair": ("chair", ""), "laptop": ("laptop", ""), "mouse": ("computer mouse", ""),
    "keyboard": ("keyboard", ""), "cell phone": ("smartphone", ""), "book": ("book", ""), "bottle": ("bottle", ""),
    "cup": ("cup", ""), "backpack": ("backpack", ""), "handbag": ("handbag", ""), "umbrella": ("umbrella", ""),
    "clock": ("clock", ""), "tv": ("tv", ""), "scissors": ("scissors", ""), "banana": ("banana", ""),
    "apple": ("apple", ""), "bicycle": ("bicycle", ""), "car": ("car", ""), "motorcycle": ("motorcycle", ""),
    "bus": ("bus", ""), "truck": ("truck", ""), "bench": ("bench", ""), "dog": ("dog", ""), "cat": ("cat", ""),
    "bird": ("bird", ""), "remote": ("remote control", ""), "potted plant": ("potted plant", ""),
    "id card": ("identification card", ""), "pen": ("ink pen", "pen"), "marker": ("marker pen", "marker"),
    "pencil": ("wooden pencil", "pencil"), "calculator": ("calculator", "calculator"),
    "stapler": ("stapler", "stapler_(stapling_machine)"), "headphones": ("headphones", "earphone,headset"),
    "wallet": ("wallet", "wallet"), "watch": ("watch", "watch"),
    "glasses": ("glasses", "spectacles,sunglasses"), "projector": ("projector", "projector"),
    "whiteboard": ("whiteboard", "blackboard"), "fan": ("fan", "fan"), "bin": ("trash can", "trash_can"),
    "fire extinguisher": ("fire extinguisher", "fire_extinguisher"), "helmet": ("helmet", "helmet"),
    "speaker": ("speaker", "speaker_(stero_equipment)"),
    "microphone": ("microphone", "microphone"), "lamp": ("lamp", "lamp"),
}  # fmt: skip
# Things that look like a pen or a card. They are not in the list, but the vectors must learn to say no to them.
LOOK_ALIKES = ["toothbrush", "chopstick", "straw_(for_drinking)", "screwdriver", "lipstick", "knife", "playing_card"]
CARD_LIKE = ["identity_card", "business_card", "card", "credit_card", "postcard", "birthday_card", "passport", "ticket"]
KEEP = 150  # per photo: the places the model finds most interesting
PULL = 1000.0  # how strongly a vector is held near its original word
CLOSE_UP = 5.0  # a pen held up to a webcam looks like our close-up photos, so these count five times
FALSE_ALARMS = 0.05  # share of desk photos without the object that may still show it at a score of 0.50


def fetch(address: str, file: Path) -> Path:
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        urllib.request.urlretrieve(address, part)
        part.rename(file)
    return file


# ---------------------------------------------------------------- step 1: photos


def read_lvis(file: Path) -> tuple[np.ndarray, dict]:
    """Rows of (type, photo, left, top, width, height), and the lists of photos and types.

    The file unpacks to over 1 GB, most of it outlines that are not needed here. Reading it in pieces
    keeps the memory low enough for a laptop.
    """
    row = re.compile(rb'"bbox": \[([^\]]+)\], "category_id": (\d+), "image_id": (\d+)[,}]')
    rows, tail = [], b""
    with zipfile.ZipFile(file) as archive, archive.open(archive.namelist()[0]) as stream:
        while piece := stream.read(32 << 20):
            text, end = tail + piece, 0
            for match in row.finditer(text):
                rows.append((float(match[2]), float(match[3]), *(float(v) for v in match[1].split(b","))))
                end = match.end()
            lists = text.find(b'"images": [', end)
            if lists >= 0:
                return np.array(rows), json.loads(b"{" + text[lists:] + stream.read())
            tail = text[max(end, len(text) - 300) :]
    raise ValueError(f"No list of photos in {file}")


def choose_photos(rng: random.Random) -> list[dict]:
    """Photos with what is known about them: boxes per name, and names that are not (or not fully) labelled."""
    address = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"
    rows, table = read_lvis(fetch(address, ROOT / "data/lvis/lvis_v1_train.json.zip"))
    number = {c["name"]: c["id"] for c in table["categories"]}
    name_of = {number[w]: name for name, (_, words) in CAMPUS_LIST.items() for w in words.split(",") if w in number}
    images, boxes, look_alike = {i["id"]: i for i in table["images"]}, defaultdict(list), defaultdict(set)
    alike = {number[w] for w in LOOK_ALIKES if w in number}
    cards = {number[w] for w in CARD_LIKE if w in number}
    with_card = set(rows[np.isin(rows[:, 0], [*cards]), 1].astype(int).tolist())
    for kind, image, *box in rows[np.isin(rows[:, 0], [*name_of, *alike])].tolist():
        if kind in name_of:
            boxes[int(image)].append((name_of[kind], box))
        else:
            look_alike[kind].add(int(image))

    chosen: set[int] = set()
    for name in sorted(set(name_of.values())):
        ids = {i for i, n in name_of.items() if n == name}
        shows = sorted(i for i, found in boxes.items() if any(n == name for n, _ in found))
        without = sorted(i for i, image in images.items() if ids <= set(image["neg_category_ids"]))
        chosen |= set(rng.sample(shows, min(len(shows), 160 if name in ("pen", "marker", "pencil") else 45)))
        chosen |= set(rng.sample(without, min(len(without), 15)))
    for ids in look_alike.values():
        chosen |= set(rng.sample(sorted(ids), min(len(ids), 25)))

    coco = zipfile.ZipFile(
        fetch(
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip",
            ROOT / "data/coco2017labels.zip",
        )
    )
    names_in_zip, photos = set(coco.namelist()), []
    for i in sorted(chosen):
        image, known = images[i], defaultdict(list)
        width, height = image["width"], image["height"]
        for name, (x, y, w, h) in boxes[i]:
            known[name].append([x / width, y / height, (x + w) / width, (y + h) / height])
        file = f"coco/labels/train2017/{i:012d}.txt"
        for line in coco.read(file).decode().splitlines() if file in names_in_zip else []:
            kind, cx, cy, w, h = (float(v) for v in line.split()[:5])
            if COCO80[int(kind)] in CAMPUS_LIST:
                known[COCO80[int(kind)]].append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        absent = {name_of[c] for c in image["neg_category_ids"] if c in name_of} - set(known)
        partly = {name_of[c] for c in image["not_exhaustive_category_ids"] if c in name_of}
        unknown = {n for n in set(name_of.values()) if n not in known and n not in absent}
        unknown |= {"id card"} if i in with_card else set()
        address = image["coco_url"].replace(
            "http://images.cocodataset.org", "https://s3.amazonaws.com/images.cocodataset.org"
        )
        photos.append(dict(file=f"coco/{i:012d}.jpg", address=address, boxes=known, unknown=sorted(unknown | partly)))
    return photos + pen_photos() + card_photos(rng)


def pen_photos() -> list[dict]:
    """Close-up photos of pens and markers.

    The pens come from the TEST part of Open Images; our own test uses its validation part. Open Images calls
    markers "pen" too, so they were sorted by eye. More markers come from Wikimedia Commons.
    """
    file = fetch(
        "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
        ROOT / "data/openimages/test-annotations-bbox.csv",
    )
    by_eye = json.loads(SORTED.read_text(encoding="utf-8"))
    markers, unclear = ({tuple(x) for x in by_eye["open_images"][k]} for k in ("marker", "unclear"))
    pens = defaultdict(list)
    with open(file, encoding="utf-8") as rows:
        for row in csv.DictReader(rows):
            if row["LabelName"] == "/m/0k1tl":
                box = [float(row[k]) for k in ("XMin", "YMin", "XMax", "YMax")]
                pens[row["ImageID"]].append((box, row["IsGroupOf"] == "1"))  # a group is one box around a heap
    others, photos = set(CAMPUS_LIST) - {"pen", "marker"}, []  # nothing is known about other objects here
    for i, found in pens.items():
        boxes, left_out = defaultdict(list), False
        for number, (box, group) in enumerate(found):
            if group or (i, number) in unclear:
                left_out = True
            else:
                boxes["marker" if (i, number) in markers else "pen"].append(box)
        unknown = others | ({"pen", "marker"} if left_out else set())
        address = f"https://open-images-dataset.s3.amazonaws.com/test/{i}.jpg"
        photos.append(dict(file=f"pens/{i}.jpg", address=address, boxes=boxes, unknown=sorted(unknown)))
    for photo in by_eye["commons"]:
        file = f"commons/{photo['file']}"
        # The boxes show the clearest objects, not all of them. So nothing is learned from the rest of the photo.
        photos.append(dict(file=file, address=photo["url"], boxes=photo["boxes"], unknown=sorted(CAMPUS_LIST)))
    return photos


def card_photos(rng: random.Random, how_many: int = 500) -> list[dict]:
    """ID cards in desk photos, from the data set made for the 81st object (training/photos.py)."""
    archive, photos = zipfile.ZipFile(ROOT / "data" / "id_card_dataset.zip"), []
    labels = sorted(n for n in archive.namelist() if n.startswith("labels/train/") and archive.getinfo(n).file_size)
    folder = DATA / "photos" / "cards"
    folder.mkdir(parents=True, exist_ok=True)
    for name in rng.sample(labels, how_many):
        rows = [[float(v) for v in line.split()] for line in archive.read(name).decode().splitlines()]
        cards = [[x - w / 2, y - h / 2, x + w / 2, y + h / 2] for _, x, y, w, h in rows]
        file = Path(name).stem + ".jpg"
        (folder / file).write_bytes(archive.read(f"images/train/{file}"))
        unknown = sorted(set(CAMPUS_LIST) - {"id card"})
        photos.append(dict(file=f"cards/{file}", address=None, boxes={"id card": cards}, unknown=unknown))
    return photos


def download(photo: dict) -> None:
    file = DATA / "photos" / photo["file"]
    if file.exists() or not photo["address"]:
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(photo["address"], headers={"User-Agent": "campus-words/1.0 (student project)"})
    for wait in (5, 15, 30, 0):  # Wikimedia Commons asks us to slow down when many photos are fetched
        try:
            data = urllib.request.urlopen(request, timeout=60).read()
            break
        except urllib.error.HTTPError as problem:
            if problem.code != 429 or not wait:
                raise
            time.sleep(wait)
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    scale = min(1.0, 960 / max(picture.shape[:2]))
    cv2.imwrite(str(file), cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))


# ---------------------------------------------------------------- step 2: learn


def frozen_model():
    """YOLOE without its last step. For the most interesting places it returns the box and the 512 numbers.

    Also returns the word vectors we start from. A name's score at a place is
        sigmoid(vector . numbers + offset)
    where the offset is a fixed part of the model.
    """
    import torch
    from openvino import Model
    from openvino import opset13 as ops
    from ultralytics import YOLOE

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    os.chdir(WEIGHTS)  # Ultralytics looks for its files, and saves them, in the current folder
    model = YOLOE("yoloe-11s-seg.pt")
    start = model.get_text_pe([word for word, _ in CAMPUS_LIST.values()])[0].float().numpy()
    look = model.get_text_pe(["toothbrush", "knife", "card", "box", "tool"])[0].float().numpy()
    offsets = [float(part.bias) for part in model.model.model[-1].cv4]
    # With 512 made-up words, each pointing along one axis, the scores ARE the 512 numbers.
    model.set_classes([f"axis {i}" for i in range(512)], torch.eye(512)[None])
    exported = Path(model.export(format="openvino", imgsz=640, dynamic=True, quantize=16, verbose=False))
    graph = openvino_core().read_model(next(exported.glob("*.xml")))
    boxes, scores = graph.output(0).get_node().input_value(0).get_node().input_values()[:2]
    levels = scores.get_node().input_value(0).get_node().input_values()  # before the sigmoid: fine, middle, coarse
    assert len(levels) == len(offsets), "The model is built differently from what this script expects."
    numbers = [ops.subtract(level, np.float32(b)) for level, b in zip(levels, offsets)]
    words = ops.constant(np.concatenate([start, look])[None])
    interest = [ops.add(ops.matmul(words, n, False, False), np.float32(b)) for n, b in zip(numbers, offsets)]
    zeros = [ops.multiply(ops.reduce_max(s, 1), np.float32(0)) for s in interest]
    shift = [ops.add(z, np.float32(b)) for z, b in zip(zeros, offsets)]
    places = ops.topk(ops.reduce_max(ops.concat(interest, 2), 1), np.int64(KEEP), 1, "max", "value").output(1)
    outputs = [
        ops.gather(boxes, ops.squeeze(places, 0), 2),
        ops.gather(ops.concat(numbers, 2), ops.squeeze(places, 0), 2),
        ops.gather(ops.concat(shift, 1), ops.squeeze(places, 0), 1),
    ]
    return Model(outputs, graph.get_parameters()), start


def look_at(photos: list[dict], model) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(boxes as shares of the photo, 512 numbers, offset) of the interesting places in every photo."""
    requests, seen = {}, []
    for photo in photos:
        picture = cv2.imread(str(DATA / "photos" / photo["file"]))
        height, width = picture.shape[:2]
        shape = input_shape_for(width, height)
        if shape not in requests:
            sized = model.clone()
            sized.reshape([1, 3, *shape])
            requests[shape] = openvino_core().compile_model(sized, "GPU").create_infer_request()
        tensor, scale, (left, top) = letterbox(picture, shape)
        requests[shape].infer({0: tensor})
        (cx, cy, w, h), numbers, offset = (o.data[0] for o in requests[shape].output_tensors)
        box = np.stack([cx - w / 2 - left, cy - h / 2 - top, cx + w / 2 - left, cy + h / 2 - top], 1) / scale
        seen.append((box / [width, height, width, height], numbers.T.astype(np.float16), offset.astype(np.float32)))
    return seen


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shared area over total area, for every pair of boxes."""
    corner, end = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(end - corner, 0, None).prod(axis=2)
    return shared / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - shared + 1e-9)


def goals(photo: dict, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every place and name: the score it should get, and whether that is known at all."""
    names = list(CAMPUS_LIST)
    wanted, known = np.zeros((len(boxes), len(names)), np.float32), np.ones((len(boxes), len(names)), bool)
    fits = np.zeros((len(boxes), len(names)), np.float32)
    for column, name in enumerate(names):
        real = np.array(photo["boxes"].get(name, []), np.float32).reshape(-1, 4)
        if len(real):
            fits[:, column] = overlap(boxes, real).max(axis=1)
        good = fits[:, column] >= 0.6
        wanted[good, column] = fits[good, column]
        known[:, column] = good if name in photo["unknown"] else good | (fits[:, column] < 0.4)
    # An ID card is not a book: where one thing is, all other names are wrong. Without this rule the
    # photos of ID cards say nothing about "book", and "book" wins.
    taken = fits.max(axis=1) >= 0.6
    known[taken] |= wanted[taken] == 0
    return wanted, known


def learn(places: list, photos: list[dict], start: np.ndarray, pull: float, rounds: int = 30) -> np.ndarray:
    """Move the word vectors until the scores fit the photos.

    `pull` holds every vector near its original word. A name with many examples can still move far, a name
    with few examples hardly moves. So rare objects are not spoilt by a handful of photos.
    """
    import torch

    numbers, offset, wanted, weight = [], [], [], []
    for photo, (boxes, seen, shift) in zip(photos, places):
        goal, known = goals(photo, boxes)
        # A place that no word comes near teaches nothing; leaving it out makes this several times faster.
        weighed = known * np.float32(CLOSE_UP if photo["file"].startswith(("pens/", "commons/")) else 1)
        useful = goal.any(axis=1) | ((seen.astype(np.float32) @ start.T).max(axis=1) + shift > -5)
        for collected, part in ((numbers, seen), (offset, shift), (wanted, goal), (weight, weighed)):
            collected.append(part[useful].astype(np.float32) if part is seen else part[useful])
    numbers, offset, wanted, weight = (torch.from_numpy(np.concatenate(x)) for x in (numbers, offset, wanted, weight))
    first = torch.from_numpy(start)
    vectors = first.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([vectors], lr=0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, rounds)
    dice = torch.Generator().manual_seed(7)
    for _ in range(rounds):
        parts = torch.randperm(len(numbers), generator=dice).split(16384)
        for part in parts:
            score = numbers[part] @ vectors.T + offset[part, None]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(score, wanted[part], reduction="none")
            loss = (loss * weight[part]).sum() * len(parts) + pull * (vectors - first).pow(2).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
    return vectors.detach().numpy()


def answers(places: list, photos: list[dict], vectors: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Per name: how sure each claim was, whether it was right, and how many objects there really were."""
    collected = {name: ([], [], [0]) for name in CAMPUS_LIST}
    for photo, (boxes, numbers, offset) in zip(photos, places):
        scores = numbers.astype(np.float32) @ vectors.T + offset[:, None]
        for column, name in enumerate(CAMPUS_LIST):
            if name in photo["unknown"]:
                continue
            real = np.array(photo["boxes"].get(name, []), np.float32).reshape(-1, 4)
            collected[name][2][0] += len(real)
            sure = np.flatnonzero(scores[:, column] > -4)
            if not len(sure):
                continue
            box, score = boxes[sure], scores[sure, column]
            corner_size = np.concatenate([box[:, :2], box[:, 2:] - box[:, :2]], 1) * 1000
            kept = cv2.dnn.NMSBoxes(corner_size.tolist(), (score + 10).tolist(), 0.0, 0.7)
            free = set(range(len(real)))
            for i in np.array(kept).flatten().astype(int):  # surest first
                fit = overlap(box[i : i + 1], real)[0] if len(real) else np.zeros(0)
                match = max((j for j in free if fit[j] >= 0.5), key=lambda j: fit[j], default=None)
                if match is not None:
                    free.discard(match)
                elif len(real) and fit.max() >= 0.3:
                    continue  # a second or a loose box around a real object: neither right nor wrong
                collected[name][0].append(score[i])
                collected[name][1].append(match is not None)
    return {n: (np.array(s), np.array(r, bool), c[0]) for n, (s, r, c) in collected.items()}


def best_limit(sure: np.ndarray, right: np.ndarray, objects: int) -> tuple[float, float]:
    """The limit with the best balance (F1) between objects missed and false alarms, and that balance."""
    if not right.any() or not objects:
        return 0.0, 0.0
    order = np.argsort(-sure)
    hits = np.cumsum(right[order])
    balance = 2 * hits / (np.arange(1, len(order) + 1) + objects)
    return float(sure[order][balance.argmax()]), float(balance.max())


def quiet_limits(places: list, photos: list[dict], vectors: np.ndarray, share: float = FALSE_ALARMS) -> np.ndarray:
    """Per name: the score that only this share of the desk photos WITHOUT the object goes above."""
    tops: list[list[float]] = [[] for _ in CAMPUS_LIST]
    for photo, (_, numbers, offset) in zip(photos, places):
        if photo["file"].startswith("coco/"):
            best = (numbers.astype(np.float32) @ vectors.T + offset[:, None]).max(axis=0)
            for column, name in enumerate(CAMPUS_LIST):
                if name not in photo["boxes"]:
                    tops[column].append(best[column])
    return np.array([np.quantile(top, 1 - share) for top in tops], np.float32)


def learn_and_check() -> None:
    import torch

    torch.set_num_threads(4)  # leaves room for other programs and keeps a laptop cool
    photos = json.loads((DATA / "photos.json").read_text())
    model, start = frozen_model()
    places = look_at(photos, model)
    # Learn on two thirds of the photos and compare on the last third, which the new vectors have never seen.
    third = np.random.default_rng(7).permutation(len(photos)) % 3
    train, check = np.flatnonzero(third != 0), np.flatnonzero(third == 0)
    check_places, check_photos = [places[i] for i in check], [photos[i] for i in check]
    tried = learn([places[i] for i in train], [photos[i] for i in train], start, PULL)
    plain, learned = (answers(check_places, check_photos, v) for v in (start, tried))
    print(f"{'name':18}{'objects':>8}{'word':>7}{'learned':>9}   (1.00 = finds everything, no false alarm)")
    for name in CAMPUS_LIST:
        was, now = best_limit(*plain[name])[1], best_limit(*learned[name])[1]
        print(f"{name:18}{plain[name][2]:>8}{was:>7.2f}{now:>9.2f}")
    final = learn(places, photos, start, PULL)
    # Lower the scores of names that raise false alarms, so that 0.50 means the same for all of them and one slider
    # is enough. Scores are never raised: a raised weak name would only take objects away from the right one.
    shifts = np.clip(-quiet_limits(places, photos, final), -4, 0)
    np.savez_compressed(RESULT, names=np.array(list(CAMPUS_LIST)), vectors=final, shifts=shifts.astype(np.float32))
    print("Saved", RESULT)


if __name__ == "__main__":
    if sys.argv[1:] == ["learn"]:
        learn_and_check()
    if sys.argv[1:] == ["photos"]:
        selection = choose_photos(random.Random(7))
        with ThreadPoolExecutor(24) as pool:
            list(pool.map(download, selection))
        (DATA / "photos.json").write_text(json.dumps(selection))
        amount = defaultdict(int)
        for p in selection:
            for n, b in p["boxes"].items():
                amount[n] += len(b)
        print(len(selection), "photos;", ", ".join(f"{n} {a}" for n, a in sorted(amount.items(), key=lambda x: -x[1])))
