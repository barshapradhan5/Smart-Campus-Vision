"""Chooses the public photos used to test and to compress the models. Run once; the lists are saved here.

Test photos come from COCO's validation set, which none of these models was trained on.
Calibration photos (for the 8-bit versions) and backgrounds come from the training set, so the test stays fair.
Labels: COCO 2017, CC BY 4.0, https://cocodataset.org
"""

import io
import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vision.detectors import COCO80  # noqa: E402

LABELS = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
DESK = {
    COCO80.index(n) for n in "backpack,handbag,bottle,cup,chair,tv,laptop,mouse,keyboard,cell phone,book".split(",")
}


def pick(archive: zipfile.ZipFile, part: str, how_many: int, skip: int = 0) -> dict[str, list]:
    """Photos that show at least two kinds of desk objects."""
    chosen = {}
    for name in archive.namelist():
        if f"/{part}/" not in name or not name.endswith(".txt"):
            continue
        rows = [line.split() for line in archive.read(name).decode().splitlines()]
        objects = [[int(r[0]), *(round(float(v), 5) for v in r[1:5])] for r in rows if len(r) >= 5]
        if len({o[0] for o in objects} & DESK) >= 2:
            chosen[Path(name).stem] = objects
    names = sorted(chosen)
    random.Random(7).shuffle(names)
    return {n: chosen[n] for n in names[skip : skip + how_many]}


if __name__ == "__main__":
    archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(LABELS).read()))
    (HERE / "test_photos.json").write_text(json.dumps(pick(archive, "val2017", 300)))
    (HERE / "calibration_photos.json").write_text(json.dumps(sorted(pick(archive, "train2017", 300))))
    # Ordinary desk photos that ID cards are pasted into (training/photos.py).
    backgrounds = sorted(pick(archive, "train2017", 1000, skip=300))
    (HERE / "background_photos.json").write_text(json.dumps(backgrounds))
    print("Lists saved.")
