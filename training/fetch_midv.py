"""Downloads the mock ID cards of MIDV-2020, and only those: about 2.7 GB out of 118 GB.

    python training/fetch_midv.py data/midv
    python training/photos.py data/midv

MIDV-2020: ftp://smartengines.com/midv-2020/ (CC BY-SA 2.5). Every document is a mock-up and every
face is computer-generated. Needs `curl`, which Windows 10 and later, macOS and Linux already have.

The server offers no encrypted connection. What arrives is only ever opened as pictures and text, never run.
"""

import io
import re
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SOURCE = "ftp://smartengines.com/midv-2020/dataset/"
# Where each card design sits inside the two big archives, in megabytes. Passports are skipped.
PHOTOS = dict(svk_id=(350, 800), fin_id=(1040, 1600), alb_id=(1940, 2402), esp_id=(2740, 3204), est_id=(3540, 4002.4))
TEMPLATES = dict(svk_id=(138, 170), fin_id=(198, 258), alb_id=(392, 582), esp_id=(628, 692), est_id=(834, 863.29))


def read_part(archive: str, start: int, end: int) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        part = Path(folder) / "part"
        subprocess.run(["curl", "-s", "--retry", "3", "-r", f"{start}-{end}", SOURCE + archive, "-o", part], check=True)
        return part.read_bytes()


def fetch_notes(archive: str, size: int, folder: Path) -> None:
    """The first megabytes hold the positions of every card."""
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(read_part(archive, 0, size)), mode="r|", ignore_zeros=True) as tar:
        try:
            for entry in tar:
                if entry.isfile() and entry.name.startswith("annotations/") and entry.name.endswith(".json"):
                    (folder / Path(entry.name).name).write_bytes(tar.extractfile(entry).read())
        except tarfile.ReadError:
            pass  # we asked for only the beginning, so the archive ends early


def fetch_design(archive: str, design: str, megabytes: tuple[float, float], folder: Path, longest: int) -> str:
    """Save every picture of one card design, reduced to `longest` pixels, plus the factor used."""
    folder.mkdir(parents=True, exist_ok=True)
    data = read_part(archive, int(megabytes[0] * 1e6), int(megabytes[1] * 1e6))
    count = 0
    for match in re.finditer(rb"images/" + design.encode() + rb"/(\d\d)\.jpg\x00", data):
        header = match.start()
        if data[header + 257 : header + 262] != b"ustar":
            continue
        size = int(data[header + 124 : header + 135].strip(b"\x00 "), 8)
        jpeg = data[header + 512 : header + 512 + size]
        if len(jpeg) < size:
            continue
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        scale = min(1.0, longest / max(picture.shape[:2]))
        small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else picture
        name = match.group(1).decode()
        cv2.imwrite(str(folder / f"{name}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (folder / f"{name}.scale").write_text(str(scale))
        count += 1
    return f"{folder.parent.name}/{design}: {count} pictures"


def main(target: Path, only: set[str] | None = None) -> None:
    fetch_notes("photo.tar", 1_400_000, target / "ann_photo" / "annotations")
    fetch_notes("templates.tar", 6_000_000, target / "ann_tpl" / "annotations")
    jobs = [("templates.tar", d, mb, target / "templates" / d, 800) for d, mb in TEMPLATES.items()]
    jobs += [("photo.tar", d, mb, target / "photos" / d, 1280) for d, mb in PHOTOS.items()]
    jobs = [j for j in jobs if only is None or f"{j[3].parent.name}/{j[1]}" in only]
    with ThreadPoolExecutor(3) as pool:
        for line in pool.map(lambda job: fetch_design(*job), jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), set(sys.argv[2:]) or None)
