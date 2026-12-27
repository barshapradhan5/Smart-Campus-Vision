"""Reads an uploaded video without leaving a copy on the disk."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2


@contextmanager
def open_upload(content: bytes) -> Iterator[cv2.VideoCapture]:
    """OpenCV reads videos only from a file. We write one and delete it, whatever happens in between."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.mp4"
        path.write_bytes(content)
        reader = cv2.VideoCapture(str(path))
        try:
            yield reader
        finally:
            reader.release()  # Windows cannot delete a file that is still open
