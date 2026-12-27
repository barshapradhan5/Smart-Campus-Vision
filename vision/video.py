"""Video on its way in and out: the quality of the live picture, and uploaded clips."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
from aiortc.codecs import CODECS, vpx


def allow_sharp_video(kilobits: int) -> None:
    """Let the browser and the app send each other sharp pictures from the first second.

    A video call starts with very little data, in case the network is slow. With both ends on one laptop that
    is needless: the browser shrank the camera picture to 640 x 360, and both directions looked blocky.
    """
    vpx.DEFAULT_BITRATE = vpx.MAX_BITRATE = kilobits * 1000  # from the app to the browser
    for codec in CODECS["video"]:
        if codec.mimeType == "video/VP8":  # from the browser to the app; Chrome and Edge follow these three
            codec.parameters["x-google-start-bitrate"] = kilobits
            codec.parameters["x-google-min-bitrate"] = kilobits // 2
            codec.parameters["x-google-max-bitrate"] = kilobits * 2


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
