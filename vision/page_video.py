"""Live video as single pictures through the page itself, for networks that block direct video.

Direct video (WebRTC) is smoother, but many offices and some mobile networks let none of it through. Then the browser
sends one small picture after another over the connection the page already has, and gets each back with its boxes.
"""

from __future__ import annotations

import io
from base64 import b64decode, b64encode
from pathlib import Path

import cv2
import numpy as np
import streamlit.components.v1 as components
from PIL import Image

LONGEST_SIDE = 1280  # pixels; our page sends 640
LONGEST_TEXT = 1_000_000  # characters; our page sends about 50,000

# Returns {"number": ..., "picture": ...}, a new one up to ten times per second, and shows the picture in `answer`.
page_camera = components.declare_component("page_camera", path=str(Path(__file__).with_name("page_camera")))


def to_text(picture: np.ndarray) -> str:
    return b64encode(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()


def to_picture(text: str | None) -> np.ndarray | None:
    """The picture a browser sent, or None if it is anything else than our page would send.

    A small file can unpack to gigabytes, and all visitors share one small server. So the size is checked first.
    """
    if not isinstance(text, str) or len(text) > LONGEST_TEXT:
        return None
    try:
        image = Image.open(io.BytesIO(b64decode(text)), formats=["JPEG"])
        if min(image.size) < 32 or max(image.size) > LONGEST_SIDE:
            return None
        return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (ValueError, OSError, Image.DecompressionBombError):
        return None
