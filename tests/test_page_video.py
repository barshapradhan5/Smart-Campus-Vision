"""Pictures that travel through the page itself, for networks that block direct video."""

from base64 import b64encode
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

from vision.page_video import to_picture, to_text


def test_a_picture_arrives_as_it_was_sent():
    picture = np.zeros((360, 640, 3), np.uint8)
    cv2.rectangle(picture, (100, 80), (400, 300), (30, 160, 250), -1)  # one colour, to notice swapped channels
    arrived = to_picture(to_text(picture))
    assert arrived.shape == picture.shape
    assert np.abs(arrived[200, 200].astype(int) - picture[200, 200]).max() < 12


@pytest.mark.parametrize("text", [None, "", "not a picture", b64encode(b"\xff\xd8 broken").decode()])
def test_anything_that_is_not_a_picture_is_ignored(text):
    assert to_picture(text) is None


def test_a_picture_that_would_fill_the_memory_is_refused():
    """A file of a few kilobytes can unpack to gigabytes, and all visitors share one small server."""
    file = BytesIO()
    Image.new("L", (9000, 9000)).save(file, "PNG")
    assert len(file.getvalue()) < 200_000
    assert to_picture(b64encode(file.getvalue()).decode()) is None
