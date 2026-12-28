"""Pictures that travel through the page itself, for networks that block direct video."""

from base64 import b64encode
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

from vision.page_video import to_picture, to_text


def packed(size, kind="JPEG"):
    file = BytesIO()
    Image.new("L", size).save(file, kind)
    return b64encode(file.getvalue()).decode()


def test_a_picture_arrives_as_it_was_sent():
    picture = np.zeros((360, 640, 3), np.uint8)
    cv2.rectangle(picture, (100, 80), (400, 300), (30, 160, 250), -1)  # one colour, to notice swapped channels
    arrived = to_picture(to_text(picture))
    assert arrived.shape == picture.shape
    assert np.abs(arrived[200, 200].astype(int) - picture[200, 200]).max() < 12


@pytest.mark.parametrize("text", [None, 7, "", "not a picture", b64encode(b"\xff\xd8 broken").decode()])
def test_anything_that_is_not_a_picture_is_ignored(text):
    assert to_picture(text) is None


# A small file can unpack to gigabytes, and all visitors share one small server.
@pytest.mark.parametrize("size", [(3000, 3000), (20_000, 100), (100, 20_000), (640, 2)])
def test_a_picture_of_an_unusual_size_is_refused(size):
    assert to_picture(packed(size)) is None


@pytest.mark.parametrize("kind", ["PNG", "GIF", "ICO"])
def test_only_the_kind_of_file_that_our_page_sends_is_opened(kind):
    assert to_picture(packed((256, 256), kind)) is None


def test_a_very_long_text_is_not_even_unpacked(monkeypatch):
    monkeypatch.setattr("vision.page_video.b64decode", lambda text: pytest.fail("unpacked"))
    assert to_picture("A" * 5_000_000) is None
