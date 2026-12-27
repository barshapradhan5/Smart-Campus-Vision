"""An uploaded video must never stay behind on the disk."""

import tempfile

import cv2
import numpy as np
import pytest

from vision.video import open_upload


class ClickedElsewhere(BaseException):
    """Streamlit interrupts a running page with an exception like this one."""


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for shade in range(5):
        writer.write(np.full((240, 320, 3), shade * 40, np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture
def temporary_files(tmp_path, monkeypatch):
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def test_an_uploaded_video_can_be_read_and_is_deleted_afterwards(clip, temporary_files):
    with open_upload(clip) as reader:
        assert reader.read()[1].shape == (240, 320, 3)
        assert any(temporary_files.rglob("*.mp4"))
    assert not list(temporary_files.iterdir())


def test_the_video_is_deleted_even_if_the_user_clicks_something_else_halfway(clip, temporary_files):
    with pytest.raises(ClickedElsewhere), open_upload(clip) as reader:
        reader.read()
        raise ClickedElsewhere
    assert not list(temporary_files.iterdir())
