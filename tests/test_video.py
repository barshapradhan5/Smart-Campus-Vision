"""An uploaded video must never stay behind on the disk."""

import asyncio
import copy
import tempfile

import cv2
import numpy as np
import pytest
from aiortc import RTCPeerConnection
from aiortc.codecs import CODECS, vpx

from vision.video import allow_sharp_video, open_upload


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


def answer_to_a_browser() -> str:
    """What the app replies when a browser wants to start the video."""

    async def call():
        browser, app = RTCPeerConnection(), RTCPeerConnection()
        browser.addTransceiver("video")
        await browser.setLocalDescription(await browser.createOffer())
        await app.setRemoteDescription(browser.localDescription)
        await app.setLocalDescription(await app.createAnswer())
        reply = app.localDescription.sdp
        await browser.close()
        await app.close()
        return reply

    return asyncio.run(call())


def test_the_browser_is_told_that_it_may_send_sharp_pictures(monkeypatch):
    monkeypatch.setitem(CODECS, "video", copy.deepcopy(CODECS["video"]))  # undo everything afterwards
    monkeypatch.setattr(vpx, "DEFAULT_BITRATE", vpx.DEFAULT_BITRATE)
    monkeypatch.setattr(vpx, "MAX_BITRATE", vpx.MAX_BITRATE)
    assert "x-google-start-bitrate" not in answer_to_a_browser()
    allow_sharp_video(4000)
    assert "x-google-start-bitrate=4000" in answer_to_a_browser()
    assert vpx.clamp_bitrate(None) == 4_000_000  # and the app answers with sharp pictures from the first moment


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
