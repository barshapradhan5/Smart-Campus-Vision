"""An Android phone as the camera: its pictures arrive over the USB cable, and only its own pictures are taken."""

import http.client
import socket
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

import vision.phone as phone
from vision.phone import PhoneCamera, connect


@pytest.fixture
def camera():
    camera = PhoneCamera(port=0)  # 0: any free port
    camera.wanted = True
    yield camera
    camera.close()


def jpeg(brightness=200, width=320, height=180):
    return cv2.imencode(".jpg", np.full((height, width, 3), brightness, np.uint8))[1].tobytes()


def send(camera, data, key=None, address="/picture"):
    connection = http.client.HTTPConnection("127.0.0.1", camera.port, timeout=5)
    connection.request("POST", f"{address}?key={camera.key if key is None else key}", data)
    answer = connection.getresponse()
    return answer.status, answer.read().decode()


def test_the_newest_picture_of_the_phone_is_available(camera):
    assert camera.newest() is None
    assert send(camera, jpeg(50))[0] == 200
    assert send(camera, jpeg(200))[0] == 200
    picture = camera.newest()
    assert picture.shape == (180, 320, 3) and abs(int(picture.mean()) - 200) < 3
    assert camera.received == 2


def test_an_old_picture_is_not_shown_as_live(camera, monkeypatch):
    send(camera, jpeg())
    monkeypatch.setattr(phone, "TOO_OLD", 0.0)
    assert camera.newest() is None  # the cable was pulled out, for example


def test_pictures_without_the_right_key_are_refused(camera):
    assert send(camera, jpeg(), key="guessed")[0] == 403
    assert send(camera, jpeg(), address="/anything")[0] == 404
    assert camera.newest() is None


def test_broken_and_huge_uploads_are_refused(camera):
    assert send(camera, b"this is not a picture")[0] == 400
    assert send(camera, b"x" * (phone.LARGEST + 1))[0] == 413
    assert camera.newest() is None


def test_the_phone_is_told_when_nobody_needs_its_pictures(camera):
    assert send(camera, jpeg())[1] == "more"
    camera.wanted = False
    assert send(camera, jpeg())[1] == "pause"


def test_the_page_for_the_phone_needs_the_key_too(camera):
    def get(path):
        connection = http.client.HTTPConnection("127.0.0.1", camera.port, timeout=5)
        connection.request("GET", path)
        answer = connection.getresponse()
        return answer.status, answer.read().decode()

    assert get("/")[0] == 403
    status, page = get(f"/?key={camera.key}")
    assert status == 200 and "getUserMedia" in page


def test_only_this_laptop_can_reach_the_server(camera):
    assert camera.server.server_address[0] == "127.0.0.1"


class FakeTool:
    """Answers like Google's adb and remembers what it was asked."""

    def __init__(self, devices, chrome=True):
        self.devices, self.chrome, self.calls = devices, chrome, []

    def __call__(self, *arguments):
        self.calls.append(" ".join(arguments))
        text = ""
        if arguments == ("devices",):
            text = "List of devices attached\n" + "".join(f"{n}\t{state}\n" for n, state in self.devices)
        if "com.android.chrome" in arguments and not self.chrome:
            text = "Error: Activity not started, unable to resolve Intent"
        return subprocess.CompletedProcess(arguments, 0, text, "")


@pytest.mark.parametrize(
    ("devices", "state"),
    [([], "no phone"), ([("A1", "unauthorized")], "not allowed"), ([("A1", "offline")], "no phone")],
)
def test_what_is_missing_is_reported(camera, monkeypatch, devices, state):
    tool = FakeTool(devices)
    monkeypatch.setattr(phone, "adb", tool)
    monkeypatch.setattr(phone, "tool", lambda: "adb")
    assert connect(camera) == state
    assert not any("reverse" in call for call in tool.calls)


def test_a_ready_phone_gets_the_page_through_the_cable(camera, monkeypatch):
    tool = FakeTool([("A1", "device")])
    monkeypatch.setattr(phone, "adb", tool)
    monkeypatch.setattr(phone, "tool", lambda: "adb")
    assert connect(camera) == "ready"
    assert f"-s A1 reverse tcp:{camera.port} tcp:{camera.port}" in tool.calls
    opened = [call for call in tool.calls if "android.intent.action.VIEW" in call]
    assert len(opened) == 1 and f"http://localhost:{camera.port}/?key={camera.key}" in opened[0]


def test_without_chrome_the_phones_own_browser_is_used(camera, monkeypatch):
    tool = FakeTool([("A1", "device")], chrome=False)
    monkeypatch.setattr(phone, "adb", tool)
    monkeypatch.setattr(phone, "tool", lambda: "adb")
    assert connect(camera) == "ready"
    assert "com.android.chrome" not in tool.calls[-1] and "android.intent.action.VIEW" in tool.calls[-1]


def test_an_emulator_or_second_device_that_is_not_ready_does_not_block_the_phone(camera, monkeypatch):
    tool = FakeTool([("old", "offline"), ("A1", "device")])
    monkeypatch.setattr(phone, "adb", tool)
    monkeypatch.setattr(phone, "tool", lambda: "adb")
    assert connect(camera) == "ready" and any(call.startswith("-s A1 reverse") for call in tool.calls)


def test_a_missing_tool_is_reported(camera, monkeypatch):
    monkeypatch.setattr(phone, "tool", lambda: None)
    assert connect(camera) == "no tool"


def test_the_page_is_opened_once_per_connection_not_every_few_seconds(camera, monkeypatch):
    tool = FakeTool([("A1", "device")])
    monkeypatch.setattr(phone, "adb", tool)
    monkeypatch.setattr(phone, "tool", lambda: "adb")
    opened = lambda: sum("android.intent.action.VIEW" in call for call in tool.calls)  # noqa: E731
    assert [connect(camera), connect(camera)] == ["ready", "ready"] and opened() == 1
    tool.devices = []  # the cable is pulled out...
    assert connect(camera) == "no phone"
    tool.devices = [("A1", "device")]  # ...and plugged in again
    assert connect(camera) == "ready" and opened() == 2


def test_nothing_is_kept_while_the_dashboard_does_not_use_the_phone(camera):
    camera.wanted = False
    send(camera, jpeg())
    assert camera.in_touch and camera.newest() is None


def test_the_address_can_be_typed_on_a_phone(camera):
    assert camera.address == f"localhost:{camera.port}/?key={camera.key}"
    assert len(camera.key) == 8 and camera.key == camera.key.lower() and camera.key.isalnum()
    assert PhoneCamera(port=0).key != camera.key


@pytest.mark.parametrize("length", ["-1", "many", ""])
def test_a_request_with_an_impossible_length_is_answered_at_once(camera, length):
    with socket.create_connection(("127.0.0.1", camera.port), timeout=3) as line:
        line.sendall(f"POST /picture?key={camera.key} HTTP/1.1\r\nHost: x\r\nContent-Length: {length}\r\n\r\n".encode())
        assert line.recv(200).startswith(b"HTTP/1.1 400")


def cameras_offered(monkeypatch, visitor):
    """The camera choices the dashboard shows to somebody with this network address."""
    import streamlit_webrtc
    from streamlit.runtime.context import ContextProxy
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(streamlit_webrtc, "webrtc_streamer", lambda **settings: None)
    monkeypatch.setattr(ContextProxy, "ip_address", property(lambda _: visitor))
    monkeypatch.setattr("vision.video.allow_sharp_video", lambda kilobits: None)  # would last beyond this test
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
    assert not page.exception
    return [option for choice in page.radio if choice.label == "Camera" for option in choice.options]


def test_the_phone_is_offered_only_to_the_person_at_this_laptop(monkeypatch):
    """Others in the same Wi-Fi can open the dashboard. They use their own webcam and must never see our phone."""
    assert cameras_offered(monkeypatch, None) == ["Webcam", "Android phone"]  # None: opened as "localhost"
    assert cameras_offered(monkeypatch, "10.1.7.99") == []


def test_the_start_file_keeps_the_dashboard_on_this_laptop():
    start = (Path(__file__).resolve().parents[1] / "run.bat").read_text(encoding="utf-8")
    assert "--server.address localhost" in start
