"""Opens the real app in Chrome with a simulated webcam and uses it like a person would.

    python -m pytest tests/test_browser.py -m browser

Needs Google Chrome, requirements-dev.txt and the converted models. Skipped otherwise.
"""

import os
import re
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import pytest

from vision.settings import load_settings

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.browser
sync_api = pytest.importorskip("playwright.sync_api")
ultralytics = pytest.importorskip("ultralytics")
PHOTO = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"  # four people and a bus


@pytest.fixture(scope="module")
def webcam(tmp_path_factory):
    """A looping video for Chrome to use as its camera: the photo, moving slowly sideways."""
    picture = cv2.imread(str(PHOTO))
    height, width = picture.shape[:2]
    band = round(width * 9 / 16)
    wide = cv2.resize(picture[(height - band) // 2 :][:band], (1340, 754))
    path = tmp_path_factory.mktemp("camera") / "camera.mjpeg"
    with open(path, "wb") as file:
        for i in range(90):
            shift = int(30 * abs(45 - i) / 45)
            file.write(cv2.imencode(".jpg", wide[10:730, shift : shift + 1280])[1].tobytes())
    return path


class PretendCable:
    """Takes the place of Google's USB tool: a small program that reports the phones we want and logs its orders."""

    def __init__(self, folder):
        self.phones, self.log = folder / "phones.txt", folder / "log.txt"
        self.phones.write_text("")
        self.log.write_text("")
        script = folder / "adb.py"
        script.write_text(
            "import pathlib, sys\n"
            f"open({str(self.log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
            f"print('List of devices attached\\n' + pathlib.Path({str(self.phones)!r}).read_text())\n"
        )
        windows = sys.platform == "win32"
        self.tool = folder / ("adb.bat" if windows else "adb")
        start = (
            f'@"{sys.executable}" "{script}" %*\n'
            if windows
            else f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n'
        )
        self.tool.write_text(start)
        self.tool.chmod(0o755)

    def opened_page(self):
        found = re.findall(r"http://localhost:\d+/\?key=[\w-]+", self.log.read_text())
        return found[-1] if found else None


@pytest.fixture(scope="module")
def cable(tmp_path_factory):
    return PretendCable(tmp_path_factory.mktemp("cable"))


@contextmanager
def serve(script, **settings):
    """Runs the app on a free port of this computer."""
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        script,
        "--server.headless",
        "true",
        "--server.port",
        str(port),
    ]
    server = subprocess.Popen(
        command,
        cwd=ROOT,
        env=dict(os.environ, **settings),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        yield f"http://localhost:{port}"
    finally:
        server.terminate()
        server.wait(timeout=10)


@pytest.fixture(scope="module")
def address(cable):
    with serve("app.py", SCV_ADB=str(cable.tool)) as address:
        yield address


def open_app(chrome, webcam, address, *more):
    """A new Chrome window with the test video as its camera, and the app in it."""
    camera = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"]
    browser = chrome.launch(channel="chrome", args=[*camera, f"--use-file-for-fake-video-capture={webcam}", *more])
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    for _ in range(60):
        try:
            page.goto(address)
            break
        except sync_api.Error:
            time.sleep(0.5)
    control(page, "Start").wait_for(timeout=90_000)
    return page


@pytest.fixture(scope="module")
def page(webcam, address):
    with sync_api.sync_playwright() as p:
        page = open_app(p.chromium, webcam, address)
        yield page
        page.context.browser.close()


def count_of(page, label):
    match = re.search(rf"^{label}\s*(\d+)$", page.inner_text("body"), re.M)
    return int(match.group(1)) if match else 0


def wait_until(condition, seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.3)
    return False


def no_errors(page):
    return page.locator('[data-testid="stException"]').count() == 0


def control(page, name, place="stSidebar"):
    """The Start/Stop control in the left panel, or the copy above the video on a phone ("stMain")."""
    return page.get_by_test_id(place).get_by_text(name, exact=True)


def press(page, name):
    control(page, name).click()


def test_live_video_finds_and_counts_people(page):
    press(page, "Start")
    assert wait_until(lambda: count_of(page, "person") >= 3 and count_of(page, "bus") >= 1)
    assert no_errors(page)


def test_the_app_receives_the_camera_picture_in_full_size(page):
    """The browser shrinks and blurs the picture when it believes that the network is slow."""
    camera_box = next(frame for frame in page.frames if "streamlit_webrtc" in frame.url)
    width = "Math.max(0, ...[...document.querySelectorAll('video')].map(video => video.videoWidth))"
    assert wait_until(lambda: camera_box.evaluate(width) == load_settings().camera_width, seconds=5)


def test_stop_then_start_again_works(page):
    press(page, "Stop")
    control(page, "Start").wait_for(timeout=10_000)
    time.sleep(1.5)
    assert count_of(page, "person") == 0  # the camera is off, so nothing may still be counted
    assert "0 ms per picture" not in page.inner_text("body")
    press(page, "Start")
    assert wait_until(lambda: count_of(page, "person") >= 3)
    assert no_errors(page)


# Runs inside the camera box, which sends such a report by itself when it appears or changes. "capture" lets us
# notice the click first; some controls do not pass it on.
REPORT_AFTER_THE_NEXT_CLICK = """([playing, milliseconds]) => parent.document.addEventListener("click", () => {
    const value = {playing, sdpOffer: "", iceCandidates: {}};
    const report = {isStreamlitMessage: true, type: "streamlit:setComponentValue", dataType: "json", value};
    setTimeout(() => {
        parent.reportsSent = (parent.reportsSent || 0) + 1;
        parent.postMessage(report, "*");
    }, milliseconds);
}, {once: true, capture: true})"""


def test_a_press_is_not_lost_when_the_camera_box_reports_at_the_same_moment(page):
    if control(page, "Stop").count():
        press(page, "Stop")
        control(page, "Start").wait_for(timeout=10_000)
    camera_box = next(frame for frame in page.frames if "streamlit_webrtc" in frame.url)
    for milliseconds in (0, 10, 20, 30, 50, 80):
        name, next_name = ("Stop", "Start") if control(page, "Stop").count() else ("Start", "Stop")
        time.sleep(1.5)
        camera_box.evaluate(REPORT_AFTER_THE_NEXT_CLICK, [name == "Stop", milliseconds])
        press(page, name)
        control(page, next_name).wait_for(timeout=3_000)
    assert page.evaluate("window.reportsSent") == 6
    assert no_errors(page)


def test_every_page_opens_without_an_error(page):
    for name in ("Photo", "Video file", "Region", "History", "Experiments", "Live"):
        page.get_by_role("tab", name=name).click()
        time.sleep(1.5)
        assert no_errors(page), name
        for technical in ("DeltaGenerator", "None\n", "Traceback"):  # Streamlit prints stray values by itself
            assert technical not in page.inner_text("section.stMain, [data-testid=stMain]"), f"{technical!r} on {name}"


@pytest.mark.parametrize("width", [810, 240])  # as it is, and as small as pictures from a web search
def test_photo_page_finds_people(page, tmp_path, width):
    small = tmp_path / f"photo_{width}.png"
    cv2.imwrite(str(small), cv2.resize(cv2.imread(str(PHOTO)), (width, width * 4 // 3)))
    page.get_by_role("tab", name="Photo").click()
    page.locator('input[type="file"]').first.set_input_files(str(small))
    panel = page.get_by_role("tabpanel", name="Photo")
    assert wait_until(lambda: re.search(r"person\s*[34]", panel.inner_text()) is not None)
    assert no_errors(page)


def test_video_page_counts_people(page, tmp_path):
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 8, (480, 640))
    for _ in range(16):
        writer.write(cv2.resize(cv2.imread(str(PHOTO)), (480, 640)))
    writer.release()
    page.get_by_role("tab", name="Video file").click()
    panel = page.get_by_role("tabpanel", name="Video file")
    panel.locator('input[type="file"]').set_input_files(str(clip))
    panel.get_by_role("button", name="Analyse video").click()
    assert wait_until(lambda: re.search(r"Most seen at one moment\s*person\s*[34]", panel.inner_text()) is not None)
    assert no_errors(page)


def test_region_page_takes_a_picture_to_draw_on(page):
    if control(page, "Start").count():
        press(page, "Start")
    page.get_by_role("tab", name="Live").click()
    assert wait_until(lambda: count_of(page, "person") >= 3)
    page.get_by_role("tab", name="Region").click()
    panel = page.get_by_role("tabpanel", name="Region")
    panel.get_by_role("button", name="Take a picture").click()
    panel.locator("iframe").wait_for(timeout=10_000)
    assert no_errors(page)


def test_experiments_page_measures_and_goes_on_to_the_next_test(page):
    if control(page, "Start").count():
        press(page, "Start")
    page.get_by_role("tab", name="Experiments").click()
    panel = page.get_by_role("tabpanel", name="Experiments")
    panel.get_by_role("combobox").first.click()
    page.get_by_role("option", name="Unknown object: pen").click()
    panel.locator("img.camera").wait_for(timeout=15_000)  # the camera picture, to hold the object right
    time.sleep(1)
    panel.get_by_role("button", name="Record 10 seconds").click()
    # The model of the test video sees people and a bus, but no pen.
    assert wait_until(lambda: "Last result: pen: Given another name (bus)" in panel.inner_text())
    assert wait_until(lambda: "Hold up an ID card" in panel.inner_text(), seconds=5)  # the next test is ready
    assert no_errors(page)


def choose_camera(page, name):
    page.get_by_test_id("stSidebar").get_by_text(name, exact=True).click()


def test_an_android_phone_can_be_the_camera_and_the_webcam_still_works(page, cable):
    def text():
        return page.inner_text("body")

    page.get_by_role("tab", name="Live").click()
    if control(page, "Stop").count():
        press(page, "Stop")
        control(page, "Start").wait_for(timeout=10_000)
    choose_camera(page, "Android phone")
    time.sleep(1)
    press(page, "Start")
    # The page leads through the steps by itself, as soon as each one is done.
    assert wait_until(lambda: "Connect the phone with its USB cable" in text(), seconds=15)
    cable.phones.write_text("A1\tunauthorized\n")
    assert wait_until(lambda: "Allow USB debugging" in text(), seconds=15)
    cable.phones.write_text("A1\tdevice\n")
    assert wait_until(lambda: "A page has opened on it" in text(), seconds=15)

    phone = page.context.browser.new_page(viewport={"width": 390, "height": 780})  # this window plays the phone
    phone.goto(cable.opened_page())
    assert wait_until(lambda: count_of(page, "person") >= 3 and count_of(page, "bus") >= 1)
    assert wait_until(lambda: re.search(r"Android phone, \d\d pictures per second", text()) is not None, seconds=10)
    assert wait_until(lambda: "A page has opened on it" not in text(), seconds=5)  # the steps are gone
    assert no_errors(page)

    press(page, "Stop")
    assert wait_until(lambda: "Press Start on the laptop" in phone.inner_text("#status"), seconds=10)
    phone.close()
    choose_camera(page, "Webcam")
    time.sleep(1)
    press(page, "Start")
    assert wait_until(lambda: count_of(page, "person") >= 3)
    assert no_errors(page)


def test_on_a_phone_the_camera_can_be_started_without_opening_the_menu(page, address):
    if control(page, "Stop").count():
        press(page, "Stop")  # one camera, one page at a time
    phone = page.context.browser.new_page(viewport={"width": 390, "height": 844})
    phone.goto(address)
    control(phone, "Start", "stMain").click(timeout=30_000)
    found = wait_until(lambda: count_of(phone, "person") >= 3)
    if (ROOT / "data").exists():
        phone.screenshot(path=str(ROOT / "data" / "phone.png"))
    phone.close()
    assert found


def test_the_page_says_what_to_do_when_the_camera_does_not_open(page, address):
    """Chrome keeps the camera shut while its window is minimised, and other programs can hold on to it."""
    if control(page, "Stop").count():
        press(page, "Stop")
    visitor = page.context.browser.new_page(viewport={"width": 1440, "height": 1000})
    visitor.add_init_script("navigator.mediaDevices.getUserMedia = () => new Promise(() => {})")
    visitor.goto(address)
    control(visitor, "Start").wait_for(timeout=30_000)
    assert "Waiting for the camera" not in visitor.inner_text("body")
    press(visitor, "Start")
    assert wait_until(lambda: "Waiting for the camera" in visitor.inner_text("body"), seconds=12)
    press(visitor, "Stop")
    assert wait_until(lambda: "Waiting for the camera" not in visitor.inner_text("body"), seconds=5)
    visitor.close()


def test_online_the_video_also_arrives_where_the_network_blocks_it(page, webcam):
    """Many offices and some mobile networks let no direct video through. This browser does not either."""
    if control(page, "Stop").count():
        press(page, "Stop")
    blocked = "--webrtc-ip-handling-policy=disable_non_proxied_udp"

    def camera_text():
        return "".join(f.inner_text("body") for f in visitor.frames if "page_camera" in f.url)

    with serve("deploy/streamlit_app.py", SCV_PROFILE="cloud") as online:
        visitor = open_app(page.context.browser.browser_type, webcam, online, blocked)
        try:
            press(visitor, "Start")
            assert wait_until(lambda: count_of(visitor, "person") >= 3 and count_of(visitor, "bus") >= 1, seconds=40)
            assert wait_until(lambda: re.search(r"single pictures, about \d+ per second", camera_text()), seconds=15)
            for name in ("Photo", "Region", "History", "Experiments", "Live"):  # the pictures go on behind them
                visitor.get_by_role("tab", name=name).click()
                time.sleep(1.5)
                assert no_errors(visitor), name
            assert count_of(visitor, "person") >= 3
            press(visitor, "Stop")
            assert wait_until(lambda: count_of(visitor, "person") == 0 and not camera_text(), seconds=5)
            press(visitor, "Start")  # from now on it does not try the blocked way again
            assert wait_until(lambda: count_of(visitor, "person") >= 3, seconds=8)
            assert no_errors(visitor)
        finally:
            visitor.context.browser.close()
