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
from pathlib import Path

import cv2
import pytest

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


@pytest.fixture(scope="module")
def address():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.headless",
        "true",
        "--server.port",
        str(port),
    ]
    server = subprocess.Popen(
        command, cwd=ROOT, env=dict(os.environ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    yield f"http://localhost:{port}"
    server.terminate()
    server.wait(timeout=10)


@pytest.fixture(scope="module")
def page(webcam, address):
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-video-capture={webcam}",
            ],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        for _ in range(60):
            try:
                page.goto(address)
                break
            except sync_api.Error:
                time.sleep(0.5)
        control(page, "Start").wait_for(timeout=90_000)
        yield page
        browser.close()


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


def test_stop_then_start_again_works(page):
    press(page, "Stop")
    control(page, "Start").wait_for(timeout=10_000)
    time.sleep(1.5)
    assert count_of(page, "person") == 0  # the camera is off, so nothing may still be counted
    assert "0 ms per picture" not in page.inner_text("body")
    press(page, "Start")
    assert wait_until(lambda: count_of(page, "person") >= 3)
    assert no_errors(page)


# Runs inside the camera box, which sends such a report by itself when it appears or changes.
REPORT_AT_THE_NEXT_CLICK = """playing => parent.document.addEventListener("click", () => {
    const value = {playing, sdpOffer: "", iceCandidates: {}};
    parent.postMessage({isStreamlitMessage: true, type: "streamlit:setComponentValue", dataType: "json", value}, "*");
}, {once: true})"""


def test_a_press_is_not_lost_when_the_camera_box_reports_at_the_same_moment(page):
    if control(page, "Stop").count():
        press(page, "Stop")
        control(page, "Start").wait_for(timeout=10_000)
    camera_box = next(frame for frame in page.frames if "streamlit_webrtc" in frame.url)
    for name, next_name in [("Start", "Stop"), ("Stop", "Start")] * 3:
        time.sleep(1.5)
        camera_box.evaluate(REPORT_AT_THE_NEXT_CLICK, name == "Stop")
        press(page, name)
        control(page, next_name).wait_for(timeout=3_000)
    assert no_errors(page)


def test_every_page_opens_without_an_error(page):
    for name in ("Photo", "Video file", "Region", "History", "Experiments", "Live"):
        page.get_by_role("tab", name=name).click()
        time.sleep(1.5)
        assert no_errors(page), name
        for technical in ("DeltaGenerator", "None\n", "Traceback"):  # Streamlit prints stray values by itself
            assert technical not in page.inner_text("section.stMain, [data-testid=stMain]"), f"{technical!r} on {name}"


def test_photo_page_finds_people(page):
    page.get_by_role("tab", name="Photo").click()
    page.locator('input[type="file"]').first.set_input_files(str(PHOTO))
    panel = page.get_by_role("tabpanel", name="Photo")
    assert wait_until(lambda: re.search(r"person\s*[34]", panel.inner_text()) is not None)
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
