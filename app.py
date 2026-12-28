"""Smart Campus Vision: the dashboard.

This file only draws the page. Finding, tracking and counting objects happens in the `vision` folder.
Start it with:  streamlit run app.py
"""

from __future__ import annotations

import html
import os
import time
from dataclasses import replace

import altair as alt
import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates
from streamlit_webrtc import WebRtcMode, create_video_source_track, webrtc_streamer

from vision.counting import SeenObject, count_by_label
from vision.detectors import MODELS_DIR, available_models, one_name_per_object, open_detector
from vision.drawing import draw, hide_heads, show_whole
from vision.history import ExperimentRecorder
from vision.machine import best_for_this_computer
from vision.page_video import page_camera, to_picture, to_text
from vision.phone import PhoneCamera, connect, fetch_tool
from vision.pipeline import START_TRACK_AT, Options, Pipeline, Snapshot, Worker, everyone_in
from vision.regions import Region
from vision.settings import load_settings
from vision.video import allow_sharp_video, open_upload

SETTINGS = load_settings()
if SETTINGS.video_kilobits:
    allow_sharp_video(SETTINGS.video_kilobits)
MODELS = available_models()
IN_CLOUD = SETTINGS.device == "CPU" and os.environ.get("SCV_PROFILE") == "cloud"
# Others in the same Wi-Fi may open the dashboard too, with their own webcam. Our phone is not for them.
AT_THIS_COMPUTER = not IN_CLOUD and st.context.ip_address in (None, "127.0.0.1", "::1")
DEFAULT_NAME = "Automatic" if SETTINGS.model == "auto" else "Default"
PATIENCE = 10  # seconds without direct video (three are normal), then the page sends single pictures instead
# Chart colours in a fixed order that people with colour blindness can also tell apart.
CHART_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# The guide's experiment table (section 6), in the order of the workshop's entry form.
COUNT_WRONG = "Put all your objects in view. Count the boxes with a wrong name, and the objects without a box."
TESTS = [
    ("Confidence", "0.25", COUNT_WRONG),
    ("Confidence", "0.50", COUNT_WRONG),
    ("Confidence", "0.75", COUNT_WRONG),
    ("Lighting", "bright room", "Switch the lights on and hold up the object."),
    ("Lighting", "lights off", "Switch the lights off and hold up the object."),
    ("Distance", "0.5 m", "Hold the object half a metre from the camera."),
    ("Distance", "1 m", "Hold the object one metre from the camera."),
    ("Distance", "3 m", "Hold the object three metres from the camera."),
    ("Overlap", "half hidden", "Cover half of the object with something else."),
    ("Angle", "upside down or side on", "Turn the object upside down or on its side."),
    ("Unknown object", "pen", "Hold up a pen."),
    ("Unknown object", "ID card", "Hold up an ID card. Cover the name, the number and the photo."),
    ("Unknown object", "marker", "Hold up a marker."),
]
CAMERA_WAITS = """<div class="steps"><b>Waiting for the camera.</b> Keep this window open in front, and choose
    <b>Allow</b> if the browser asks. If nothing happens, close other programs that use the camera, such as
    Zoom.</div>"""
# What to do next, until the phone's pictures arrive. The words change by themselves as soon as a step is done.
PHONE_STEPS = {
    "no phone": """<b>Connect the phone with its USB cable.</b> If this text stays, USB debugging is still off:
        <ol><li>On the phone, open <b>Settings</b> and search for <b>Build number</b>. It is under <b>About phone</b>.
        Tap it seven times.</li>
        <li>In <b>Settings</b>, search for <b>USB debugging</b> and switch it on. It is under <b>Developer
        options</b>.</li>
        <li>Unplug the cable and plug it in again. If the phone asks what the cable is for, choose <b>File
        transfer</b>. The cable must be one that also carries data.</li></ol>""",
    "not allowed": """<b>Unlock the phone.</b> It asks "Allow USB debugging?" Tick <b>Always allow from this
        computer</b> and tap <b>Allow</b>.""",
    "ready": """<b>The phone is connected.</b> A page has opened on it. Tap <b>Allow</b> when it asks for the camera.
        No page? Unlock the phone, open Chrome on it and type <b>{address}</b>""",
    "no internet": """<b>The first time, the app needs Google's USB tool (8 MB).</b> It could not be downloaded.
        Connect this laptop to the internet, then press <b>Stop</b> and <b>Start</b>.""",
}

st.set_page_config(page_title="Smart Campus Vision", page_icon=":material/videocam:", layout="wide")
st.html(
    """<style>
    .block-container {padding-top: 4.2rem; max-width: 1400px;}
    .title-bar {background: #1E1033; color: #fff; padding: .8rem 1.2rem; border-radius: 10px;
                font-weight: 700; font-size: 1.15rem; margin-bottom: .6rem;}
    .count-row {display: flex; justify-content: space-between; background: #F4EFFE; border-radius: 8px;
                padding: .55rem .9rem; margin-bottom: .5rem;}
    .count-row b {color: #7C3AED; font-size: 1.1rem;}
    .tiles {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem;}
    @media (max-width: 700px) {.tiles {grid-template-columns: repeat(2, 1fr);}}
    .tile {border: 1.5px solid #CFC3E6; border-radius: 10px; padding: .7rem 1rem;}
    .tile span {color: #5A4B78; font-size: .85rem;}
    .tile strong {display: block; font-size: 1.7rem; line-height: 1.5;}
    .note {color: #5A4B78; font-size: .85rem; margin-top: .6rem;}
    .alert {border-left: 4px solid; border-radius: 6px; padding: .5rem .8rem; margin-bottom: .5rem;}
    .alert.left {background: #FFF4E0; border-color: #D9800B;}
    .alert.seen {background: #FDECEC; border-color: #C62828;}
    .steps {background: #F4EFFE; border-radius: 8px; padding: .7rem 1rem; margin-bottom: .6rem;}
    .steps ol {margin: .4rem 0 0; padding-left: 1.3rem;}
    img.camera {width: 100%; border-radius: 8px;}
    :is(.st-key-panel_start, .st-key-phone_start) label {justify-content: center; background: #7C3AED;
        border-radius: 8px; padding: .5rem 1rem; width: 100%; cursor: pointer;}
    :is(.st-key-panel_start, .st-key-phone_start) label:hover {background: #6D28D9;}
    :is(.st-key-panel_start, .st-key-phone_start) label:has(:focus-visible) {outline: 3px solid #B79CF3;}
    :is(.st-key-panel_start, .st-key-phone_start) label > div:not([data-testid]) {display: none;}
    :is(.st-key-panel_start, .st-key-phone_start) p {color: #fff; font-weight: 600;}
    [data-testid="stStatusWidget"] {display: none;}
    @media (min-width: 768px) {.st-key-phone_controls {display: none;}}
    </style>
    <div class="title-bar">Smart Campus Vision</div>"""
)


# ---------------------------------------------------------------- models and background worker


@st.cache_resource(show_spinner="Loading the model. The first time takes about ten seconds...", max_entries=3)
def get_detector(key: str):
    return open_detector(key, SETTINGS.device, SETTINGS.threads)


def automatic_choice() -> tuple[str, float]:
    """The model this computer should use, and the speed we expect from it."""
    if SETTINGS.model != "auto":
        return SETTINGS.model, 10.0 if SETTINGS.device == "CPU" else 25.0
    if "choice" not in st.session_state:
        with st.status("Checking how fast this computer is (first start only)...") as status:
            choice, _ = best_for_this_computer(status.write, again=st.session_state.pop("test_again", False))
            status.update(label=f"Ready: {MODELS[choice.model].title}", state="complete")
        st.session_state.choice = (choice.model, choice.fps)
    return st.session_state.choice


def get_worker(key: str, fps: float) -> Worker:
    """One background worker per visitor. Changing the model keeps the history."""
    old: Worker | None = st.session_state.get("worker")
    if old is None or st.session_state.worker_model != key:
        backup = (lambda: open_detector("yolo26n", "CPU")) if "yolo26n" in MODELS else None
        worker = Worker(get_detector(key), fps, make_backup=backup)
        if old is not None:
            worker.history = old.history
            old.stop()
        st.session_state.worker, st.session_state.worker_model = worker, key
    return st.session_state.worker


@st.cache_resource
def get_phone() -> PhoneCamera:
    """One for the whole app, because there is one phone at the cable."""
    return PhoneCamera()


def reach_phone(phone: PhoneCamera) -> str:
    """Open our page on the phone, or say what is missing. See PHONE_STEPS."""
    state = connect(phone)
    if state == "no tool":
        try:
            fetch_tool()
        except OSError:
            return "no internet"
        state = connect(phone)
    return state


def count_rows(counts: dict[str, int]) -> str:
    return "".join(f'<div class="count-row">{html.escape(n)}<b>{c}</b></div>' for n, c in counts.items())


def camera_is_on() -> bool:
    """The two Start controls work like two switches for one staircase light: using either one changes it."""
    return bool(st.session_state.get("panel_start")) != bool(st.session_state.get("phone_start"))


def start_button(place: str) -> None:
    """Start or stop the camera. Shown in the left panel, and above the video on phones.

    It looks like a button but is a switch on purpose. A button press is one single message, and Streamlit
    loses it when the camera box reports something at the same moment. A switch keeps its position in the
    browser, which sends it along every time, so a press always counts.
    """
    st.toggle("Stop" if camera_is_on() else "Start", key=place, width="stretch")


if not MODELS:
    st.error(f"No models found in {MODELS_DIR}. Run setup.bat, or: python evaluation/export_models.py")
    st.stop()

# ---------------------------------------------------------------- left panel: controls

auto_key, auto_fps = automatic_choice()
playing = camera_is_on()
st.session_state.setdefault("region", None)

with st.sidebar:
    slider = st.slider(
        "Confidence", START_TRACK_AT, 0.95, SETTINGS.slider, 0.05, help="Higher: fewer mistakes, but more misses."
    )
    keys = ["auto", *MODELS]
    model_choice = st.selectbox(
        "Model",
        keys,
        format_func=lambda k: f"{DEFAULT_NAME}: {MODELS[auto_key].title}" if k == "auto" else MODELS[k].title,
        help="Models differ from object to object. If a name is wrong, try another one.",
    )
    model_key = auto_key if model_choice == "auto" else model_choice
    photo_key = SETTINGS.photo_model if model_choice == "auto" and SETTINGS.photo_model in MODELS else model_key
    worker = get_worker(model_key, auto_fps)
    camera = "Webcam"
    if AT_THIS_COMPUTER:
        camera = st.radio(
            "Camera", ["Webcam", "Android phone"], horizontal=True, help="The phone is connected with its USB cable."
        )
    phone = get_phone() if camera == "Android phone" else None
    if phone is not None:
        phone.wanted = playing
    if (playing, camera) != st.session_state.get("was", (False, "Webcam")):  # switched on, off or over: count afresh
        worker.reset(listening=playing)
        st.session_state.was = (playing, camera)
        st.session_state.started_at = time.monotonic()
        for old in ("offered_at", "shown"):
            st.session_state.pop(old, None)
    by_page = IN_CLOUD and ("by_page" in st.session_state or st.query_params.get("video") == "page")

    if SETTINGS.model == "auto" and not playing and st.button("Test speed again", type="tertiary"):
        del st.session_state.choice
        st.session_state.test_again = True
        st.rerun()
    start_button("panel_start")
    st.caption("Tell people before you start. Nothing is recorded, and nobody is identified.")

    use_region = st.toggle("Only count inside my region", disabled=st.session_state.region is None)
    capacity = st.number_input("Room capacity", 1, 1000, SETTINGS.capacity)
    wait_seconds = st.number_input("Left-behind alert after (seconds)", 5, 600, int(SETTINGS.wait_seconds))
    labels = worker.pipeline.detector.labels
    alert_label = st.selectbox("Alert me when this appears", ["(off)", *sorted(labels)])
    blur = st.toggle("Blur heads")

region = st.session_state.region if use_region and st.session_state.region else Region.whole()
worker.options = Options(
    min_score=slider,
    region=region,
    wait_seconds=float(wait_seconds),
    alert_label=None if alert_label == "(off)" else alert_label,
    blur_heads=blur,
)


def with_boxes(picture: np.ndarray) -> np.ndarray:
    """Runs for every camera frame. It only draws; the worker finds objects at its own pace."""
    current: Worker = worker
    current.submit(picture)
    found = current.snapshot
    if current.options.blur_heads:  # show exactly the picture the model looked at, so no head can outrun its blur
        looked_at, found = current.last_result
        picture = picture if looked_at is None else looked_at
    return draw(picture, found, current.options.region, current.options.blur_heads)


def webcam_view(frame: av.VideoFrame) -> av.VideoFrame:
    return av.VideoFrame.from_ndarray(with_boxes(frame.to_ndarray(format="bgr24")), format="bgr24")


def phone_view(*_) -> av.VideoFrame:
    """The phone's pictures come through the cable, so here the video box asks for them, 30 times per second."""
    width, height = SETTINGS.camera_width, SETTINGS.camera_height
    picture = phone.newest() if phone is not None else None
    if picture is None:
        view = np.full((height, width, 3), (51, 16, 30), np.uint8)
        cv2.putText(view, "Waiting for the phone", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,) * 3, 2, cv2.LINE_AA)
    else:
        view = show_whole(with_boxes(picture), width, height)
    return av.VideoFrame.from_ndarray(view, format="bgr24")


# ---------------------------------------------------------------- pages

# Only the open page is drawn. Live is always drawn, so the video keeps running behind the others.
live, photo, video, region_page, history_page, experiments = st.tabs(
    ["Live", "Photo", "Video file", "Region", "History", "Experiments"], key="page", on_change="rerun"
)

with live:
    if IN_CLOUD:
        st.info("Press Start and allow the camera. To use a phone's camera, open this page in the phone's browser.")
    with st.container(key="phone_controls"):  # on a phone the left panel is folded away
        start_button("phone_start")
    centre, right = st.columns([3, 1], gap="medium")
    # On one laptop, browser and app find each other without help from the internet. Skipping that
    # step starts the video faster and lets the demo work offline. Online, the relay settings apply.
    network = None if IN_CLOUD else {"iceServers": []}
    with centre:
        phone_box = st.empty()
        if phone is not None:
            webrtc_streamer(
                key="phone",
                mode=WebRtcMode.RECVONLY,
                desired_playing_state=playing,
                rtc_configuration=network,
                source_video_track=create_video_source_track(phone_view, key="phone_view", fps=SETTINGS.camera_fps),
                media_stream_constraints={"video": True, "audio": False},
            )
        elif not by_page:
            direct = webrtc_streamer(
                key="camera",
                mode=WebRtcMode.SENDRECV,
                desired_playing_state=playing,
                rtc_configuration=network,
                video_frame_callback=webcam_view,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": SETTINGS.camera_width},
                        "height": {"ideal": SETTINGS.camera_height},
                        "frameRate": {"ideal": SETTINGS.camera_fps},
                        "facingMode": {"ideal": "environment"},  # on a phone, the camera on its back
                    },
                    "audio": False,
                },
                async_processing=True,
            )
            if playing and (direct.state.signalling or direct.state.playing):  # the camera is allowed and connecting
                st.session_state.setdefault("offered_at", time.monotonic())

    with right:
        st.markdown("**Object count**")
        counts_box = st.empty()
    tiles_box = st.empty()


def counts_html(now: Snapshot) -> str:
    """The right-hand list: counts first, then anything that needs a person's attention."""
    parts = [count_rows(now.counts) or '<div class="count-row">Nothing yet</div>']
    for item in now.left_behind:
        waited = int(item.seconds) // 5 * 5
        name = html.escape(item.label)
        parts.append(f'<div class="alert left"><b>Left behind:</b> {name}, over {waited} s alone</div>')
    if now.alert_active:
        parts.append(f'<div class="alert seen"><b>In view:</b> {html.escape(worker.options.alert_label or "")}</div>')
    return "".join(parts)


def tiles_html(now: Snapshot) -> str:
    """The number tiles under the video, and one line about the model."""
    people = worker.history.typical("person") if playing else 0
    values = {
        "Total objects": len(now.objects),
        "Object types": len(now.counts),
        "Frame rate": f"{now.fps:.0f} FPS",
        "Room use": f"{100 * people / capacity:.0f}%",
    }
    tile = '<div class="tile"><span>{}</span><strong>{}</strong></div>'
    tiles = "".join(tile.format(name, value) for name, value in values.items())
    detector = worker.pipeline.detector
    where = "Intel graphics" if detector.device == "GPU" else "the CPU"
    speed = f", {now.latency_ms:.0f} ms per picture" if now.latency_ms else ""
    notes = [f"{detector.info.title} on {where}{speed}"]
    if phone is not None and phone.newest() is not None:
        notes.append(f"Android phone, {phone.rate:.0f} pictures per second")
    if now.notice:
        notes.append(now.notice)
    if now.error:
        notes.append(f"The model stopped working: {now.error}. Try another model in the left panel.")
    lines = "".join(f'<div class="note">{html.escape(note)}</div>' for note in notes)
    return f'<div class="tiles">{tiles}</div>{lines}'


@st.fragment
def video_by_page() -> None:
    """Runs again for every picture the browser sends, and gives back the newest result. See vision/page_video.py.

    It does not wait for the model: Streamlit throws away what a run has not sent yet when the next picture arrives.
    """
    answer = None
    if sent := st.session_state.get("page_camera"):
        picture = to_picture(sent["picture"])
        if picture is not None:
            worker.submit(picture)
        looked_at, found = worker.last_result
        is_new = looked_at is not None and looked_at is not st.session_state.get("shown")
        st.session_state.shown = looked_at
        answer = {
            "number": sent["number"],
            "picture": to_text(draw(looked_at, found, region, blur)) if is_new else None,
        }
    page_camera(answer=answer, key="page_camera")
    counts_box.html(counts_html(worker.snapshot))
    tiles_box.html(tiles_html(worker.snapshot))


if by_page and playing:
    with centre:
        video_by_page()


def find_in_photo(picture: np.ndarray, detector) -> tuple[np.ndarray, dict[str, int]]:
    height, width = picture.shape[:2]
    raw = detector.detect(picture)
    found = one_name_per_object(raw)
    everything = [
        SeenObject(i, detector.label(c), tuple(map(float, box)), float(score), hidden=False)
        for i, (box, c, score) in enumerate(zip(found.xyxy, found.class_id, found.confidence) if len(found) else ())
    ]
    objects = tuple(item for item in everything if item.score >= slider)
    everyone = everyone_in(raw, detector)
    snapshot = Snapshot(objects=objects, size=(width, height), person_boxes=everyone, seen=(0, 0, width, height))
    return draw(picture, snapshot, Region.whole(), blur), count_by_label(objects)


def show_result(picture: np.ndarray, counts: dict[str, int]) -> None:
    left, side = st.columns([3, 1], gap="medium")
    left.image(picture, channels="BGR", width="stretch")
    side.markdown("**Object count**")
    side.html(count_rows(counts) or '<div class="count-row">Nothing found</div>')


if photo.open:
    with photo:
        st.caption("Works on any connection, so it is also the backup if live video cannot connect.")
        careful = "rfdetr_s" in MODELS and st.toggle("Extra careful (RF-DETR, slower but finds more)", key="careful")
        source = st.radio("Photo from", ["File", "Camera"], horizontal=True, label_visibility="collapsed")
        upload = (
            st.camera_input("Take a photo")
            if source == "Camera"
            else st.file_uploader("Photo", ["jpg", "jpeg", "png", "webp"])
        )
        if upload:
            image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")  # phones store photos sideways
            image.thumbnail((1920, 1920))
            if max(image.size) < 960:  # enlarge small pictures from the web, or the labels would cover the object
                factor = 960 / max(image.size)
                image = image.resize((round(image.width * factor), round(image.height * factor)))
            used = "rfdetr_s" if careful else photo_key
            show_result(*find_in_photo(np.array(image)[:, :, ::-1].copy(), get_detector(used)))
            st.caption(f"Found by {MODELS[used].title}.")

if video.open:
    with video:
        clip = st.file_uploader("Short video", ["mp4", "mov", "avi", "webm"])
        if clip and st.button("Analyse video"):
            rows, progress, screen = [], st.progress(0.0), st.empty()
            with open_upload(clip.getbuffer()) as reader:
                rate, total = reader.get(cv2.CAP_PROP_FPS) or 25, int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                step = max(1, round(rate / 8))  # eight pictures per second are enough to follow objects
                pipeline = Pipeline(get_detector(model_key), rate / step)
                for number in range(total):
                    if not reader.grab():
                        break
                    if number % step:
                        continue
                    _, picture = reader.retrieve()
                    result = pipeline.process(picture, number / rate, worker.options)
                    rows.append({"time": number / rate, **result.counts})
                    screen.image(draw(picture, result, region, blur), channels="BGR", width="stretch")
                    progress.progress(min(1.0, number / total))
            progress.empty()
            if rows:
                most = pd.DataFrame(rows).fillna(0).drop(columns="time").max().astype(int)
                st.markdown("**Most seen at one moment**")
                st.html(count_rows(most.sort_values(ascending=False).to_dict()) or "Nothing found")

if region_page.open:
    with region_page:
        st.caption("Start the camera, take a picture, then click the corners of the area that matters, such as a desk.")
        corners: list[tuple[float, float]] = st.session_state.setdefault("corners", [])
        buttons = st.columns(4)
        if buttons[0].button("Take a picture", width="stretch"):
            st.session_state.still = worker.last_result  # the picture, and who was found in it
            corners.clear()
        if buttons[1].button("Undo last corner", width="stretch", disabled=not corners):
            corners.pop()
        if buttons[2].button("Save region", type="primary", width="stretch", disabled=len(corners) < 3):
            st.session_state.region, st.session_state.still = Region(tuple(corners)), None
            corners.clear()
            st.toast("Saved. Turn on 'Only count inside my region' in the left panel.")
            st.rerun()
        if buttons[3].button("Delete region", width="stretch", disabled=st.session_state.region is None):
            st.session_state.region = None
            st.rerun()
        still, found = st.session_state.get("still") or (None, None)
        if still is None:
            st.info("No picture yet. Start the camera, then press 'Take a picture'.")
        else:
            view = hide_heads(still, found) if blur else still.copy()
            height, width = view.shape[:2]
            points = np.array([(x * width, y * height) for x, y in corners], np.int32).reshape(-1, 2)
            cv2.polylines(view, [points], len(points) > 2, (237, 58, 124), 3, cv2.LINE_AA)
            for x, y in points:
                cv2.circle(view, (int(x), int(y)), 7, (237, 58, 124), -1, cv2.LINE_AA)
            shown = cv2.resize(view, (960, round(960 * height / width)))
            click = streamlit_image_coordinates(shown[:, :, ::-1], key="corner_clicks")
            if click and click.get("unix_time") != st.session_state.get("last_click"):
                st.session_state.last_click = click.get("unix_time")
                corners.append((click["x"] / shown.shape[1], click["y"] / shown.shape[0]))
                st.rerun()


def history_chart(table: pd.DataFrame) -> alt.Chart:
    """Counts over time. At most eight lines; the rarest objects are left to the table."""
    step = max(1, len(table) // 300)  # 300 points are plenty for the eye and keep the page fast
    table = table.groupby(np.arange(len(table)) // step).max().set_index(table.index[::step]) if step > 1 else table
    names = list(table.max().sort_values(ascending=False).index[:8])
    long = table[names].rename_axis("time").reset_index().melt("time", var_name="object", value_name="count")
    hover = alt.selection_point(fields=["time"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(long).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M:%S", grid=False, labelColor="#5A4B78")),
        y=alt.Y("count:Q", title="Objects in view", axis=alt.Axis(tickMinStep=1, format="d", gridColor="#ECE7F6")),
        color=alt.Color(
            "object:N",
            sort=names,
            scale=alt.Scale(domain=names, range=CHART_COLOURS[: len(names)]),
            legend=alt.Legend(title=None, orient="top") if len(names) > 1 else None,
        ),
    )
    lines = base.mark_line(interpolate="step-after", strokeWidth=2)
    dots = base.mark_circle(size=70).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("time:T", format="%H:%M:%S"), "object:N", "count:Q"],
    )
    return (lines + dots.add_params(hover)).properties(height=320)


if history_page.open:
    with history_page:
        chart_box = st.empty()
        st.download_button("Download CSV", worker.history.csv, "counts.csv", "text/csv")


def draw_history() -> None:
    table = worker.history.table()
    if table.empty or not len(table.columns):
        chart_box.info("Counts appear here after the camera has seen something.")
        return
    with chart_box.container():
        st.altair_chart(history_chart(table), width="stretch")
        with st.expander("Show the numbers"):
            st.dataframe(table.iloc[::-1], width="stretch")


def camera_html() -> str:
    """The picture the model looked at last, for pages that do not show the live video."""
    picture, found = worker.last_result
    if picture is None:
        return '<div class="note">Waiting for the camera...</div>'
    view = draw(picture, found, region, blur)
    small = cv2.resize(view, (640, round(640 * view.shape[0] / view.shape[1])), interpolation=cv2.INTER_AREA)
    return f'<img class="camera" alt="Camera picture with boxes" src="data:image/jpeg;base64,{to_text(small)}">'


def record(experiment: str, condition: str, target: str) -> dict:
    """Watch the object for ten seconds and return what was measured."""
    worker.recorder = recorder = ExperimentRecorder(experiment, condition, target, 10, worker.options.min_score)
    bar, started = st.progress(0.0), time.monotonic()
    while not recorder.finished and time.monotonic() - started < 15:
        bar.progress(min(1.0, (time.monotonic() - started) / 10), "Recording. Keep the object in view.")
        camera_box.html(camera_html())
        time.sleep(0.4)
    worker.recorder = None
    return recorder.result()


if experiments.open:
    with experiments:
        st.caption("Measures the guide's experiment table and answers in the words of the entry form.")
        results: list[dict] = st.session_state.setdefault("results", [])
        if "test" not in st.session_state:  # Streamlit forgets a choice while another page is open
            st.session_state.test = st.session_state.get("at_test", 0)
        first, second, third = st.columns([2, 1, 1], vertical_alignment="bottom")
        number = first.selectbox(
            "Test", range(len(TESTS)), format_func=lambda i: f"{i + 1}. {TESTS[i][0]}: {TESTS[i][1]}", key="test"
        )
        st.session_state.at_test = number
        experiment, condition, what_to_do = TESTS[number]
        if experiment == "Unknown object":
            target = condition.lower()
            second.selectbox("Object to look for", [target], disabled=True)
        else:
            target = second.selectbox("Object to look for", labels, index=labels.index("bottle"))
        if experiment == "Confidence":  # try this setting without touching the slider
            worker.options = replace(worker.options, min_score=float(condition))
        start_recording = third.button(
            "Record 10 seconds",
            type="primary",
            width="stretch",
            disabled=not playing or by_page,
            help="Needs direct video, which this network blocks. Use another network or run.bat." if by_page else None,
        )
        left, side = st.columns([1, 1], gap="medium")
        side.markdown(f"**Now:** {what_to_do}" if playing else "**Now:** press Start in the left panel.")
        camera_box = left.empty()
        if start_recording:
            with side:
                results.append(record(experiment, condition, target))
            st.session_state.at_test = min(number + 1, len(TESTS) - 1)  # go on with the next test
            del st.session_state["test"]
            st.rerun()
        if results:
            last = results[-1]
            tested = (
                last["condition"]
                if last["experiment"] == "Unknown object"
                else f"{last['condition']}, {last['object']}"
            )
            side.markdown(f"**Last result:** {tested}: {last['answer']}")
            frame = pd.DataFrame(results)[
                ["experiment", "condition", "object", "answer", "found_percent", "average_confidence", "seen_as"]
                + ["slider", "frames"]
            ]
            strength = frame["average_confidence"]
            frame["average_confidence"] = [f"{v:.2f}" if pd.notna(v) else "not found" for v in strength]
            st.dataframe(
                frame,
                hide_index=True,
                width="stretch",
                column_config={
                    "answer": "entry form",
                    "found_percent": st.column_config.NumberColumn("found in", format="%.0f%% of frames"),
                    "average_confidence": "average confidence",
                    "seen_as": "also seen as",
                },
            )
            st.download_button("Download table", frame.to_csv(index=False), "experiments.csv", "text/csv")
        if seen := worker.history.seen():
            st.caption(f"Counted for at least 3 seconds since the start: {', '.join(seen)}.")


# ---------------------------------------------------------------- keep the numbers fresh


def update(shown: dict[str, str], name: str, box, content: str, force: bool = False) -> None:
    """Send a part of the page to the browser only when it has changed."""
    if force or shown.get(name) != content:
        box.html(content)
        shown[name] = content


def video_is_blocked() -> bool:
    """Online only: the camera is allowed and switched on, but its pictures do not arrive."""
    if not (IN_CLOUD and playing and "offered_at" in st.session_state):
        return False
    return time.monotonic() - max(st.session_state.offered_at, worker.heard_at) > PATIENCE


def keep_fresh() -> None:
    """Runs until the user clicks something, which starts this script again from the top.

    Streamlit's timed refresh (st.fragment with run_every) was measured here: it cut detection from 30
    to about 10 pictures per second, because redrawing the page and running the model share one
    graphics chip. Sending only the changed numbers avoids that.
    """
    shown: dict[str, str] = {}
    turn, state = 0, "ready"
    while True:
        now = worker.snapshot
        if phone is not None and playing and turn % 8 == 0:  # every two seconds, until the phone's page is open
            state = "in touch" if phone.in_touch else reach_phone(phone)
            steps = PHONE_STEPS.get(state, "").replace("{address}", phone.address)
            update(shown, "phone", phone_box, f'<div class="steps">{steps}</div>' if steps else "<div></div>")
        if live.open:
            update(shown, "counts", counts_box, counts_html(now))
            if turn % 4 == 0:  # once a second; also lets Streamlit end this loop when the page is closed
                update(shown, "tiles", tiles_box, tiles_html(now), force=True)
        elif experiments.open and playing:
            if turn % 2 == 0:
                camera_box.html(camera_html())
        elif turn % 20 == 0:
            if history_page.open:
                draw_history()
            else:
                tiles_box.html(tiles_html(now))
        if not playing or by_page:  # with single pictures, video_by_page() does this after each picture
            return
        if (
            phone is None
            and "offered_at" not in st.session_state
            and time.monotonic() - st.session_state.started_at > 6
        ):
            update(shown, "camera", phone_box, CAMERA_WAITS)
        if video_is_blocked():
            st.session_state.by_page = True
            st.rerun()
        turn += 1
        time.sleep(0.25)


keep_fresh()
