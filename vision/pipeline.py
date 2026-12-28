"""From one camera picture to one dashboard update.

    picture -> crop to region -> model -> drop objects outside -> track -> steady counts -> alerts

`Pipeline` does this for one picture. `Worker` runs it in the background and always takes the
NEWEST picture, so the display never falls behind when the model is slower than the camera.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np
from trackers import ByteTrackTracker

from vision.counting import Box, SeenObject, StableCounter, Track, count_by_label
from vision.detectors import SCORE_FLOOR, Pair, one_name_per_object
from vision.events import LeftBehind, LeftBehindMonitor, ObjectAlert
from vision.history import ExperimentRecorder, History
from vision.regions import Region

TRACK_MEMORY = 60  # in frames at 30 per second, so 2 seconds; ByteTrack rescales it to our real speed
START_TRACK_AT = 0.25  # lowest score that may start a new track; also the lowest slider position
FAILURES_BEFORE_ACTING = 3
IDLE_SECONDS = 30.0


@dataclass(frozen=True)
class Options:
    """What the user has set on the dashboard."""

    min_score: float = 0.5
    region: Region = field(default_factory=Region.whole)
    wait_seconds: float = 10.0
    alert_label: str | None = None
    blur_heads: bool = False


@dataclass(frozen=True)
class Snapshot:
    """Everything the dashboard needs to show, for one moment."""

    objects: tuple[SeenObject, ...] = ()
    left_behind: tuple[LeftBehind, ...] = ()
    alert_active: bool = False
    alert_count: int = 0
    best_scores: Mapping[str, float] = field(default_factory=dict)
    size: tuple[int, int] = (1280, 720)
    person_boxes: tuple[Box, ...] = ()  # everyone the model may have seen, for blurring
    seen: Box | None = None  # the part of the picture the model has looked at
    fps: float = 0.0
    latency_ms: float = 0.0
    pictures_in: int = 0
    pictures_done: int = 0
    error: str | None = None
    notice: str | None = None

    @property
    def counts(self) -> dict[str, int]:
        return count_by_label(self.objects)

    @property
    def people(self) -> int:
        return self.counts.get("person", 0)


class Pipeline:
    def __init__(self, detector, fps: float = 15.0) -> None:
        self.detector, self._fps = detector, fps
        self.reset()

    def reset(self) -> None:
        """Forget everything, as if the camera had just been switched on."""
        self._detect = self.detector.follow() if isinstance(self.detector, Pair) else self.detector.detect
        self._tracker = ByteTrackTracker(
            lost_track_buffer=TRACK_MEMORY,
            frame_rate=max(1.0, self._fps),
            track_activation_threshold=START_TRACK_AT,
            high_conf_det_threshold=START_TRACK_AT,
        )
        self._counter = StableCounter()
        self._left_behind = LeftBehindMonitor()
        self._alert = ObjectAlert(None)
        self._alert_count = 0

    def process(self, picture: np.ndarray, now: float, options: Options) -> Snapshot:
        started = time.perf_counter()
        height, width = picture.shape[:2]
        x1, y1, x2, y2 = options.region.crop_box(width, height)
        found = self._detect(picture[y1:y2, x1:x2], SCORE_FLOOR)
        if len(found):
            found.xyxy = found.xyxy + np.array([x1, y1, x1, y1], np.float32)
        person_boxes = everyone_in(found, self.detector)
        if len(found):
            found = one_name_per_object(found[options.region.contains(found.xyxy, width, height)])

        best_scores: dict[str, float] = {}
        for class_id, score in zip(found.class_id if len(found) else [], found.confidence if len(found) else []):
            label = self.detector.label(class_id)
            best_scores[label] = max(best_scores.get(label, 0.0), float(score))

        objects = self._counter.update(now, self._track(found), options.min_score)
        self._left_behind.wait_seconds = options.wait_seconds
        if self._alert.label != options.alert_label:
            self._alert, self._alert_count = ObjectAlert(options.alert_label), 0
        self._alert_count += self._alert.update(now, objects)
        return Snapshot(
            objects=tuple(objects),
            left_behind=tuple(self._left_behind.update(now, objects)),
            alert_active=self._alert.active,
            alert_count=self._alert_count,
            best_scores=best_scores,
            size=(width, height),
            person_boxes=person_boxes,
            seen=(x1, y1, x2, y2),
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _track(self, found) -> list[Track]:
        tracked = self._tracker.update(found)
        if not len(tracked) or tracked.tracker_id is None:
            return []
        return [
            Track(int(number), self.detector.label(class_id), float(score), _as_box(box))
            for box, score, class_id, number in zip(
                tracked.xyxy, tracked.confidence, tracked.class_id, tracked.tracker_id
            )
            if number >= 0  # -1 means "not sure yet"
        ]


def everyone_in(found, detector) -> tuple[Box, ...]:
    """Every person box, however unsure, for blurring. Ask before doubles are removed, or somebody could be missed."""
    if not len(found):
        return ()
    return tuple(_as_box(box) for box, c in zip(found.xyxy, found.class_id) if detector.label(c) == "person")


def _as_box(values) -> Box:
    x1, y1, x2, y2 = (float(v) for v in values)
    return x1, y1, x2, y2


class Worker:
    """Runs the pipeline in a background thread. Safe to call from the video and page threads."""

    def __init__(self, detector, fps: float = 15.0, make_backup: Callable[[], object] | None = None) -> None:
        self.pipeline = Pipeline(detector, fps)
        self.history = History()
        self.recorder: ExperimentRecorder | None = None
        self.options = Options()
        self.listening = True
        self.heard_at = time.monotonic()  # when the camera last sent something
        self.last_picture: np.ndarray | None = None
        self._looked_at: np.ndarray | None = None
        self._make_backup = make_backup
        self._lock = threading.Lock()
        self._new_picture = threading.Event()
        self._stopping = False
        self._thread: threading.Thread | None = None
        self._snapshot = Snapshot()
        self._notice: str | None = None
        self._pictures_in = self._pictures_done = self._failures = 0
        self._finish_times: deque[float] = deque(maxlen=30)
        self._work_times: deque[float] = deque(maxlen=12)

    @property
    def snapshot(self) -> Snapshot:
        with self._lock:
            return replace(self._snapshot, pictures_in=self._pictures_in, pictures_done=self._pictures_done)

    @property
    def last_result(self) -> tuple[np.ndarray | None, Snapshot]:
        """The picture the model looked at last, with what it found in exactly that picture."""
        with self._lock:
            return self._looked_at, self._snapshot

    def submit(self, picture: np.ndarray) -> None:
        """Hand over a new picture. Any older picture still waiting is replaced."""
        self.heard_at = time.monotonic()
        with self._lock:
            if not self.listening or picture is self.last_picture:  # a slow camera shows one picture twice
                return
            self.last_picture = picture
            self._pictures_in += 1
            if not self._stopping and (self._thread is None or not self._thread.is_alive()):
                self._thread = threading.Thread(target=self._run, name="detector", daemon=True)
                self._thread.start()
        self._new_picture.set()

    def reset(self, listening: bool = True) -> None:
        """Forget everything. After Stop we no longer listen: a few late pictures still arrive from the camera."""
        with self._lock:
            self.pipeline.reset()
            self.listening = listening
            self.last_picture = self._looked_at = None
            self._snapshot = Snapshot(notice=self._notice)
            self._finish_times.clear()
            self._work_times.clear()

    def stop(self) -> None:
        self._stopping = True
        self._new_picture.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stopping:
            if not self._new_picture.wait(timeout=IDLE_SECONDS):
                return  # nobody is watching; submit() starts a new thread when pictures return
            self._new_picture.clear()
            if self._stopping:
                return
            picture = self.last_picture
            if picture is None:
                continue
            try:
                self._handle(picture)
                self._failures = 0
            except Exception as problem:  # noqa: BLE001 - one bad picture must not end the video
                self._on_failure(problem)

    def _handle(self, picture: np.ndarray) -> None:
        now = time.monotonic()
        result = self.pipeline.process(picture, now, self.options)
        self._finish_times.append(time.monotonic())
        self._work_times.append(result.latency_ms)
        span = self._finish_times[-1] - self._finish_times[0]
        fps = (len(self._finish_times) - 1) / span if span > 0 else 0.0
        with self._lock:
            if not self.listening:  # stopped while the model was busy with this picture
                return
            self._pictures_done += 1
            self._looked_at = picture
            average = sum(self._work_times) / len(
                self._work_times
            )  # with two models, every fourth picture takes longer
            self._snapshot = replace(result, fps=fps, latency_ms=average, notice=self._notice)
        self.history.add(datetime.now(), result.counts)
        if self.recorder is not None:
            self.recorder.add(now, result.best_scores)

    def _on_failure(self, problem: Exception) -> None:
        self._failures += 1
        if self._failures < FAILURES_BEFORE_ACTING:
            return
        if self._make_backup is not None:
            make_backup, self._make_backup = self._make_backup, None
            self.pipeline = Pipeline(make_backup(), self.pipeline._fps)
            self._notice = f"Switched to the backup model because of: {problem}"
            self._failures = 0
            return
        with self._lock:
            self._snapshot = replace(self._snapshot, error=str(problem), seen=None)
