"""The guide's six app tests (student guide, section 5), plus hiding, regions and failures."""

import threading
import time

import numpy as np
import pytest
import supervision as sv
from fake_scene import ColourDetector, scene

from vision.detectors import COCO80
from vision.pipeline import Options, Pipeline, Snapshot, Worker
from vision.regions import Region

FPS = 10
BOTTLE_A = ("bottle", 300, 200, 60, 160)
BOTTLE_B = ("bottle", 800, 200, 60, 160)
LAPTOP = ("laptop", 250, 150, 300, 260)


class Player:
    """Feeds pictures to a pipeline at a steady pace, like a camera."""

    def __init__(self, options=None, scores=None):
        self.detector = ColourDetector(scores)
        self.pipeline = Pipeline(self.detector, fps=FPS)
        self.options, self.now = options or Options(), 0.0

    def play(self, picture, seconds):
        for _ in range(round(seconds * FPS)):
            snapshot = self.pipeline.process(picture, self.now, self.options)
            self.now += 1 / FPS
        return snapshot


def test_guide_1_showing_one_bottle_counts_one():
    snapshot = Player().play(scene(BOTTLE_A), 1)
    assert snapshot.counts == {"bottle": 1}
    assert snapshot.objects[0].box == pytest.approx((300, 200, 360, 360), abs=2)


def test_guide_2_the_box_follows_a_moving_bottle():
    player = Player()
    first = player.play(scene(BOTTLE_A), 1).objects[0]
    for x in range(300, 420, 12):
        moved = player.play(scene(("bottle", x, 200, 60, 160)), 1 / FPS)
    assert moved.objects[0].id == first.id
    assert moved.objects[0].box[0] == pytest.approx(408, abs=3)


def test_guide_3_a_second_bottle_changes_the_count_from_one_to_two():
    player = Player()
    assert player.play(scene(BOTTLE_A), 1).counts == {"bottle": 1}
    assert player.play(scene(BOTTLE_A, BOTTLE_B), 1).counts == {"bottle": 2}


def test_guide_4_removing_both_bottles_clears_the_count():
    player = Player()
    player.play(scene(BOTTLE_A, BOTTLE_B), 1)
    assert player.play(scene(), 1.5).counts == {}


def test_guide_5_raising_the_slider_removes_weaker_detections():
    player = Player(scores={"bottle": 0.6, "laptop": 0.9})
    picture = scene(("laptop", 700, 100, 300, 200), BOTTLE_A)
    assert player.play(picture, 1).counts == {"laptop": 1, "bottle": 1}
    player.options = Options(min_score=0.75)
    assert player.play(picture, 0.1).counts == {"laptop": 1}


def test_guide_6_stop_then_start_again_begins_clean():
    player = Player()
    player.play(scene(BOTTLE_A), 1)
    player.pipeline.reset()
    assert player.play(scene(), 0.1).counts == {}
    assert player.play(scene(BOTTLE_B), 1).counts == {"bottle": 1}


def test_bottle_hidden_behind_a_laptop_keeps_its_number_and_count():
    player = Player()
    partly_covered = scene(BOTTLE_A, ("laptop", 330, 180, 300, 260))
    before = player.play(partly_covered, 1)
    bottle = next(o for o in before.objects if o.label == "bottle")
    during = player.play(scene(BOTTLE_A, LAPTOP), 1)  # the laptop now covers all of it
    assert during.counts["bottle"] == 1
    after = player.play(partly_covered, 0.5)
    assert [o.id for o in after.objects if o.label == "bottle"] == [bottle.id]


class Doubtful(ColourDetector):
    """Reports fixed boxes, like a model that is not sure what it sees."""

    def __init__(self, *found):
        super().__init__()
        self.found = found

    def detect(self, picture, min_score=0.1):
        names, scores, boxes = zip(*self.found)
        return sv.Detections(
            xyxy=np.array(boxes, np.float32),
            confidence=np.array(scores, np.float32),
            class_id=np.array([COCO80.index(name) for name in names]),
        )


def test_one_animal_seen_as_dog_and_cat_is_counted_once_under_the_surer_name():
    player = Player()
    player.pipeline = Pipeline(Doubtful(("dog", 0.55, (300, 200, 500, 400)), ("cat", 0.73, (304, 203, 498, 402))), FPS)
    assert player.play(scene(), 1).counts == {"cat": 1}


def test_a_person_the_model_mistakes_for_something_else_is_still_blurred():
    same_place = (300, 100, 500, 500)
    player = Player()
    player.pipeline = Pipeline(Doubtful(("dog", 0.9, same_place), ("person", 0.4, same_place)), FPS)
    snapshot = player.play(scene(), 1)
    assert snapshot.counts == {"dog": 1}
    assert snapshot.person_boxes == (same_place,)


def test_different_things_that_only_overlap_are_both_counted():
    player = Player()
    phone, dog = ("cell phone", 0.93, (300, 100, 440, 400)), ("dog", 0.7, (315, 210, 430, 330))
    player.pipeline = Pipeline(Doubtful(phone, dog), FPS)
    assert player.play(scene(), 1).counts == {"cell phone": 1, "dog": 1}


def test_only_objects_inside_the_region_count_and_the_model_sees_a_crop():
    left_third = Region(((0.1, 0.1), (0.4, 0.1), (0.4, 0.7), (0.1, 0.7)))
    player = Player(Options(region=left_third))
    snapshot = player.play(scene(BOTTLE_A, BOTTLE_B), 1)
    assert snapshot.counts == {"bottle": 1}
    assert snapshot.objects[0].box == pytest.approx((300, 200, 360, 360), abs=2)  # full-picture position
    assert player.detector.sizes_seen[-1][0] < 1280


def test_people_and_left_behind_items_are_reported():
    player = Player(Options(wait_seconds=2))
    with_owner = player.play(scene(BOTTLE_A, ("person", 380, 50, 200, 600)), 3)
    assert with_owner.people == 1 and with_owner.left_behind == ()
    alone = player.play(scene(BOTTLE_A), 4)
    assert [item.label for item in alone.left_behind] == ["bottle"]


def test_everyone_is_reported_for_blurring_even_below_the_slider_or_outside_the_region():
    left_third = Region(((0.1, 0.1), (0.4, 0.1), (0.4, 0.7), (0.1, 0.7)))
    inside, beside = ("person", 200, 100, 100, 300), ("person", 530, 100, 60, 300)
    player = Player(Options(region=left_third, min_score=0.5), scores={"person": 0.3})
    snapshot = player.play(scene(inside, beside), 1)
    assert snapshot.counts == {}
    assert len(snapshot.person_boxes) == 2
    assert snapshot.seen == left_third.crop_box(1280, 720)


def test_worker_gives_a_result_together_with_the_picture_it_belongs_to():
    worker = Worker(ColourDetector(), fps=FPS)
    for x in range(100, 1100, 50):
        worker.submit(scene(("person", x, 100, 100, 300)))
        time.sleep(0.02)
        picture, snapshot = worker.last_result
        if picture is not None:
            left = int(np.nonzero(picture.any(axis=(0, 2)))[0][0])
            assert snapshot.person_boxes[0][0] == pytest.approx(left, abs=2)
    worker.stop()
    assert picture is not None


def test_after_stop_late_pictures_are_ignored_and_none_is_kept():
    worker = Worker(ColourDetector(), fps=FPS)
    for _ in range(10):
        worker.submit(scene(BOTTLE_A))
        time.sleep(0.02)
    assert worker.snapshot.counts == {"bottle": 1}
    worker.reset(listening=False)
    for _ in range(5):  # the camera needs a moment to switch off
        worker.submit(scene(BOTTLE_A))
        time.sleep(0.02)
    assert worker.last_picture is None and worker.last_result[0] is None
    assert worker.snapshot.counts == {}
    worker.reset(listening=True)
    for _ in range(10):
        worker.submit(scene(BOTTLE_B))
        time.sleep(0.02)
    assert worker.snapshot.counts == {"bottle": 1}
    worker.stop()


def test_worker_skips_old_pictures_so_delay_never_builds_up():
    class Slow(ColourDetector):
        def detect(self, picture, min_score=0.1):
            time.sleep(0.05)
            return super().detect(picture, min_score)

    worker = Worker(Slow(), fps=FPS)
    for _ in range(60):
        worker.submit(scene(BOTTLE_A))
        time.sleep(0.005)
    time.sleep(0.15)
    snapshot = worker.snapshot
    worker.stop()
    assert snapshot.pictures_in == 60
    assert snapshot.pictures_done < 20


def test_worker_knows_when_the_last_picture_arrived():
    worker = Worker(ColourDetector(), fps=FPS)
    before = worker.heard_at
    time.sleep(0.02)
    worker.submit(scene(BOTTLE_A))
    assert worker.heard_at > before
    worker.stop()


def test_worker_survives_one_bad_picture():
    class Hiccup(ColourDetector):
        calls = 0

        def detect(self, picture, min_score=0.1):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("driver hiccup")
            return super().detect(picture, min_score)

    worker = Worker(Hiccup(), fps=FPS)
    for _ in range(12):
        worker.submit(scene(BOTTLE_A))
        time.sleep(0.03)
    snapshot = worker.snapshot
    worker.stop()
    assert snapshot.counts == {"bottle": 1} and snapshot.error is None


def test_worker_reports_an_error_that_keeps_happening():
    class Broken(ColourDetector):
        def detect(self, picture, min_score=0.1):
            raise RuntimeError("graphics driver lost")

    worker = Worker(Broken(), fps=FPS)
    for _ in range(12):
        worker.submit(scene(BOTTLE_A))
        time.sleep(0.02)
    snapshot = worker.snapshot
    worker.stop()
    assert "graphics driver lost" in snapshot.error
    assert snapshot.seen is None  # with a broken model, "Blur heads" must hide the whole picture


def test_worker_stops_its_background_thread():
    before = threading.active_count()
    worker = Worker(ColourDetector(), fps=FPS)
    worker.submit(scene())
    worker.stop()
    time.sleep(0.2)
    assert threading.active_count() == before


def test_worker_keeps_a_history_without_pictures():
    worker = Worker(ColourDetector(), fps=FPS)
    for _ in range(10):
        worker.submit(scene(BOTTLE_A))
        time.sleep(0.02)
    worker.stop()
    table = worker.history.table()
    assert len(table) >= 1 and all(np.issubdtype(t, np.integer) for t in table.dtypes)


def test_worker_switches_to_the_backup_model_when_the_first_keeps_failing():
    class Broken(ColourDetector):
        def detect(self, picture, min_score=0.1):
            raise RuntimeError("graphics driver lost")

    worker = Worker(Broken(), fps=FPS, make_backup=ColourDetector)
    for _ in range(25):
        worker.submit(scene(BOTTLE_A))
        time.sleep(0.03)
    snapshot = worker.snapshot
    worker.stop()
    assert snapshot.counts == {"bottle": 1} and snapshot.error is None
    assert "graphics driver lost" in snapshot.notice


def test_the_time_per_picture_is_an_average_because_a_second_model_looks_only_sometimes():
    worker = Worker(ColourDetector())
    times = iter([20.0, 20.0, 50.0])
    worker.pipeline.process = lambda picture, now, options: Snapshot(latency_ms=next(times))
    for done in (1, 2, 3):
        worker.submit(scene())
        while worker.snapshot.pictures_done < done:
            time.sleep(0.01)
    assert worker.snapshot.latency_ms == 30
    worker.stop()
