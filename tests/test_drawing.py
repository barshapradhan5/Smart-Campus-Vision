"""Drawing and privacy blur must never change the original picture."""

import numpy as np

from vision.counting import SeenObject
from vision.drawing import blur_heads, draw
from vision.pipeline import Snapshot
from vision.regions import Region

NOISE = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), np.uint8)
PERSON = SeenObject(id=1, label="person", box=(400.0, 100.0, 600.0, 700.0), score=0.9, hidden=False)


def test_drawing_leaves_the_original_picture_alone():
    original = NOISE.copy()
    drawn = draw(NOISE, Snapshot(objects=(PERSON,), size=(1280, 720)), Region.whole())
    assert np.array_equal(NOISE, original)
    assert not np.array_equal(drawn, original)


def test_boxes_follow_when_the_shown_picture_has_another_size():
    small = np.zeros((360, 640, 3), np.uint8)
    drawn = draw(small, Snapshot(objects=(PERSON,), size=(1280, 720)), Region.whole())
    rows, columns = np.nonzero(drawn.any(axis=2))
    assert 195 <= columns.min() <= 205 and 345 <= rows.max() <= 355


def test_blur_covers_the_head_and_nothing_else():
    blurred = blur_heads(NOISE, [PERSON.box])
    assert not np.array_equal(blurred[120:220, 450:550], NOISE[120:220, 450:550])
    assert np.array_equal(blurred[400:700, 400:600], NOISE[400:700, 400:600])
    assert np.array_equal(blurred[:, :300], NOISE[:, :300])


def test_blur_handles_people_at_the_edge_of_the_picture():
    assert blur_heads(NOISE, [(-20.0, -30.0, 60.0, 400.0)]).shape == NOISE.shape
