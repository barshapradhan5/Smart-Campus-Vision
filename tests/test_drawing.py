"""Drawing and privacy blur must never change the original picture."""

import numpy as np

from vision.counting import SeenObject
from vision.drawing import blur_heads, draw, show_whole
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


def changed(view, x1, y1, x2, y2):
    """Share of this area that no longer shows the original picture."""
    return (view[y1:y2, x1:x2] != NOISE[y1:y2, x1:x2]).any(axis=2).mean()


def test_blur_reaches_the_chin_of_somebody_close_to_the_camera():
    blurred = blur_heads(NOISE, [(300.0, 60.0, 900.0, 660.0)])  # head and shoulders fill the box
    assert changed(blurred, 450, 60, 750, 400) > 0.99


def test_blur_covers_everyone_the_model_may_have_seen_not_only_those_that_count():
    nobody_counts = Snapshot(objects=(), size=(1280, 720), seen=(0, 0, 1280, 720), person_boxes=(PERSON.box,))
    assert changed(draw(NOISE, nobody_counts, Region.whole(), blur=True), 420, 110, 580, 250) > 0.99


def test_blur_hides_every_part_of_the_picture_the_model_did_not_look_at():
    looked_right = Snapshot(size=(1280, 720), seen=(640, 0, 1280, 720))
    view = draw(NOISE, looked_right, Region.whole(), blur=True)
    assert changed(view, 0, 0, 640, 720) > 0.99
    assert changed(view, 640, 0, 1280, 720) == 0


def test_blur_shows_nothing_clearly_before_the_model_has_looked():
    assert changed(draw(NOISE, Snapshot(size=(1280, 720)), Region.whole(), blur=True), 0, 0, 1280, 720) > 0.99


def test_blur_handles_people_at_the_edge_of_the_picture():
    assert blur_heads(NOISE, [(-20.0, -30.0, 60.0, 400.0)]).shape == NOISE.shape


def test_an_upright_phone_picture_is_shown_whole_in_a_wide_video():
    upright = np.full((960, 540, 3), 200, np.uint8)
    shown = show_whole(upright, 960, 540)
    assert shown.shape == (540, 960, 3)
    middle, edge = shown[:, 480], shown[:, 5]
    assert (middle == 200).all() and (edge != 200).any()  # the full height in the middle, empty at the sides


def test_a_wide_picture_is_not_touched():
    wide = np.zeros((540, 960, 3), np.uint8)
    assert show_whole(wide, 960, 540) is wide
