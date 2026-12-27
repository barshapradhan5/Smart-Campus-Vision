"""A region decides which objects count and which part of the picture the model looks at."""

import numpy as np
import pytest

from vision.regions import Region

W, H = 1280, 720
RIGHT_HALF_TOP = Region(((0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (0.5, 0.5)))


def test_whole_picture_keeps_every_box():
    boxes = np.array([[0, 0, 10, 10], [1270, 710, 1280, 720]], float)
    assert Region.whole().contains(boxes, W, H).tolist() == [True, True]


def test_seated_person_counts_when_centre_is_inside_but_feet_are_outside():
    seated = np.array([[800, 100, 900, 500]], float)  # centre y=300 inside, base y=500 outside
    assert RIGHT_HALF_TOP.contains(seated, W, H).tolist() == [True]


def test_object_with_centre_outside_is_dropped():
    left = np.array([[100, 100, 200, 200]], float)
    assert RIGHT_HALF_TOP.contains(left, W, H).tolist() == [False]


def test_no_boxes_gives_an_empty_answer():
    assert RIGHT_HALF_TOP.contains(np.zeros((0, 4)), W, H).tolist() == []


def test_crop_adds_a_quarter_margin_on_every_side():
    middle = Region(((0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)))  # 256 x 144 px at (512, 288)
    assert middle.crop_box(W, H, margin=0.25) == (448, 252, 832, 468)


def test_crop_stays_inside_the_picture():
    corner = Region(((0.0, 0.0), (0.3, 0.0), (0.3, 0.3), (0.0, 0.3)))
    x1, y1, x2, y2 = corner.crop_box(W, H, margin=0.25)
    assert (x1, y1) == (0, 0) and x2 <= W and y2 <= H


def test_region_covering_most_of_the_picture_is_not_cropped():
    big = Region(((0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95)))
    assert big.crop_box(W, H, margin=0.25) == (0, 0, W, H)


def test_region_needs_at_least_three_corners():
    with pytest.raises(ValueError, match="three corners"):
        Region(((0.1, 0.1), (0.9, 0.9)))


def test_region_scales_with_camera_size():
    box_small = np.array([[400, 50, 450, 100]], float)
    assert RIGHT_HALF_TOP.contains(box_small, 640, 360).tolist() == [True]
