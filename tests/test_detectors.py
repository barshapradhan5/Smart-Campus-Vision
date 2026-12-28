"""Turning raw model output into boxes on the original picture."""

import json

import numpy as np
import supervision as sv

from vision.detectors import (
    COCO80,
    ModelInfo,
    above_own_limit,
    decode_rfdetr,
    decode_yolo,
    input_shape_for,
    join_parts,
    letterbox,
)

BOTTLE, CUP = COCO80.index("bottle"), COCO80.index("cup")


def yolo_output(rows, classes=80):
    """rows: (cx, cy, w, h, class, score) in model pixels -> array shaped like the real model's output."""
    out = np.zeros((4 + classes, max(len(rows), 1)), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(rows):
        out[:4, i] = cx, cy, w, h
        out[4 + c, i] = s
    return out


def test_an_object_with_a_limit_of_its_own_must_be_surer_than_the_others():
    boxes = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]], np.float32)
    found = sv.Detections(xyxy=boxes, confidence=np.array([0.6, 0.8, 0.6]), class_id=np.array([1, 1, 0]))
    kept = above_own_limit(found, ("bottle", "id card"), {"id card": 0.7})
    assert kept.class_id.tolist() == [1, 0] and kept.confidence.tolist() == [0.8, 0.6]


def boxes(*rows):
    """rows: (name number, score, left, top, right, bottom)"""
    table = np.array(rows, np.float32)
    return sv.Detections(xyxy=table[:, 2:], confidence=table[:, 1], class_id=table[:, 0].astype(int))


def test_a_pen_and_a_part_of_the_same_pen_are_one_pen():
    found = boxes((1, 0.86, 0, 0, 367, 293), (1, 0.90, 0, 100, 273, 291), (1, 0.66, 90, 10, 367, 200))
    joined = join_parts(found, ("bottle", "pen"), ("pen",))
    assert joined.xyxy.tolist() == [[0, 0, 367, 293]]  # the box around the whole pen...
    assert joined.confidence.tolist() == [np.float32(0.90)]  # ...with the best score


def test_a_pen_of_which_a_part_looks_like_a_marker_is_one_thing_under_the_surer_name():
    found = boxes((0, 0.7, 0, 0, 300, 200), (1, 0.8, 20, 20, 200, 150))
    joined = join_parts(found, ("marker", "pen"), ("marker", "pen"))
    assert joined.class_id.tolist() == [1] and joined.xyxy.tolist() == [[0, 0, 300, 200]]


def test_a_poor_guess_around_a_pen_gives_way_to_the_good_one():
    found = boxes((1, 0.2, 0, 0, 400, 300), (1, 0.9, 50, 50, 250, 150))
    assert join_parts(found, ("bottle", "pen"), ("pen",)).confidence.tolist() == [np.float32(0.9)]


def test_a_box_around_a_heap_of_pens_gives_way_to_the_single_pens():
    found = boxes((1, 0.8, 0, 0, 300, 100), (1, 0.7, 0, 0, 90, 100), (1, 0.75, 200, 0, 290, 100))
    assert join_parts(found, ("bottle", "pen"), ("pen",)).confidence.tolist() == [np.float32(0.7), np.float32(0.75)]


def test_two_pens_side_by_side_stay_two():
    found = boxes((1, 0.9, 0, 0, 200, 100), (1, 0.8, 60, 60, 260, 160))
    assert len(join_parts(found, ("bottle", "pen"), ("pen",))) == 2


def test_a_small_bottle_in_front_of_a_large_one_is_not_swallowed():
    found = boxes((0, 0.9, 0, 0, 200, 400), (0, 0.8, 50, 200, 120, 390))
    assert len(join_parts(found, ("bottle", "pen"), ("pen",))) == 2


def test_a_model_file_from_a_newer_version_does_not_stop_the_app(tmp_path):
    info = dict(title="Newer", family="yolo", labels=["bottle"], found=50.0, something_new=1)
    (tmp_path / "info.json").write_text(json.dumps(info), encoding="utf-8")
    assert ModelInfo.load(tmp_path).title == "Newer"


def test_letterbox_fills_the_model_input_without_stretching():
    picture = np.zeros((720, 1280, 3), np.uint8)
    tensor, scale, pad = letterbox(picture, (384, 640))
    assert tensor.shape == (1, 3, 384, 640)
    assert scale == 0.5 and pad == (0, 12)


def test_box_is_mapped_back_to_picture_pixels():
    _, scale, pad = letterbox(np.zeros((720, 1280, 3), np.uint8), (384, 640))
    result = decode_yolo(yolo_output([(320, 192, 100, 60, BOTTLE, 0.9)]), scale, pad, min_score=0.1)
    assert np.allclose(result.xyxy[0], [540, 300, 740, 420], atol=1)
    assert result.class_id.tolist() == [BOTTLE] and np.isclose(result.confidence[0], 0.9)


def test_duplicate_boxes_on_one_object_become_one():
    rows = [(200, 200, 60, 120, BOTTLE, 0.9), (203, 201, 60, 120, BOTTLE, 0.7)]
    assert len(decode_yolo(yolo_output(rows), 1.0, (0, 0), min_score=0.1)) == 1


def test_two_overlapping_bottles_both_survive():
    rows = [(200, 200, 60, 120, BOTTLE, 0.9), (225, 200, 60, 120, BOTTLE, 0.8)]  # overlap about 41%
    assert len(decode_yolo(yolo_output(rows), 1.0, (0, 0), min_score=0.1)) == 2


def test_weak_boxes_below_the_floor_are_dropped():
    assert len(decode_yolo(yolo_output([(200, 200, 60, 120, CUP, 0.05)]), 1.0, (0, 0), min_score=0.1)) == 0


def test_model_with_an_81st_class_is_understood():
    out = yolo_output([(200, 200, 80, 50, 80, 0.95)], classes=81)
    assert decode_yolo(out, 1.0, (0, 0), min_score=0.1).class_id.tolist() == [80]


def test_rfdetr_output_uses_the_same_names_as_yolo():
    boxes = np.array([[0.5, 0.5, 0.2, 0.4]], np.float32)
    logits = np.full((1, 91), -9.0, np.float32)
    logits[0, 44] = 3.0  # 44 is "bottle" in the original COCO numbering
    result = decode_rfdetr(boxes, logits, width=1000, height=500, min_score=0.3)
    assert result.class_id.tolist() == [BOTTLE]
    assert np.allclose(result.xyxy[0], [400, 150, 600, 350], atol=1)


def test_phone_held_upright_gets_an_upright_model_input():
    assert input_shape_for(1280, 720) == (384, 640)
    assert input_shape_for(720, 1280) == (640, 384)
    assert input_shape_for(800, 800) == (640, 640)
    assert input_shape_for(640, 480) == (640, 640)
