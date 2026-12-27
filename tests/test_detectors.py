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
