"""Two models together: one for everyday objects, and one that adds the names the first does not know."""

import json

import numpy as np
import pytest
import supervision as sv

import vision.detectors as detectors
from vision.detectors import COCO80, SCORE_FLOOR, Pair, available_models
from vision.pipeline import Options, Pipeline, everyone_in
from vision.regions import Region

HERE, NEARLY_HERE, ELSEWHERE = (100, 100, 300, 160), (105, 100, 300, 165), (400, 100, 500, 300)


class FakeDetector:
    """Answers with a fixed list of (name, score, box)."""

    device, info = "CPU", None

    def __init__(self, labels, answer):
        self.labels, self.answer, self.asked = tuple(labels), answer, 0

    def detect(self, picture, min_score=0.1):
        self.asked += 1
        if not self.answer:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array([box for _, _, box in self.answer], np.float32),
            confidence=np.array([score for _, score, _ in self.answer], np.float32),
            class_id=np.array([self.labels.index(name) for name, _, _ in self.answer]),
        )


def pair(everyday, campus):
    first = FakeDetector([*COCO80, "id card"], everyday)
    second = FakeDetector(["person", "cup", "id card", "pen", "marker"], campus)
    return Pair(None, first, second)


def names(both, detect=None):
    found = (detect or both.detect)(np.zeros((400, 640, 3), np.uint8))
    return sorted(both.label(c) for c in found.class_id) if len(found) else []


def test_an_object_only_the_campus_list_knows_is_added():
    assert names(pair([("cup", 0.8, HERE)], [("pen", 0.7, ELSEWHERE)])) == ["cup", "pen"]


def test_a_pen_is_no_longer_called_a_toothbrush():
    assert names(pair([("toothbrush", 0.6, HERE)], [("pen", 0.7, NEARLY_HERE)])) == ["pen"]


def test_a_pen_that_is_surely_called_a_knife_is_still_a_pen_and_keeps_the_higher_score():
    both = pair([("knife", 0.7, HERE)], [("pen", 0.4, NEARLY_HERE)])
    detect = both.follow()
    picture = np.zeros((400, 640, 3), np.uint8)
    found = detect(picture)
    assert [both.label(c) for c in found.class_id] == ["pen"] and found.confidence.tolist() == pytest.approx([0.7])
    both.everyday.answer = []  # the knife is gone in the next picture: the pen goes back to its own score
    assert detect(picture).confidence.tolist() == pytest.approx([0.4])


def test_a_toothbrush_keeps_its_name_when_the_campus_list_is_not_sure():
    assert names(pair([("toothbrush", 0.9, HERE)], [("pen", 0.3, NEARLY_HERE)])) == ["toothbrush"]


def test_a_steel_bottle_is_not_renamed_to_marker_even_if_that_claim_is_surer():
    assert names(pair([("bottle", 0.47, HERE)], [("marker", 0.63, NEARLY_HERE)])) == ["bottle"]


def test_a_weak_everyday_guess_cannot_block_a_very_sure_pen():
    assert names(pair([("cell phone", 0.36, HERE)], [("pen", 0.86, NEARLY_HERE)])) == ["pen"]


def test_an_id_card_may_replace_the_book_it_was_taken_for_but_a_phone_stays_a_phone():
    assert names(pair([("book", 0.5, HERE)], [("id card", 0.8, NEARLY_HERE)])) == ["id card"]
    assert names(pair([("cell phone", 0.5, HERE)], [("id card", 0.7, NEARLY_HERE)])) == ["cell phone"]


def test_a_very_weak_everyday_claim_does_not_block_a_pen():
    assert names(pair([("bottle", 0.12, HERE)], [("pen", 0.8, NEARLY_HERE)])) == ["pen"]


def test_everyday_names_come_from_the_everyday_model_only():
    assert names(pair([], [("cup", 0.9, HERE)])) == []


def test_a_faintly_seen_person_is_never_dropped_because_the_head_must_be_blurred():
    assert names(pair([("person", 0.12, HERE)], [("pen", 0.9, NEARLY_HERE)])) == ["pen", "person"]


def test_a_person_only_the_second_model_sees_is_blurred_but_not_counted():
    both = pair([("dog", 0.9, HERE)], [("person", 0.8, NEARLY_HERE), ("person", 0.7, ELSEWHERE)])
    found = both.detect(np.zeros((400, 640, 3), np.uint8))
    assert len(everyone_in(found, both)) == 2
    people = found.confidence[[both.label(c) == "person" for c in found.class_id]]
    assert (people <= SCORE_FLOOR).all()  # far below the lowest slider position and too weak to start a track


def test_both_models_may_find_the_id_card_but_it_has_one_number():
    both = pair([("id card", 0.8, HERE)], [("id card", 0.7, ELSEWHERE)])
    assert names(both) == ["id card", "id card"]
    assert both.labels.count("id card") == 1


def test_in_a_video_the_second_model_looks_at_every_fourth_picture_only():
    both = pair([], [("pen", 0.9, HERE)])
    detect = both.follow()
    seen = [names(both, detect) for _ in range(9)]
    assert seen == [["pen"]] * 9  # in between, its last answer is used
    assert both.campus.asked == 3


def test_a_single_photo_is_always_seen_by_both_models():
    both = pair([], [("pen", 0.9, HERE)])
    assert [names(both) for _ in range(2)] == [["pen"], ["pen"]] and both.campus.asked == 2


def test_a_pair_is_offered_only_when_both_of_its_models_are_there(tmp_path, monkeypatch):
    def model(key, **info):
        (tmp_path / key).mkdir()
        data = dict(title=key, family="yolo", labels=["cup"], found=1.0) | info
        (tmp_path / key / "info.json").write_text(json.dumps(data), encoding="utf-8")

    model("one")
    (tmp_path / "one" / "model.xml").touch()
    model("both", family="pair", labels=[], parts=["one", "two"])
    monkeypatch.setattr(detectors, "MODELS_DIR", tmp_path)
    assert set(available_models(tmp_path)) == {"one"}
    model("two")
    (tmp_path / "two" / "model.xml").touch()
    assert set(available_models(tmp_path)) == {"one", "two", "both"}


def test_the_second_models_stored_answer_does_not_wander_when_only_a_region_is_watched():
    both = pair([], [("pen", 0.9, HERE)])
    pipeline = Pipeline(both, fps=10)
    lower_right = Options(region=Region(((0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0))))
    picture = np.zeros((400, 640, 3), np.uint8)
    results = [pipeline.process(picture, i / 10, lower_right) for i in range(8)]
    places = {result.objects[0].box for result in results if result.objects}
    assert len(places) == 1  # nothing moved in front of the camera
