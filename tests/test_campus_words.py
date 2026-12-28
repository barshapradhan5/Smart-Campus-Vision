"""Learning better words for the campus list: what counts as right, and reading the large photo list in pieces."""

import json
import zipfile

import numpy as np
import pytest

pytest.importorskip("openvino")

from training.campus_words import CAMPUS_LIST, best_limit, goals, quiet_limits, read_lvis  # noqa: E402
from vision.detectors import COCO80  # noqa: E402

NAMES = list(CAMPUS_LIST)
CARD, BOOK, PEN = NAMES.index("id card"), NAMES.index("book"), NAMES.index("pen")
ON_THE_CARD, BESIDE_IT = [0.1, 0.1, 0.5, 0.4], [0.6, 0.6, 0.9, 0.9]


def test_the_list_holds_everything_the_entry_form_asks_about():
    asked = "person,chair,laptop,mouse,keyboard,cell phone,book,bottle,cup,backpack,pen,id card,marker".split(",")
    assert set(asked) <= set(NAMES)


def test_names_shared_with_the_other_models_are_spelled_the_same():
    """An alert or an experiment set for "cell phone" must keep working when the model is changed."""
    assert {"person", "tv", "cell phone", "potted plant", "remote"} <= set(NAMES) & set(COCO80)


def test_where_an_id_card_is_every_other_name_is_wrong():
    photo = dict(file="cards/1.jpg", boxes={"id card": [ON_THE_CARD]}, unknown=[n for n in NAMES if n != "id card"])
    wanted, known = goals(photo, np.array([ON_THE_CARD, BESIDE_IT], np.float32))
    assert wanted[0, CARD] == 1 and known[0, CARD]
    assert wanted[0, BOOK] == 0 and known[0, BOOK]  # the model learns: this is not a book
    assert not known[1, BOOK]  # but nobody said whether there is a book beside the card


def test_a_name_that_is_only_partly_labelled_teaches_nothing_elsewhere():
    photo = dict(file="coco/1.jpg", boxes={"pen": [ON_THE_CARD]}, unknown=["pen"])
    wanted, known = goals(photo, np.array([ON_THE_CARD, BESIDE_IT], np.float32))
    assert known[0, PEN] and not known[1, PEN]


def test_the_best_limit_balances_misses_and_false_alarms():
    sure, right = np.array([3.0, 2.0, 1.0, 0.0]), np.array([True, True, False, False])
    limit, balance = best_limit(sure, right, objects=2)
    assert limit == 2.0 and balance == 1.0


def test_the_quiet_limit_ignores_photos_that_show_the_object():
    def place(strength):
        numbers = np.zeros((1, 512), np.float16)
        numbers[0, 0] = strength
        return np.zeros((1, 4)), numbers, np.zeros(1, np.float32)

    vectors = np.zeros((len(NAMES), 512), np.float32)
    vectors[PEN, 0] = 1
    photos = [dict(file=f"coco/{i}.jpg", boxes={"pen": [ON_THE_CARD]} if i == 0 else {}) for i in range(3)]
    limits = quiet_limits([place(9), place(1), place(1)], photos, vectors, share=0.03)
    assert limits[PEN] == 1.0  # the 9 comes from a real pen


def test_the_photo_list_is_read_completely_when_a_row_falls_between_two_pieces(tmp_path, monkeypatch):
    rows = [
        dict(bbox=[i, 2.5, 3.0, 4.0], category_id=7, image_id=i, id=i, segmentation=[[1.0] * 9]) for i in range(400)
    ]
    table = dict(info={}, annotations=rows, images=[dict(id=1)], licenses=[], categories=[dict(id=7, name="pen")])
    file = tmp_path / "list.zip"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("list.json", json.dumps(table))
    whole_read = zipfile.ZipExtFile.read
    monkeypatch.setattr(zipfile.ZipExtFile, "read", lambda self, n=-1: whole_read(self, min(n, 1000) if n > 0 else n))
    found, lists = read_lvis(file)
    assert found[:, 1].tolist() == list(range(400)) and found[5].tolist() == [7, 5, 5, 2.5, 3, 4]
    assert lists["categories"][0]["name"] == "pen"
