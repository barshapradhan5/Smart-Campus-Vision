"""Teaching YOLO an 81st object must leave the first 80 exactly as they were."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from training.id_card import LABELS, join  # noqa: E402
from training.photos import card_box, make_campus_card, paste_card  # noqa: E402
from vision.detectors import COCO80  # noqa: E402

WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "weights" / "yolo26n" / "yolo26n.pt"


@pytest.fixture(scope="module")
def models():
    """The original YOLO26n and a copy with a fresh one-object head on the same body."""
    if not WEIGHTS.exists():
        pytest.skip("run evaluation/export_models.py yolo26n first")
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    original = YOLO(str(WEIGHTS)).model.float().eval()
    extra = DetectionModel("yolo26n.yaml", nc=1, verbose=False)
    extra.load(original, verbose=False)  # copies everything that fits: the whole body
    return original, extra.float().eval()


def test_the_first_80_objects_are_untouched(models):
    original, extra = models
    picture = torch.rand(1, 3, 384, 640)
    with torch.no_grad():
        before = original(picture)[0]
        after = join(original, extra)(picture)
    candidates = before.shape[2]
    assert after.shape == (1, 4 + 81, 2 * candidates)
    assert torch.allclose(after[:, :84, :candidates], before, atol=1e-4)


def test_the_new_head_speaks_only_for_the_id_card(models):
    original, extra = models
    with torch.no_grad():
        after = join(original, extra)(torch.rand(1, 3, 384, 640))
    candidates = after.shape[2] // 2
    assert after[:, 84, :candidates].abs().max() == 0  # old head never claims an ID card
    assert after[:, 4:84, candidates:].abs().max() == 0  # new head never claims anything else


def test_joining_models_with_different_bodies_is_refused(models):
    original, _ = models
    from ultralytics.nn.tasks import DetectionModel

    with pytest.raises(ValueError, match="same body"):
        join(original, DetectionModel("yolo26n.yaml", nc=1, verbose=False))


def test_pasted_card_gets_a_tight_box():
    rng = np.random.default_rng(3)
    background = np.zeros((480, 640, 3), np.uint8)
    card = np.full((400, 640, 3), 255, np.uint8)
    picture, box = paste_card(background, card, rng, width_share=0.3)
    rows, columns = np.nonzero(picture.max(axis=2) > 60)
    assert np.allclose(box, [columns.min(), rows.min(), columns.max(), rows.max()], atol=4)


def test_card_corners_become_a_box_inside_the_picture():
    corners = np.array([[-20, 50], [300, 40], [310, 200], [-10, 220]], float)
    assert card_box(corners, width=640, height=480) == (0, 40, 310, 220)


def test_made_up_campus_cards_come_upright_and_sideways():
    face = np.full((120, 100, 3), 180, np.uint8)
    shapes = {make_campus_card(np.random.default_rng(i), face).shape[:2] for i in range(12)}
    assert any(h > w for h, w in shapes) and any(w > h for h, w in shapes)


def test_81st_name_is_the_id_card():
    assert LABELS[:80] == list(COCO80) and LABELS[80] == "id card"
