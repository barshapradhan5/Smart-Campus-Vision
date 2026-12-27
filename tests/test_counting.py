"""Counts must stay steady when objects flicker or hide, and drop when objects are taken away."""

from vision.counting import StableCounter, Track, hold_seconds

BOTTLE = (100, 200, 160, 360)
FAR_AWAY = (900, 200, 960, 360)
LAPTOP_IN_FRONT = (90, 220, 400, 400)
STEP = 0.1  # ten detections per second


def bottle(track_id=1, box=BOTTLE, score=0.8, label="bottle"):
    return Track(id=track_id, label=label, score=score, box=box)


def run(counter, start, seconds, tracks, min_score=0.5):
    """Feed the same tracks for a while and return (time, last result)."""
    result, now = [], start
    for _ in range(round(seconds / STEP)):
        result = counter.update(now, tracks, min_score)
        now += STEP
    return now, result


def labels(objects):
    return sorted(o.label for o in objects)


def test_one_bottle_is_counted_after_three_sightings():
    counter = StableCounter()
    assert counter.update(0.0, [bottle()], 0.5) == []
    assert counter.update(0.1, [bottle()], 0.5) == []
    assert labels(counter.update(0.2, [bottle()], 0.5)) == ["bottle"]


def test_a_single_false_detection_is_never_counted():
    counter = StableCounter()
    counter.update(0.0, [bottle()], 0.5)
    _, result = run(counter, 0.1, 3, [])
    assert result == []


def test_second_bottle_raises_the_count_to_two():
    counter = StableCounter()
    now, _ = run(counter, 0, 1, [bottle(1)])
    _, result = run(counter, now, 1, [bottle(1), bottle(2, FAR_AWAY)])
    assert labels(result) == ["bottle", "bottle"]


def test_removed_bottles_leave_the_count_within_about_a_second():
    counter = StableCounter()
    now, _ = run(counter, 0, 1, [bottle(1), bottle(2, FAR_AWAY)])
    now, still_held = run(counter, now, 0.5, [])
    assert labels(still_held) == ["bottle", "bottle"]
    _, gone = run(counter, now, 0.8, [])
    assert gone == []


def test_hidden_bottle_keeps_its_count_and_is_marked_hidden():
    counter = StableCounter()
    laptop = Track(id=9, label="laptop", score=0.9, box=LAPTOP_IN_FRONT)
    now, _ = run(counter, 0, 1, [bottle(1), laptop])
    _, result = run(counter, now, 1.5, [laptop])
    hidden = [o for o in result if o.label == "bottle"]
    assert len(hidden) == 1 and hidden[0].hidden and hidden[0].id == 1


def test_bottle_returning_with_a_new_track_number_is_not_counted_twice():
    counter = StableCounter()
    now, _ = run(counter, 0, 1, [bottle(1)])
    now, _ = run(counter, now, 0.4, [])
    _, result = run(counter, now, 0.5, [bottle(7)])
    assert [(o.label, o.id, o.hidden) for o in result] == [("bottle", 1, False)]


def test_raising_the_slider_hides_weaker_objects_at_once_and_lowering_brings_them_back():
    counter = StableCounter()
    now, shown = run(counter, 0, 1, [bottle(score=0.6)], min_score=0.5)
    assert labels(shown) == ["bottle"]
    assert counter.update(now, [bottle(score=0.6)], 0.75) == []
    assert labels(counter.update(now + STEP, [bottle(score=0.6)], 0.5)) == ["bottle"]


def test_partly_covered_object_survives_a_short_drop_in_score():
    counter = StableCounter()
    now, _ = run(counter, 0, 1, [bottle(score=0.8)])
    _, result = run(counter, now, 1.5, [bottle(score=0.3)])
    assert labels(result) == ["bottle"]


def test_name_does_not_flicker_when_the_model_briefly_changes_its_mind():
    counter = StableCounter()
    now, _ = run(counter, 0, 1, [bottle(label="cup", score=0.8)])
    result = counter.update(now, [bottle(label="bottle", score=0.5)], 0.5)
    assert labels(result) == ["cup"]


def test_the_score_belongs_to_the_name_that_is_shown():
    """The model wavers between two names. Being 83% sure of "vase" says nothing about "bottle"."""
    counter = StableCounter()
    now, _ = run(counter, 0, 1.5, [bottle(score=0.45)], min_score=0.25)
    now, result = run(counter, now, 0.2, [bottle(label="vase", score=0.83)], min_score=0.25)
    assert [(o.label, o.score) for o in result] == [("bottle", 0.45)]
    assert counter.update(now, [bottle(score=0.45)], 0.5) == []  # so the slider at 0.50 hides it


def test_hidden_objects_are_held_longer_than_objects_taken_from_the_open():
    in_the_open = hold_seconds(BOTTLE, [FAR_AWAY])
    behind_laptop = hold_seconds(BOTTLE, [LAPTOP_IN_FRONT])
    assert behind_laptop > in_the_open > 0


def test_an_object_touching_what_covers_it_also_counts_as_hidden():
    # The model boxes only the visible part, so the bottle's box ends where the laptop's begins.
    visible_part_of_bottle = (300, 200, 330, 360)
    laptop_beside_it = (330, 180, 630, 440)
    assert hold_seconds(visible_part_of_bottle, [laptop_beside_it]) == 2.0
