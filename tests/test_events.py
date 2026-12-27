"""Alerts: something left behind, and a chosen object appearing."""

from vision.counting import SeenObject
from vision.events import LeftBehindMonitor, ObjectAlert

STEP = 0.5
BAG_BOX = (600, 400, 700, 520)


def seen(label, box, object_id=1):
    return SeenObject(id=object_id, label=label, box=box, score=0.8, hidden=False)


def run(monitor, start, seconds, objects):
    result, now = [], start
    for _ in range(round(seconds / STEP) + 1):
        result = monitor.update(now, objects)
        now += STEP
    return now, result


def test_bag_alone_and_still_is_reported_after_the_wait():
    monitor = LeftBehindMonitor(wait_seconds=10)
    _, result = run(monitor, 0, 10, [seen("backpack", BAG_BOX)])
    assert [r.label for r in result] == ["backpack"]


def test_nothing_is_reported_before_the_wait_is_over():
    monitor = LeftBehindMonitor(wait_seconds=10)
    _, result = run(monitor, 0, 9, [seen("backpack", BAG_BOX)])
    assert result == []


def test_a_person_next_to_the_bag_stops_the_alert():
    monitor = LeftBehindMonitor(wait_seconds=10)
    owner = seen("person", (650, 100, 850, 600), 2)
    _, result = run(monitor, 0, 30, [seen("backpack", BAG_BOX), owner])
    assert result == []


def test_a_person_far_away_does_not_stop_the_alert():
    monitor = LeftBehindMonitor(wait_seconds=10)
    passer_by = seen("person", (0, 100, 120, 600), 2)
    _, result = run(monitor, 0, 11, [seen("backpack", BAG_BOX), passer_by])
    assert [r.label for r in result] == ["backpack"]


def test_moving_the_bag_starts_the_wait_again():
    monitor = LeftBehindMonitor(wait_seconds=10)
    now, _ = run(monitor, 0, 9, [seen("backpack", BAG_BOX)])
    _, result = run(monitor, now, 5, [seen("backpack", (100, 400, 200, 520))])
    assert result == []


def test_furniture_is_never_left_behind():
    monitor = LeftBehindMonitor(wait_seconds=10)
    _, result = run(monitor, 0, 60, [seen("chair", BAG_BOX)])
    assert result == []


def test_alert_ends_when_the_bag_is_collected():
    monitor = LeftBehindMonitor(wait_seconds=10)
    now, result = run(monitor, 0, 12, [seen("backpack", BAG_BOX)])
    assert result
    assert monitor.update(now, []) == []


def test_chosen_object_alert_fires_once_per_appearance():
    alert = ObjectAlert("bottle")
    bottle = [seen("bottle", BAG_BOX)]
    fired = [alert.update(t, objects) for t, objects in [(0, []), (1, bottle), (2, bottle), (3, []), (4, bottle)]]
    assert fired == [False, True, False, False, True]
    assert alert.active


def test_no_chosen_object_means_no_alert():
    alert = ObjectAlert(None)
    assert alert.update(0, [seen("bottle", BAG_BOX)]) is False
    assert not alert.active
