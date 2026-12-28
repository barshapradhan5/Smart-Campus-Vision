"""History keeps counts only, one row per second; experiments turn into numbers."""

from datetime import datetime, timedelta

from vision.history import ExperimentRecorder, History

T0 = datetime(2026, 12, 26, 10, 0, 0)


def test_history_keeps_one_row_per_second():
    history = History()
    for i in range(10):
        history.add(T0 + timedelta(milliseconds=200 * i), {"bottle": 1})
    assert len(history.table()) == 2


def test_missing_objects_count_as_zero_not_blank():
    history = History()
    history.add(T0, {"bottle": 1})
    history.add(T0 + timedelta(seconds=1), {"cup": 2})
    table = history.table()
    assert table["bottle"].tolist() == [1, 0]
    assert table["cup"].tolist() == [0, 2]


def test_old_rows_are_dropped():
    history = History(keep_minutes=1)
    history.add(T0, {"bottle": 1})
    history.add(T0 + timedelta(minutes=2), {"bottle": 1})
    assert len(history.table()) == 1


def test_csv_has_a_time_column_and_counts():
    history = History()
    history.add(T0, {"bottle": 1})
    assert history.csv().splitlines() == ["time,bottle", "2026-12-26 10:00:00,1"]


def test_experiment_reports_how_often_and_how_strongly_the_object_was_found():
    recorder = ExperimentRecorder("Distance", "1 m", "bottle", seconds=2, min_score=0.5)
    for i, score in enumerate([0.9, 0.7, 0.2, None]):  # 0.2 is under the slider, None means not seen
        recorder.add(i * 0.4, {} if score is None else {"bottle": score})
    result = recorder.result()
    assert result["found_percent"] == 50.0
    assert result["average_confidence"] == 0.8
    assert result["frames"] == 4


def test_experiment_finishes_after_its_time_is_up():
    recorder = ExperimentRecorder("Lighting", "lights off", "cup", seconds=2, min_score=0.5)
    recorder.add(100.0, {})
    assert not recorder.finished
    recorder.add(102.1, {})
    assert recorder.finished


def test_experiment_with_no_sightings_has_no_average():
    recorder = ExperimentRecorder("Unknown object", "pen", "pen", seconds=1, min_score=0.5)
    recorder.add(0.0, {})
    assert recorder.result()["average_confidence"] is None


def test_typical_count_ignores_a_one_second_glitch():
    history = History()
    for second, people in enumerate([4, 4, 0, 4, 5]):
        history.add(T0 + timedelta(seconds=second), {"person": people})
    assert history.typical("person", seconds=5) == 4


def test_typical_count_is_zero_when_nothing_was_seen():
    assert History().typical("person", seconds=5) == 0


def test_experiment_says_what_an_unknown_object_was_mistaken_for():
    recorder = ExperimentRecorder("Unknown object", "pen", "pen", seconds=9, min_score=0.5)
    recorder.add(0.0, {"person": 0.9, "toothbrush": 0.6})
    recorder.add(0.1, {"person": 0.9, "toothbrush": 0.5, "knife": 0.3})
    assert recorder.result()["seen_as"] == "toothbrush"


def answer_for(experiment, target, frames):
    recorder = ExperimentRecorder(experiment, "any", target, seconds=9, min_score=0.5)
    for i, scores in enumerate(frames):
        recorder.add(i * 0.1, scores)
    return recorder.result()["answer"]


def test_the_result_uses_the_words_of_the_entry_form():
    bottle, vase, nothing = {"bottle": 0.9}, {"person": 0.9, "vase": 0.8}, {"person": 0.9}
    assert answer_for("Distance", "bottle", [bottle, bottle, vase]) == "Detected correctly"
    assert answer_for("Distance", "bottle", [vase, vase, bottle]) == "Wrong name (vase)"
    assert answer_for("Distance", "bottle", [nothing, nothing, vase]) == "Not detected"


def test_an_unknown_object_has_words_of_its_own():
    assert answer_for("Unknown object", "pen", [{"pen": 0.8}] * 3) == "Named correctly"
    assert answer_for("Unknown object", "pen", [{"toothbrush": 0.8}] * 3) == "Given another name (toothbrush)"
    assert answer_for("Unknown object", "pen", [{}] * 3) == "Ignored"


def test_only_a_person_can_say_how_many_boxes_are_wrong():
    assert answer_for("Confidence", "bottle", [{"bottle": 0.9}]) == "Judge by eye"


def test_a_name_that_flashed_up_for_a_moment_does_not_count_as_seen():
    history = History()
    for second in range(6):
        history.add(T0 + timedelta(seconds=second), {"laptop": 1, "cup": int(second > 1), "vase": int(second == 3)})
    assert history.seen(seconds=3) == ["laptop", "cup"]
