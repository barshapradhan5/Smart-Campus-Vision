"""The app picks its own model, so the same folder works on a faster or slower laptop."""

import time

import pytest

from vision import machine
from vision.machine import SpeedResult, choose_model, load_saved, save, time_model


def r(model, fps, found, device="GPU"):
    return SpeedResult(model=model, device=device, fps=fps, found=found)


def test_picks_the_most_accurate_model_that_is_fast_enough():
    results = [r("rfdetr_s", 14, 57.5), r("yolo26m", 30, 53.7), r("yolo26s", 52, 50.9)]
    assert choose_model(results, min_fps=15).model == "yolo26m"


def test_slower_laptop_gets_a_smaller_model():
    results = [r("rfdetr_s", 7, 57.5), r("yolo26m", 13, 53.7), r("yolo26s", 24, 50.9)]
    assert choose_model(results, min_fps=15).model == "yolo26s"


def test_when_nothing_is_fast_enough_the_fastest_wins():
    results = [r("yolo26m", 3, 53.7, "CPU"), r("yolo26s", 9, 50.9, "CPU")]
    assert choose_model(results, min_fps=15).model == "yolo26s"


def test_no_measurements_is_an_error():
    with pytest.raises(ValueError):
        choose_model([], min_fps=15)


def test_saved_choice_is_reused_on_the_same_computer(tmp_path):
    results = [r("yolo26m", 30, 53.7)]
    save(tmp_path / "machine.json", "Laptop A", results)
    assert load_saved(tmp_path / "machine.json", "Laptop A") == results


def test_saved_choice_from_another_computer_is_ignored(tmp_path):
    save(tmp_path / "machine.json", "Laptop A (i7)", [r("yolo26m", 30, 53.7)])
    assert load_saved(tmp_path / "machine.json", "Laptop B (i5)") is None


def test_damaged_file_is_ignored(tmp_path):
    (tmp_path / "machine.json").write_text("{not json", encoding="utf-8")
    assert load_saved(tmp_path / "machine.json", "Laptop A") is None


def test_background_work_on_the_computer_does_not_spoil_the_speed_test():
    class SometimesInterrupted:
        calls = 0

        def detect(self, picture):
            self.calls += 1
            time.sleep(0.06 if self.calls % 2 else 0.01)  # every other picture is held up by something else

    assert time_model(SometimesInterrupted(), seconds=0.6) > 45  # the model itself manages about 60 to 100


def test_measuring_again_replaces_the_saved_result(tmp_path, monkeypatch):
    slow, fast = [r("yolo26m", 9, 53.1), r("yolo26s", 16, 49.1)], [r("yolo26m", 30, 53.1), r("yolo26s", 50, 49.1)]
    monkeypatch.setattr(machine, "MACHINE_FILE", tmp_path / "machine.json")
    monkeypatch.setattr(machine, "computer_name", lambda: "Laptop A")
    monkeypatch.setattr(machine, "model_keys", lambda: {"yolo26m", "yolo26s"})
    monkeypatch.setattr(machine, "measure", lambda on_progress: slow)
    assert machine.best_for_this_computer()[0].model == "yolo26s"
    monkeypatch.setattr(machine, "measure", lambda on_progress: fast)
    assert machine.best_for_this_computer()[0].model == "yolo26s"  # remembered
    assert machine.best_for_this_computer(again=True)[0].model == "yolo26m"
    assert machine.best_for_this_computer()[0].model == "yolo26m"  # and remembered from now on
