"""Picks the model and device for THIS computer.

The same folder has to work on different laptops. On the first start we time each model for a
moment and remember the result. On another computer the saved result is ignored and measured again.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from vision.detectors import CACHE_DIR, Detector, ModelInfo, available_models, openvino_core

MACHINE_FILE = CACHE_DIR / "machine.json"
LIVE_SHARE = 0.8  # with video, tracking and the page running, about 80% of the test speed remains


@dataclass(frozen=True)
class SpeedResult:
    model: str
    device: str
    fps: float
    found: float  # share of objects this model found in our accuracy test


def choose_model(results: Sequence[SpeedResult], min_fps: float = 15.0) -> SpeedResult:
    """The most accurate model that is fast enough; if none is, the fastest one.

    DECISION TO EXPLAIN IN THE INTERVIEW. Accuracy comes first, but only among models that keep up
    with live video. 15 frames per second is the figure shown in the guide's own dashboard.
    """
    if not results:
        raise ValueError("No model has been measured.")
    fast_enough = [r for r in results if r.fps >= min_fps]
    if fast_enough:
        return max(fast_enough, key=lambda r: r.found)
    return max(results, key=lambda r: r.fps)


def computer_name() -> str:
    core = openvino_core()
    return " + ".join(core.get_property(d, "FULL_DEVICE_NAME") for d in core.available_devices)


def save(path: Path, computer: str, results: Sequence[SpeedResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"computer": computer, "results": [asdict(r) for r in results]}, indent=2), "utf-8")


def load_saved(path: Path, computer: str) -> list[SpeedResult] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [SpeedResult(**r) for r in data["results"]] if data["computer"] == computer else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def time_model(detector: Detector, seconds: float = 2.0) -> float:
    """Frames per second for a 1280 x 720 picture, from reading the picture to finished boxes."""
    picture = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    for _ in range(4):
        detector.detect(picture)
    times: list[float] = []
    started = time.perf_counter()
    while time.perf_counter() - started < seconds or len(times) < 8:
        t = time.perf_counter()
        detector.detect(picture)
        times.append(time.perf_counter() - t)
    # The faster runs show what the model can do; the slower ones were held up by other programs.
    return 1.0 / float(np.percentile(times, 25))


def candidates(models: dict[str, ModelInfo]) -> list[ModelInfo]:
    """Models the app may pick by itself. An own-trained model takes the place of its parent."""
    replaced = {m.replaces for m in models.values() if m.replaces}
    return [m for m in models.values() if m.auto and m.key not in replaced]


def measure(on_progress: Callable[[str], None] = lambda _: None) -> list[SpeedResult]:
    from vision.detectors import open_detector

    device = "GPU" if "GPU" in openvino_core().available_devices else "CPU"
    results = []
    for info in candidates(available_models()):
        on_progress(f"Testing {info.title}...")
        detector = open_detector(info.key, device)
        fps = round(time_model(detector) * LIVE_SHARE, 1)
        results.append(SpeedResult(info.key, detector.device, fps, info.found))
    return results


def model_keys() -> set[str]:
    return {m.key for m in candidates(available_models())}


def best_for_this_computer(
    on_progress: Callable[[str], None] = lambda _: None, again: bool = False
) -> tuple[SpeedResult, list[SpeedResult]]:
    """The choice for this computer, remembered from an earlier start unless `again` is set."""
    computer = computer_name()
    results = None if again else load_saved(MACHINE_FILE, computer)
    if results is None or {r.model for r in results} != model_keys():
        results = measure(on_progress)
        save(MACHINE_FILE, computer, results)
    return choose_model(results), results


if __name__ == "__main__":
    print("Computer:", computer_name(), flush=True)
    choice, table = best_for_this_computer(lambda text: print(text, flush=True), again=True)
    for row in sorted(table, key=lambda r: -r.found):
        print(f"  {row.model:12} on {row.device}  about {row.fps:5.1f} frames per second when live")
    print(f"Best match: {choice.model} on {choice.device}. The app uses it if config.yaml says  model: auto")
