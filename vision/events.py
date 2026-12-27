"""Things worth telling someone about. Alerts ask a person to check; they never decide anything."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from vision.counting import Box, SeenObject, diagonal, distance

CAN_BE_LEFT = frozenset(
    {"backpack", "handbag", "suitcase", "laptop", "cell phone", "bottle", "umbrella", "book", "id card"}
)
MOVED = 0.3  # shares of the item's own size; smaller shifts are only box jitter


@dataclass(frozen=True)
class LeftBehind:
    id: int
    label: str
    box: Box
    seconds: float


def person_is_with(item: Box, person: Box) -> bool:
    """Is this person close enough to be looking after the item?

    DECISION TO EXPLAIN IN THE INTERVIEW. We use half the person's height as "arm's reach",
    because it works near the camera and far from it. A larger reach misses real cases; a
    smaller one raises false alerts.
    """
    reach = 0.5 * (person[3] - person[1])
    gap_x = max(person[0] - item[2], item[0] - person[2], 0.0)
    gap_y = max(person[1] - item[3], item[1] - person[3], 0.0)
    return (gap_x**2 + gap_y**2) ** 0.5 <= reach


@dataclass
class _Watch:
    box: Box
    since: float


class LeftBehindMonitor:
    """Reports an item that has stayed still, with nobody near it, for long enough."""

    def __init__(self, wait_seconds: float = 10.0, items: Iterable[str] = CAN_BE_LEFT) -> None:
        self.wait_seconds = wait_seconds
        self.items = frozenset(items)
        self._watched: dict[int, _Watch] = {}

    def update(self, now: float, objects: Sequence[SeenObject]) -> list[LeftBehind]:
        people = [o.box for o in objects if o.label == "person"]
        still_here: dict[int, _Watch] = {}
        reports = []
        for item in (o for o in objects if o.label in self.items):
            watch = self._watched.get(item.id)
            if watch is None or distance(watch.box, item.box) > MOVED * diagonal(watch.box):
                watch = _Watch(item.box, now)
            if any(person_is_with(item.box, person) for person in people):
                watch.since = now
            still_here[item.id] = watch
            if now - watch.since >= self.wait_seconds:
                reports.append(LeftBehind(item.id, item.label, item.box, now - watch.since))
        self._watched = still_here
        return reports


class ObjectAlert:
    """Fires once each time a chosen object appears."""

    def __init__(self, label: str | None) -> None:
        self.label = label
        self.active = False

    def update(self, now: float, objects: Sequence[SeenObject]) -> bool:
        present = self.label is not None and any(o.label == self.label for o in objects)
        appeared = present and not self.active
        self.active = present
        return appeared
