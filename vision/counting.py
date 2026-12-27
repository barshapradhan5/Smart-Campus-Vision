"""Steady counts.

The tracker gives each object a number, but it goes silent while an object is hidden.
Counting its output directly would make the number jump up and down. This module remembers
each object for a short time, so a bottle hidden behind a laptop is still one bottle.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

Box = tuple[float, float, float, float]  # left, top, right, bottom in picture pixels

APPEAR_AFTER, OUT_OF = 3, 5  # an object must be seen in 3 of the last 5 detections
SCORE_WINDOW = 2.0  # seconds; a partly covered object may keep its best recent score this long
HIDDEN_AFTER = 0.3  # seconds unseen before we draw it as hidden


@dataclass(frozen=True)
class Track:
    """What the tracker reports for one object in one frame."""

    id: int
    label: str
    score: float
    box: Box


@dataclass(frozen=True)
class SeenObject:
    """What the dashboard shows for one object."""

    id: int
    label: str
    box: Box
    score: float
    hidden: bool


def hold_seconds(last_box: Box, other_boxes: Iterable[Box]) -> float:
    """How long to keep counting an object after it vanishes.

    DECISION TO EXPLAIN IN THE INTERVIEW. If another object covered or touched it when we last saw
    it, it is probably hidden, so we wait longer. If it was out in the open, someone probably took
    it away, so we let go sooner. Touching counts because the model boxes only the visible part:
    as a laptop slides in front of a bottle, the two boxes meet edge to edge.
    """
    reach = 0.1 * max(last_box[2] - last_box[0], last_box[3] - last_box[1])
    grown = (last_box[0] - reach, last_box[1] - reach, last_box[2] + reach, last_box[3] + reach)
    covered = max((share_covered(grown, other) for other in other_boxes), default=0.0)
    return 2.0 if covered >= 0.1 else 1.0


def share_covered(box: Box, other: Box) -> float:
    """How much of `box` lies under `other`, from 0 to 1."""
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    area = (box[2] - box[0]) * (box[3] - box[1])
    return max(0.0, width) * max(0.0, height) / area if area > 0 else 0.0


def centre(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def diagonal(box: Box) -> float:
    return ((box[2] - box[0]) ** 2 + (box[3] - box[1]) ** 2) ** 0.5


def distance(a: Box, b: Box) -> float:
    (ax, ay), (bx, by) = centre(a), centre(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


@dataclass
class _Memory:
    id: int
    box: Box
    last_seen: float
    hold: float = 1.0
    confirmed: bool = False
    recent: deque = field(default_factory=lambda: deque(maxlen=OUT_OF))
    sightings: deque = field(default_factory=deque)  # (time, label, score)

    def see(self, now: float, track: Track, others: Sequence[Box]) -> None:
        self.box, self.last_seen = track.box, now
        self.hold = hold_seconds(track.box, others)
        self.sightings.append((now, track.label, track.score))
        while now - self.sightings[0][0] > SCORE_WINDOW:
            self.sightings.popleft()

    @property
    def label(self) -> str:
        """The name with the most support lately, so one odd frame cannot rename an object."""
        votes: Counter = Counter()
        for _, label, score in self.sightings:
            votes[label] += score
        return votes.most_common(1)[0][0]

    @property
    def score(self) -> float:
        """The best recent score for the name we show. The score of another name would say nothing about this one."""
        shown = self.label
        return max(score for _, label, score in self.sightings if label == shown)


class StableCounter:
    """Turns jumpy tracker output into a steady list of objects."""

    def __init__(self) -> None:
        self._memories: dict[int, _Memory] = {}
        self._same_as: dict[int, int] = {}  # a new track number -> the object it really is

    def update(self, now: float, tracks: Sequence[Track], min_score: float) -> list[SeenObject]:
        known_now = {self._same_as.get(t.id, t.id) for t in tracks}
        seen: set[int] = set()
        for track in tracks:
            memory = self._memory_for(track, now, known_now)
            memory.see(now, track, [t.box for t in tracks if t is not track])
            seen.add(memory.id)
        self._age(now, seen)
        return [
            SeenObject(m.id, m.label, m.box, m.score, hidden=now - m.last_seen > HIDDEN_AFTER)
            for m in sorted(self._memories.values(), key=lambda m: m.id)
            if m.confirmed and m.score >= min_score
        ]

    def _memory_for(self, track: Track, now: float, known_now: set[int]) -> _Memory:
        object_id = self._same_as.get(track.id, track.id)
        if object_id not in self._memories:
            returning = self._hidden_twin(track, known_now)
            if returning is not None:
                self._same_as[track.id] = returning.id
                return returning
            self._memories[object_id] = _Memory(object_id, track.box, now)
        return self._memories[object_id]

    def _hidden_twin(self, track: Track, known_now: set[int]) -> _Memory | None:
        """A hidden object of the same kind close by is the same object coming back."""
        candidates = [
            m
            for m in self._memories.values()
            if m.id not in known_now
            and m.confirmed
            and m.label == track.label
            and distance(m.box, track.box) <= diagonal(m.box)
        ]
        return min(candidates, key=lambda m: distance(m.box, track.box), default=None)

    def _age(self, now: float, seen: set[int]) -> None:
        for object_id, memory in list(self._memories.items()):
            memory.recent.append(object_id in seen)
            if sum(memory.recent) >= APPEAR_AFTER:
                memory.confirmed = True
            if now - memory.last_seen > memory.hold:
                del self._memories[object_id]
        self._same_as = {new: old for new, old in self._same_as.items() if old in self._memories}


def count_by_label(objects: Iterable[SeenObject]) -> dict[str, int]:
    """{"bottle": 2, "laptop": 1}, most common first."""
    return dict(Counter(o.label for o in objects).most_common())
