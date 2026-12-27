"""What was counted, and when. Only numbers are kept, never pictures."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping
from datetime import datetime, timedelta

import pandas as pd


class History:
    """One row of counts per second, for the last `keep_minutes`."""

    def __init__(self, keep_minutes: int = 60) -> None:
        self._keep = timedelta(minutes=keep_minutes)
        self._rows: deque[tuple[datetime, dict[str, int]]] = deque()

    def add(self, now: datetime, counts: Mapping[str, int]) -> None:
        second = now.replace(microsecond=0)
        if self._rows and self._rows[-1][0] == second:
            return
        self._rows.append((second, dict(counts)))
        while second - self._rows[0][0] > self._keep:
            self._rows.popleft()

    def table(self) -> pd.DataFrame:
        frame = pd.DataFrame([counts for _, counts in self._rows], index=[t for t, _ in self._rows])
        frame.index.name = "time"
        return frame.fillna(0).astype(int)

    def csv(self) -> str:
        return self.table().to_csv(lineterminator="\n")

    def typical(self, label: str, seconds: int = 5) -> int:
        """The middle value of the last few seconds, so one odd second does not show."""
        recent = sorted(counts.get(label, 0) for _, counts in list(self._rows)[-seconds:])
        return recent[len(recent) // 2] if recent else 0


class ExperimentRecorder:
    """Turns "it seemed to work at 3 m" into numbers for the guide's experiment table."""

    def __init__(self, experiment: str, condition: str, target: str, seconds: float, min_score: float) -> None:
        self.experiment, self.condition, self.target = experiment, condition, target
        self.seconds, self.min_score = seconds, min_score
        self.finished = False
        self._started: float | None = None
        self._scores: list[float | None] = []
        self._other_names: Counter = Counter()

    def add(self, now: float, best_scores: Mapping[str, float]) -> None:
        """`best_scores` holds the strongest raw score per object name in one frame."""
        if self.finished:
            return
        if self._started is None:
            self._started = now
        self._scores.append(best_scores.get(self.target))
        others = {n: s for n, s in best_scores.items() if n not in (self.target, "person") and s >= self.min_score}
        if others:
            self._other_names[max(others, key=others.get)] += 1
        self.finished = now - self._started >= self.seconds

    def result(self) -> dict:
        found = [s for s in self._scores if s is not None and s >= self.min_score]
        return {
            "experiment": self.experiment,
            "condition": self.condition,
            "object": self.target,
            "slider": self.min_score,
            "frames": len(self._scores),
            "found_percent": round(100 * len(found) / len(self._scores), 1) if self._scores else 0.0,
            "average_confidence": round(sum(found) / len(found), 2) if found else None,
            "seen_as": self._other_names.most_common(1)[0][0] if self._other_names else None,
        }
