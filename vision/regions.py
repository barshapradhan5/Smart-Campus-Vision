"""Region of interest: which part of the picture matters.

Corners are stored as fractions of the picture (0 to 1), so a region drawn at one
camera size still fits at any other.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MARGIN = 0.25  # best of the margins we measured; a tight crop slices objects at the edge
FULL_PICTURE_SHARE = 0.70  # a region bigger than this gains nothing from cropping


@dataclass(frozen=True)
class Region:
    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError("A region needs at least three corners.")

    @classmethod
    def whole(cls) -> Region:
        return cls(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))

    def pixels(self, width: int, height: int) -> np.ndarray:
        return np.array([(x * width, y * height) for x, y in self.points], dtype=np.float32)

    def contains(self, boxes: np.ndarray, width: int, height: int) -> np.ndarray:
        """True for each box whose CENTRE is inside.

        We test the centre, not the feet: the feet of a seated person are hidden behind the desk.
        """
        polygon = self.pixels(width, height)
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2
        return np.array(
            [cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0 for x, y in centres], dtype=bool
        )

    def crop_box(self, width: int, height: int, margin: float = MARGIN) -> tuple[int, int, int, int]:
        """The rectangle the model should look at: the region plus a margin, inside the picture."""
        polygon = self.pixels(width, height)
        (x1, y1), (x2, y2) = polygon.min(axis=0), polygon.max(axis=0)
        if (x2 - x1) * (y2 - y1) >= FULL_PICTURE_SHARE * width * height:
            return 0, 0, width, height
        extra_x, extra_y = (x2 - x1) * margin, (y2 - y1) * margin
        return (
            max(0, round(float(x1 - extra_x))),
            max(0, round(float(y1 - extra_y))),
            min(width, round(float(x2 + extra_x))),
            min(height, round(float(y2 + extra_y))),
        )
