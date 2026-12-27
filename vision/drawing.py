"""Draws the result on the video. Works on a copy; the camera picture is never changed."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from vision.counting import Box
from vision.regions import Region

# Blue, green, red order, as OpenCV expects.
VIOLET, GREEN = (237, 58, 124), (99, 143, 11)
AMBER, GREY, WHITE = (11, 128, 217), (150, 150, 150), (255, 255, 255)
HEAD_SHARE = 0.28  # the top part of a person's box that holds the head


def draw(picture: np.ndarray, snapshot, region: Region, blur: bool = False) -> np.ndarray:
    height, width = picture.shape[:2]
    scale_x, scale_y = width / snapshot.size[0], height / snapshot.size[1]

    def fit(box: Box) -> tuple[int, int, int, int]:
        return round(box[0] * scale_x), round(box[1] * scale_y), round(box[2] * scale_x), round(box[3] * scale_y)

    people = [fit(o.box) for o in snapshot.objects if o.label == "person"]
    view = blur_heads(picture, people) if blur else picture.copy()
    if region != Region.whole():
        _show_region(view, region.pixels(width, height).astype(np.int32))
    left = {item.id: item.seconds for item in snapshot.left_behind}
    size = max(0.45, height / 1200)
    for item in snapshot.objects:
        box = fit(item.box)
        if item.id in left:
            _frame(view, box, AMBER)
            _tag(view, box, f"LEFT BEHIND: {item.label} {left[item.id]:.0f}s", AMBER, size)
        elif item.hidden:
            _dashed(view, box)
            _tag(view, box, f"{item.label} (hidden)", GREY, size)
        else:
            colour = GREEN if sum(item.label.encode()) % 2 else VIOLET
            _frame(view, box, colour)
            _tag(view, box, f"{item.label} {item.score:.2f}", colour, size)
    return view


def blur_heads(picture: np.ndarray, people: Iterable[Box]) -> np.ndarray:
    """Hide faces. The app counts people; it never needs to know who they are."""
    view = picture.copy()
    height, width = picture.shape[:2]
    for x1, y1, x2, y2 in people:
        left, right = max(0, int(x1)), min(width, int(x2))
        top, bottom = max(0, int(y1)), min(height, int(y1 + HEAD_SHARE * (y2 - y1)))
        if right - left > 1 and bottom - top > 1:
            head = view[top:bottom, left:right]
            tiny = cv2.resize(head, (6, 6), interpolation=cv2.INTER_AREA)
            view[top:bottom, left:right] = cv2.resize(tiny, (right - left, bottom - top))
    return view


def _frame(view: np.ndarray, box: tuple[int, int, int, int], colour) -> None:
    """Thin box with bold corners, like the picture in the guide."""
    x1, y1, x2, y2 = box
    cv2.rectangle(view, (x1, y1), (x2, y2), colour, 1, cv2.LINE_AA)
    arm = max(8, min(x2 - x1, y2 - y1) // 6)
    for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(view, (x, y), (x + dx * arm, y), colour, 3, cv2.LINE_AA)
        cv2.line(view, (x, y), (x, y + dy * arm), colour, 3, cv2.LINE_AA)


def _dashed(view: np.ndarray, box: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    for x in range(x1, x2, 14):
        for y in (y1, y2):
            cv2.line(view, (x, y), (min(x + 7, x2), y), GREY, 2)
    for y in range(y1, y2, 14):
        for x in (x1, x2):
            cv2.line(view, (x, y), (x, min(y + 7, y2)), GREY, 2)


def _tag(view: np.ndarray, box: tuple[int, int, int, int], text: str, colour, size: float) -> None:
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
    x = max(0, min(box[0], view.shape[1] - w - 8))
    y = max(h + base + 6, box[1])
    cv2.rectangle(view, (x, y - h - base - 6), (x + w + 8, y), colour, -1)
    cv2.putText(view, text, (x + 4, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX, size, WHITE, 1, cv2.LINE_AA)


def _show_region(view: np.ndarray, polygon: np.ndarray) -> None:
    """Dim everything outside the region and outline it."""
    outside = np.full(view.shape[:2], 255, np.uint8)
    cv2.fillPoly(outside, [polygon], 0)
    view[outside > 0] = (view[outside > 0] * 0.45).astype(np.uint8)
    cv2.polylines(view, [polygon], True, WHITE, 2, cv2.LINE_AA)
