"""A tiny pretend world for tests: objects are coloured rectangles, so no camera or AI model is needed."""

import cv2
import numpy as np
import supervision as sv

from vision.detectors import COCO80

COLOURS = {"bottle": (0, 255, 0), "laptop": (255, 0, 0), "person": (0, 0, 255), "cup": (0, 255, 255)}


def scene(*objects, width=1280, height=720):
    """scene(("bottle", x, y, w, h), ...) draws later objects over earlier ones, like real life."""
    picture = np.zeros((height, width, 3), np.uint8)
    for label, x, y, w, h in objects:
        cv2.rectangle(picture, (x, y), (x + w - 1, y + h - 1), COLOURS[label], -1)
    return picture


class ColourDetector:
    """Finds the coloured rectangles. Same interface as the real Detector."""

    labels = COCO80

    def __init__(self, scores=None):
        self.scores = scores or {}
        self.sizes_seen = []

    def label(self, class_id):
        return self.labels[int(class_id)]

    def detect(self, picture, min_score=0.1):
        self.sizes_seen.append((picture.shape[1], picture.shape[0]))
        boxes, classes, confidences = [], [], []
        for label, colour in COLOURS.items():
            mask = cv2.inRange(picture, colour, colour)
            for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv2.boundingRect(contour)
                if w * h > 200:
                    boxes.append([x, y, x + w, y + h])
                    classes.append(COCO80.index(label))
                    confidences.append(self.scores.get(label, 0.9))
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array(boxes, np.float32), confidence=np.array(confidences, np.float32), class_id=np.array(classes)
        )
