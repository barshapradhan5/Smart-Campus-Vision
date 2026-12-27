# Experiments

## The same objects, different models

Live webcam in a dim room, slider at 0.50, 27 December 2026. The numbers are the scores the dashboard showed.

| Model | Cup | Steel bottle | Plastic bottle | Phone in a hand | Arm, as "person" |
|---|---|---|---|---|---|
| YOLO11n (the guide's model) | 0.65 | 0.51 | found * | | |
| YOLO26n | 0.61 | 0.63 | 0.84 | | |
| **YOLO26s** (default) | 0.66, 0.74 | 0.79, 0.79 | 0.81, 0.79 | 0.65 | 0.54 |
| YOLO26m | 0.73 | 0.76 | 0.88 | 0.83 | 0.77 |
| RF-DETR Small | 0.95 | 0.78 | 0.94 | | |

\* Marked as "left behind", because no person had been near it for more than 10 seconds. That alert is correct.
Empty cells were not tested. YOLO26s was tested twice.

![Six dashboard pictures of the same cup and bottles, each with another model](models_compared.jpg)

What the numbers say:

- Every model counted two bottles and one cup, and gave each the right name.
- YOLO11n was only just sure enough about the steel bottle: 0.51 with the slider at 0.50.
- YOLO26s was the surest YOLO model about the steel bottle, and YOLO26m about the phone.
- Earlier that day the steel bottle was so close that it filled the picture. YOLO11n called it a vase, with 0.87.
  Distance and light matter as much as the model.
