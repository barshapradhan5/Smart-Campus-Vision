# Benchmark

Repeat these on your own computer and quote your own numbers.

## Speed

```
python -m vision.machine
```

Intel i7-1355U with Iris Xe graphics, plugged in, 1280 x 720 picture, from reading the picture to finished boxes:

| Model | Device | Time per picture |
|---|---|---|
| YOLO11n | Intel graphics | 13 ms |
| YOLO11s | Intel graphics | 16 ms |
| Campus list (YOLOE-11s) | Intel graphics | 16 ms |
| YOLO26s + campus list, live average | Intel graphics | 25 ms |
| Open Images (YOLOv8s, 601 types) | Intel graphics | 25 ms |
| YOLO26s, 8-bit | Intel graphics | 16 ms |
| YOLO26m, 8-bit | Intel graphics | 22 ms |
| YOLO26m, full precision | Intel graphics | 32 ms |
| RF-DETR Small, stored in 8 bits | Intel graphics | 85 ms |
| YOLO11n the guide's way (PyTorch) | CPU | 61 ms |
| YOLO26m, full precision | CPU | 318 ms |

With camera, tracking and dashboard all running, YOLO26m (8-bit) detects 27 to 30 pictures per second here, with a
camera picture of 960 x 540 at 30 per second. Windows can slow down programs whose window is minimised or covered.
With that power-saving mode forced on, a picture took 48 ms instead of 23 ms.

## What would an NVIDIA GPU change?

Measured on Google Colab with an NVIDIA L4 and plain PyTorch, model time only:

| Model | One picture at a time | 16 pictures at once |
|---|---|---|
| YOLO26m | 23.4 ms | 5.5 ms per picture |
| YOLO26s | not measured | 2.2 ms per picture |

For one webcam it would change little: the 8-bit YOLO26m on this laptop's Intel graphics needs 22 ms, about the same.
The GPU pays off when many pictures arrive at once. 5.5 ms per picture are about 180 pictures per second, enough for
six cameras at 30 per second.

## Accuracy

```
python evaluation/evaluate.py
```

300 public photos of desks and classrooms (COCO validation set, not used to train any of these models),
3,150 objects of the 26 types in the student guide. Every model may raise one false alarm per photo on
average. "Overlapped" means at least half of the object's box lies under another object's box.

| Model | Found | Overlapped | Small | Slider at that point |
|---|---|---|---|---|
| YOLO11n | 40.8% | 26.0% | 10.8% | 0.37 |
| YOLO11s | 48.0% | 33.9% | 17.1% | 0.40 |
| YOLO26n, 8-bit | 41.3% | 25.2% | 11.0% | 0.33 |
| YOLO26s, 8-bit | 49.1% | 33.7% | 17.5% | 0.40 |
| YOLO26m, 8-bit | 53.1% | 40.4% | 23.1% | 0.44 |
| YOLO26m, full precision | 53.8% | 40.7% | 23.2% | 0.44 |
| RF-DETR Small, stored in 8 bits | 57.0% | 46.3% | 25.2% | 0.46 |
| YOLO26s + campus list | 48.9% | 33.5% | 17.0% | 0.41 |
| Campus list alone | 36.0% | 22.0% | 7.3% | 0.71 |
| Open Images | 29.0% | 17.8% | 3.6% | 0.18 |

8-bit storage costs YOLO26m 0.7 points and makes it 31% faster, so the app uses it.

## Decisions these numbers led to

- **Not YOLO11n:** it misses about 6 in 10 objects in these photos.
- **Two models only where they complete each other:** merging YOLO26m with RF-DETR Small, which know the same 80 names,
  found 54.3%, less than RF-DETR Small alone. The campus list is different: it adds names YOLO26s does not have. Pens go
  from 0% to 71% and ID cards from 0% to 100%, while everyday objects stay the same (48.9% against 49.1%).
- **The second model looks at every fourth picture:** 25 ms per picture on average instead of 39 ms, still 30 per second.
- **Region crops get a 25% margin:** a tight crop cut objects at the edge and raised more false alarms.
- **No timed page refresh:** Streamlit's built-in timer (`st.fragment` with `run_every`) cut detection from 30 to
  about 10 pictures per second, because redrawing the page and running the model share one graphics chip. The
  dashboard now sends only the numbers that changed.
- **Start is a switch that looks like a button:** of 12 presses made at the moment the page opened, one was lost. A
  button press is one single message, and Streamlit drops it when the camera box reports something at the same
  moment. A switch keeps its position in the browser, which sends it along every time. Afterwards 0 of 36 were lost.
- **Sharp video on the laptop:** the browser expected a slow network, shrank the camera picture to 640 x 360 and
  compressed it hard, in both directions. With both ends on one laptop that is needless. The app now asks for enough
  data and gets 960 x 540 at compression level 7 instead of 26 to 46 (lower is better, the scale ends at 127).
- **An average is not every object:** YOLO26m finds more than YOLO26s in the 300 photos above. One steel bottle in a
  dim room was the opposite. In 80 variations of two webcam pictures (zoom, position, light, noise), YOLO26s named it
  correctly in 95%, YOLO26m in 5% and YOLO11n in 1%. So test the objects you will show: take one photo on the
  **Photo** page, then switch the model in the left panel. The same photo is analysed again. Because of this result
  YOLO26s became the default; it also raised fewer false alarms on the 300 photos (105 against 141 at slider 0.50).
- **One object, one name:** a dog on a phone screen was counted as one dog and one cat, because the model boxed it
  twice. Boxes that cover the same place are now merged, and the surer name wins.
