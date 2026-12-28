# Smart Campus Vision

A live dashboard that finds and counts everyday objects on a webcam, shows how full a room is, and warns
when something is left behind. Built for the NVIDIA AI Vision Challenge student project.

**Try it online: [smart-campus-vision-barsha.streamlit.app](https://smart-campus-vision-barsha.streamlit.app)**
The free server handles photos and short clips. For live video, start the app on your own laptop. If the page says that the
app is asleep, press the blue button and wait about a minute.

![The dashboard counts two bottles, a cup and a phone on a live webcam](docs/dashboard.png)

## Start it (Windows)

1. Install [Python 3.11](https://www.python.org/downloads/release/python-3119/) and tick **Add python.exe to PATH**.
2. Double-click `setup.bat`. It installs everything and tests how fast your computer is.
3. Double-click `run.bat`. Your browser opens the dashboard. Press **Start**.

On macOS or Linux, or if you prefer typing:

```
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Webcam or Android phone

The dashboard uses the laptop's webcam. If it is missing or poor, choose **Android phone** under **Camera**, press
**Start** and connect the phone with its USB cable. The page then says what to do next. The first time that is:

1. On the phone, search the settings for **Build number** and tap it seven times. Then search for **USB debugging** and
   switch it on.
2. Tap **Allow** when the phone asks about USB debugging, and again when it asks for the camera.

Online it is simpler: open the [public page](https://smart-campus-vision-barsha.streamlit.app) in the phone's browser and
press **Start**. It uses the camera on the back of the phone.

With the cable, no Wi-Fi is needed, and no app on the phone. The pictures go through the cable to this laptop only and are not stored.
The first time, the app downloads Google's USB tool (8 MB). Switch USB debugging off again when you are done.

## What it does

| Page | Use |
|---|---|
| Live | Boxes, names, scores, counts, frame rate, room use, left-behind and chosen-object alerts |
| Photo | The same for one picture, from a file or the camera |
| Video file | Counts objects in a short clip |
| Region | Click the corners of a desk or area so only objects inside it count |
| History | Counts over time as a chart and a CSV file |
| Experiments | Leads through the 13 tests of the workshop's entry form, 10 seconds each, and answers in its words |

## How it works

```
webcam or phone -> newest picture -> crop to region -> model -> track -> steady counts -> dashboard
```

- **Two models share the work.** YOLO26s names everyday objects. The campus list (YOLOE-11s) adds what YOLO26s has no
  word for: pens, markers, calculators and 16 more. It looks at every fourth picture, which spares the graphics chip.
- **The model can be changed at any time**, in the left panel. With `model: auto` in `config.yaml` the app times each
  model on your computer and keeps the most accurate one that can follow live video.
- **One thing, one name.** If the model hesitates between "dog" and "cat", the object is counted once.
- **It uses Intel graphics.** No NVIDIA card is needed. OpenVINO runs the model on the graphics chip built
  into most Intel laptops, and falls back to the CPU.
- **Counts stay steady.** An object that is briefly hidden keeps its number and its count.
- **Live video also works where a network blocks it.** Online, the page first tries direct video. Many offices let none
  through, so after ten seconds the page sends up to ten single pictures per second instead. Try it by adding
  `?video=page` to the address.
- **It never falls behind.** If the model is busy, older pictures are skipped.

## Models

Measured on an Intel i7-1355U laptop. Details and how to repeat it: [docs/BENCHMARK.md](docs/BENCHMARK.md).
The same models on a real desk: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

| Model | Objects found | Overlapped objects found | Time per picture |
|---|---|---|---|
| YOLO11n (the guide's model) | 40.8% | 26.0% | 13 ms |
| YOLO11s | 48.0% | 33.9% | 16 ms |
| YOLO26s | 49.1% | 33.7% | 16 ms |
| **YOLO26s + campus list** (default) | 48.9% | 33.5% | 25 ms |
| YOLO26m | 53.1% | 40.4% | 22 ms |
| RF-DETR Small (for photos) | 57.0% | 46.3% | 85 ms |

## Pens, markers and ID cards

The guide asks what happens with an object the model does not know. This table shows it, on photos that were not used
for training, with the slider at 0.50:

| Model | Pen | Marker (5 photos only) | ID card |
|---|---|---|---|
| YOLO11n, YOLO11s, YOLO26s | 0%, called toothbrush or knife | 0% | 0%, called book |
| Open Images (601 types) | 55% | 0%, called pen | 0% |
| **YOLO26s + campus list** (default) | 71% | 60% | 100% of 200 |

YOLOE compares what it sees with word vectors: 512 numbers that stand for a word such as "pen". It drew correct boxes
around pens but called them "toothbrush". So the boxes were right and the names were wrong.
[`training/campus_words.py`](training/campus_words.py) keeps the whole model frozen and learns only better word vectors
from about 2,000 photos. That takes a few minutes on a laptop without an NVIDIA card
([details](docs/MODEL_CARD.md#the-campus-list)).

## An 81st object

YOLO knows 80 objects and an ID card is not one of them. `training/` adds it: the original model stays
frozen and only a new output is trained, so the first 80 objects cannot get worse. Choose
**YOLO26s + ID card (my training)** in the Model list. On 200 photos of card designs it had never seen, it found
96% of the cards ([details](docs/MODEL_CARD.md)).
Open [the notebook](training/train_id_card.ipynb) in Google Colab to repeat it.

## Tests

```
python -m pip install -r requirements-dev.txt
python -m pytest
```

They include the guide's six app tests and, if Google Chrome is installed, a run of the real app with a
simulated webcam.

## Using it responsibly

- Tell people before you switch the camera on.
- It counts people and never works out who they are.
- **Blur heads** hides the head of everyone the model may have seen, and every part of the picture it has not looked
  at. Somebody the model misses completely stays visible, so do not rely on it where blurring is a legal duty.
- No picture or video is kept. An uploaded clip is deleted once it has been counted. The CSV holds numbers only.
- Alerts ask a person to check. Do not use them alone for decisions about people or safety.

## Licence and sources

AGPL-3.0, because the project builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
Also used: [RF-DETR](https://github.com/roboflow/rf-detr) (Apache-2.0), [OpenVINO](https://github.com/openvinotoolkit/openvino)
(Apache-2.0), [supervision](https://github.com/roboflow/supervision) (MIT), [trackers](https://github.com/roboflow/trackers)
(Apache-2.0), [streamlit-webrtc](https://github.com/whitphx/streamlit-webrtc) (MIT).
Training cards: [MIDV-2020](https://arxiv.org/abs/2107.00396) mock documents (CC BY-SA 2.5), faces by
[Generated Photos](https://generated.photos). Photos and labels for tests and word vectors:
[COCO](https://cocodataset.org) and [LVIS](https://www.lvisdataset.org) (labels CC BY 4.0),
[Open Images](https://storage.googleapis.com/openimages/web/index.html) (labels CC BY 4.0) and Wikimedia Commons
([list with licences](training/marker_photos.json)). [YOLOE](https://docs.ultralytics.com/models/yoloe/) by Ultralytics (AGPL-3.0).
