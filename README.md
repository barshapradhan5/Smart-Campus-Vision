# Smart Campus Vision

A live dashboard that finds and counts everyday objects on a webcam, shows how full a room is, and warns
when something is left behind. Built for the NVIDIA AI Vision Challenge student project.

**Try it online: [smart-campus-vision-barsha.streamlit.app](https://smart-campus-vision-barsha.streamlit.app)**
The free server handles photos and short clips. For live video, start the app on your own laptop.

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

## What it does

| Page | Use |
|---|---|
| Live | Boxes, names, scores, counts, frame rate, room use, left-behind and chosen-object alerts |
| Photo | The same for one picture; also the backup when live video cannot connect |
| Video file | Counts objects in a short clip |
| Region | Click the corners of a desk or area so only objects inside it count |
| History | Counts over time as a chart and a CSV file |
| Experiments | Records 10 seconds and reports how often an object was found |

## How it works

```
webcam -> newest picture -> crop to region -> model -> track -> steady counts -> dashboard
```

- **The model can be changed at any time.** YOLO26s is the default. With `model: auto` in `config.yaml` the app
  times each model on your computer and keeps the most accurate one that can follow live video.
- **One thing, one name.** If the model hesitates between "dog" and "cat", the object is counted once.
- **It uses Intel graphics.** No NVIDIA card is needed. OpenVINO runs the model on the graphics chip built
  into most Intel laptops, and falls back to the CPU.
- **Counts stay steady.** An object that is briefly hidden keeps its number and its count.
- **It never falls behind.** If the model is busy, older pictures are skipped.

## Models

Measured on an Intel i7-1355U laptop. Details and how to repeat it: [docs/BENCHMARK.md](docs/BENCHMARK.md).
The same models on a real desk: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

| Model | Objects found | Overlapped objects found | Time per picture |
|---|---|---|---|
| YOLO11n (the guide's model) | 40.8% | 26.0% | 13 ms |
| **YOLO26s** (default) | 49.1% | 33.7% | 16 ms |
| YOLO26m | 53.1% | 40.4% | 22 ms |
| RF-DETR Small (for photos) | 57.5% | 46.8% | 75 ms |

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
[Generated Photos](https://generated.photos). Test photos: [COCO](https://cocodataset.org) (labels CC BY 4.0).
