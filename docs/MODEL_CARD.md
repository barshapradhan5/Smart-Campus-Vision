# Model card

| | |
|---|---|
| Purpose | Finding and counting everyday objects in classrooms and offices, live |
| Not for | Identifying people, or any decision about people or safety without a person checking |
| Models | YOLO11n, YOLO26n/s/m (Ultralytics, AGPL-3.0); RF-DETR Small (Roboflow, Apache-2.0) |
| Trained on | COCO 2017, 80 object types, by the model authors |
| Changes made here | YOLO26 models stored in 8 bits, tuned on 300 COCO training photos |

## The 81st object: ID card

- **Method:** the original YOLO26 body and head are frozen. A second head is trained for the ID card and joined on.
- **Training photos:** 269 photos of mock ID cards (MIDV-2020), about 2,240 desk photos with a pasted mock or
  made-up card, and 400 photos without a card.
- **Test photos:** 200 real photos of two card designs that were never used in training.
- **Privacy:** every card is a mock-up and every face is computer-generated. No real document was used.

### Results

The finished 8-bit models, tested on photos that were never used in training.

| Version | Card limit | Cards found, of 200 | False "ID card" on photos without a card |
|---|---|---|---|
| YOLO26s, short trial on a laptop CPU | 0.50 | 94.0% | 9 of 150 |
| YOLO26s, full training on Google Colab | 0.50 | 99.0% | 13 of 150 |
| **YOLO26s, full training, stricter limit (included)** | 0.70 | 96.0% | 3 of 75 |
| YOLO26m, full training, stricter limit | 0.70 | 99.5% | 4 of 75 |

Scores by Ultralytics on Google Colab (NVIDIA L4), before the conversion to 8 bits, on the same 200 photos:

| Version | AP50 | Cards found | Correct when it says "ID card" |
|---|---|---|---|
| YOLO26s, short trial on a laptop CPU | 0.988 | 94.5% | 97.7% |
| **YOLO26s, full training** | 0.998 | 98.0% | 98.5% |
| YOLO26m, full training | 0.996 | 98.0% | 99.1% |

- **Why a stricter limit?** The full training found more cards but also raised more false alarms. The limit was chosen
  on 95 validation photos and half of the photos without a card: 0.70 is the lowest one without a false alarm there.
  The table shows the results on the 200 test photos and the other half.
- **Why not YOLO26m?** It found the most cards, but in a picture from our own room it called a phone an ID card (0.87).
- **The first 80 objects did not get worse:** YOLO26s gave 236 detections on 38 photos, and all 236 were still there
  after the ID card was added.

## Known limits

- Small and distant objects are often missed by every model. Stay within about two metres.
- A partly hidden object may lose its name; a fully hidden one is only remembered for a second or two.
- The ID card test photos are European designs. Try your own (dummy) campus card before relying on it.
