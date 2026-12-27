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

| Version | AP50 | Cards found | Correct when it says "ID card" | False alarms on 150 photos without a card |
|---|---|---|---|---|
| YOLO26s, short trial on a laptop CPU (3 passes over 40% of the photos) | 0.988 | 94.5% | 97.7% | 9 |
| YOLO26m, full training on Colab | | | | |
| YOLO26s, full training on Colab | | | | |

The joined model kept 100% of the original model's detections in a check on 80 photos, and needs about 4 ms
more per picture. The trial never saw the photos without a card, which explains most of its false alarms.

## Known limits

- Small and distant objects are often missed by every model. Stay within about two metres.
- A partly hidden object may lose its name; a fully hidden one is only remembered for a second or two.
- The ID card test photos are European designs. Try your own (dummy) campus card before relying on it.
