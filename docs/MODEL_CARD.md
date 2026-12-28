# Model card

| | |
|---|---|
| Purpose | Finding and counting everyday objects in classrooms and offices, live |
| Not for | Identifying people, or any decision about people or safety without a person checking |
| Models | YOLO11n/s, YOLO26n/s/m, YOLOE-11s, YOLOv8s Open Images (Ultralytics, AGPL-3.0); RF-DETR Small (Roboflow, Apache-2.0) |
| Trained on | COCO 2017 with 80 object types (YOLOE and Open Images: larger collections), by the model authors |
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

## The campus list

YOLOE-11s finds objects by comparing them with words. It gets 47 names here: 28 everyday objects and 19 more, such as
pen, marker, ID card, calculator, projector and whiteboard.

- **Method:** the model is frozen. Only the 47 word vectors (512 numbers each) are learned, starting from the original
  words. A pull towards the original word keeps names with few examples from drifting away.
- **Photos:** 1,427 from COCO and LVIS, 101 close-ups of pens from Open Images, 24 of markers from Wikimedia Commons and
  500 with mock ID cards. Open Images calls markers "pen"; those were sorted out by eye.
- **One thing, one name:** where one object is, all other names count as wrong. Without this rule 98% of the ID cards were
  shown as "book", because nothing had told the model that a card is not a book.
- **Scores:** lowered per name until at most 5 of 100 desk photos without the object show it at 0.50.

| Shown under the right name at slider 0.50 | Original words | Learned words | With YOLO26s (default) |
|---|---|---|---|
| ID card, 200 photos of two new designs | 3% * | 94% | 100% |
| Pen, 31 new close-up photos | 6% * | 74% | 71% |
| Marker, 5 new close-up photos | not measured | 60% | 60% |

\* Per object and at lower scores, so if anything too generous.

**How the two models are combined.** YOLO26s gets a head start of 0.3 on everyday objects: in a picture of our own desk
the campus list called a steel bottle a marker with 0.63, while YOLO26s said bottle with 0.47. Bottle wins. A head start
is not a veto: a weak guess such as "cell phone" with 0.36 cannot block a pen with 0.86. There is no head start for
mistakes that were measured, such as "book" for an ID card or "knife" for a pen.

**What it gets wrong**

- A real knife or toothbrush may be called a pen. The campus list says so for 39% of knives and 28% of toothbrushes.
  Choose **YOLO26s (fast)** where these matter.
- One pen held close is counted as exactly one in 62% of 88 photos; before partial boxes were joined it was 31%.
- Some settings were compared on the same test photos, so results on your own objects may be a little lower.

## Known limits

- Small and distant objects are often missed by every model. Stay within about two metres.
- A partly hidden object may lose its name; a fully hidden one is only remembered for a second or two.
- The ID card test photos are European designs. Try your own (dummy) campus card before relying on it.
