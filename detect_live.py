from collections import Counter
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")        # downloads on first run
camera = cv2.VideoCapture(0)

while camera.isOpened():
    ok, frame = camera.read()
    if not ok:
        break

    result = model(frame, conf=0.5, verbose=False)[0]
    names = [result.names[int(c)] for c in result.boxes.cls]
    counts = Counter(names)

    view = result.plot()          # draws boxes, names and scores
    summary = "  ".join(f"{n}: {q}" for n, q in counts.items())
    cv2.putText(view, summary, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (237, 58, 124), 2)

    cv2.imshow("Smart Campus Vision - press Q to quit", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
