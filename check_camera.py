import cv2

camera = cv2.VideoCapture(0)      # 0 = first webcam
ok, frame = camera.read()
camera.release()

if ok:
    height, width = frame.shape[:2]
    cv2.imwrite("camera_test.jpg", frame)
    print(f"PASS: camera works at {width} x {height}")
else:
    print("FAIL: no image. Close other camera apps or try index 1.")
