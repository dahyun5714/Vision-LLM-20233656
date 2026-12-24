import os
import sys
from pathlib import Path

# 가상환경 밖에서 실행해도 (VS Code ▶ 버튼, venv 안 켠 터미널) 자동으로 venv 파이썬으로 다시 실행
VENV_PY = Path.home() / "vision-llm/.venv/bin/python"
if sys.prefix == sys.base_prefix and VENV_PY.exists():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


ROOT = Path(__file__).resolve().parents[1]   # 저장소 최상위 폴더 (my_code의 한 단계 위)
MODEL_PATH = ROOT / "src/models/MediaPipe/hand_landmarker.task"

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)

HUE_STEP = 30                      
MIN_BALL_AREA = 300                 
FINGER_TIPS = (4, 8, 12, 16, 20)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
    num_hands=4,
)
hand_detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

hue_shift = 0
touch_count = 0
was_touching = False

while True:
    ret, frame = cap.read()

    if not ret:
        print("NOooNONOO")
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame = cv2.flip(frame, 0)
    frame = cv2.resize(frame, (640, 360))
    h, w = frame.shape[:2]

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l , a ,b = cv2.split(lab)
    lab = cv2.merge((clahe.apply(l),a, b))

    mask = cv2.inRange(lab, green_lower, green_upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    ball_mask = np.zeros_like(mask)
    ball = None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > MIN_BALL_AREA:
            cv2.drawContours(ball_mask, [largest], -1, 255, thickness=cv2.FILLED)
            (x, y), r = cv2.minEnclosingCircle(largest)
            ball = (int(x), int(y), int(r))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    tips = [(int(hand[i].x * w), int(hand[i].y * h))
            for hand in result.hand_landmarks for i in FINGER_TIPS]
    
    touching = False
    if ball is not None:
        bx, by, br = ball
        touching = any((tx - bx) ** 2 + (ty - by) ** 2 < br ** 2 for tx, ty in tips)
    if touching and not was_touching:
        hue_shift = (hue_shift + HUE_STEP) % 180
        touch_count += 1
    was_touching = touching

    if hue_shift != 0 and ball is not None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hch, s, v = cv2.split(hsv)
        hch = ((hch.astype(np.int16) + hue_shift) % 180).astype(np.uint8)
        recolored = cv2.cvtColor(cv2.merge((hch, s, v)), cv2.COLOR_HSV2BGR)
        frame = np.where(ball_mask[:, :, None] == 255, recolored, frame)

    if ball is not None:
        ring_color = (0, 0, 255) if touching else (255, 255, 255)
        cv2.circle(frame, (ball[0], ball[1]), ball[2], ring_color, 2)
    for tip in tips:
        cv2.circle(frame, tip, 5, (0, 255, 255), -1)
    cv2.putText(frame, f"Touches: {touch_count}  Hue +{hue_shift * 2} deg", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Touch Color Ball", frame)

hand_detector.close()
cap.release()
cv2.destroyAllWindows()
