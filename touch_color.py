"""
터치하면 색이 바뀌는 공 (Section 2 Project)
초록 공을 검출하고, 손가락 끝이 공에 닿을 때마다 공 영역의 색상(H)을 돌린다.
모든 처리를 Jetson 안에서 실시간으로 한다 (영상을 밖으로 보내지 않음).
실행: venv 켜고 python touch_color.py / 종료: 영상 창에서 q
"""
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 이 파일 위치 기준으로 모델을 찾아서, 어느 폴더에서 실행해도 동작
MODEL_PATH = Path(__file__).resolve().parent / "src/models/MediaPipe/hand_landmarker.task"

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

# 초록 LAB lower/upper range (노트북 #255)
green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)

HUE_STEP = 30                       # 한 번 터치할 때 돌릴 H 값 (OpenCV uint8 기준 0~179, 30 = 60도)
MIN_BALL_AREA = 300                 # 이보다 작은 외곽선은 노이즈로 봄
FINGER_TIPS = (4, 8, 12, 16, 20)    # 손가락 끝 landmark index

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
    num_hands=2,
)
hand_detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

hue_shift = 0          # 지금까지 돌린 H 값
touch_count = 0        # 터치 횟수
was_touching = False   # 직전 프레임에 닿아 있었는지

while True:
    ret, frame = cap.read()

    if not ret:
        print("카메라 프레임을 받지 못했습니다. 다른 카메라 프로그램을 끄거나 nvargus-daemon을 재시작하세요.")
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame = cv2.flip(frame, 0)               # meow.py와 같은 방향
    frame = cv2.resize(frame, (640, 360))    # 처리 속도를 위해 축소
    h, w = frame.shape[:2]

    # TODO 1: 전처리 (LAB 변환 + L 채널 CLAHE)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lab = cv2.merge((clahe.apply(l), a, b))

    # TODO 2: 초록 공 마스크 (inRange + Opening/Closing)
    mask = cv2.inRange(lab, green_lower, green_upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    # TODO 3: 가장 큰 외곽선 = 공, 공 영역 마스크와 외접원 구하기
    ball_mask = np.zeros_like(mask)
    ball = None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > MIN_BALL_AREA:
            cv2.drawContours(ball_mask, [largest], -1, 255, thickness=cv2.FILLED)
            (x, y), r = cv2.minEnclosingCircle(largest)
            ball = (int(x), int(y), int(r))

    # TODO 4: 손 인식 후 손가락 끝 픽셀 좌표 구하기
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    tips = [(int(hand[i].x * w), int(hand[i].y * h))
            for hand in result.hand_landmarks for i in FINGER_TIPS]

    # TODO 5: 손가락 끝이 공 원 안에 있으면 터치 (새로 닿은 순간에만 색 변경)
    touching = False
    if ball is not None:
        bx, by, br = ball
        touching = any((tx - bx) ** 2 + (ty - by) ** 2 < br ** 2 for tx, ty in tips)
    if touching and not was_touching:
        hue_shift = (hue_shift + HUE_STEP) % 180
        touch_count += 1
    was_touching = touching

    # TODO 6: 공 영역만 H를 hue_shift만큼 돌려서 색 바꾸기
    if hue_shift != 0 and ball is not None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hch, s, v = cv2.split(hsv)
        hch = ((hch.astype(np.int16) + hue_shift) % 180).astype(np.uint8)
        recolored = cv2.cvtColor(cv2.merge((hch, s, v)), cv2.COLOR_HSV2BGR)
        frame = np.where(ball_mask[:, :, None] == 255, recolored, frame)

    # TODO 7: 결과 overlay (공 테두리, 손가락 끝, 터치 횟수)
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
