"""
마법 포탈 (Magic Portal)
검지만 펴서 허공에 동그라미를 그리면, 그 자리에 불꽃 고리 포탈이 열리고 안쪽에 다른 세계(이미지)가 보인다.
손바닥을 펴고 있으면 포탈이 커지고, 주먹을 쥐면 닫힌다.
손 인식(MediaPipe)부터 효과까지 전부 Jetson 안에서 실시간 처리.

키보드 (영상 창 클릭 후): q 종료 / n 다른 세계로 바꾸기 / o 가운데에 바로 열기 / c 닫기
                          d 인식 표시 / s 저장 / m 좌우 반전
실행: python my_code/portal.py  (venv를 안 켜도 자동으로 venv 파이썬으로 실행됨)
"""
import os
import sys
from pathlib import Path

# 가상환경 밖에서 실행해도 (VS Code ▶ 버튼, venv 안 켠 터미널) 자동으로 venv 파이썬으로 다시 실행
VENV_PY = Path.home() / "vision-llm/.venv/bin/python"
if sys.prefix == sys.base_prefix and VENV_PY.exists():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parents[1]   # 저장소 최상위 폴더 (my_code의 한 단계 위)
HAND_MODEL = BASE_DIR / "src/models/MediaPipe/hand_landmarker.task"
OUTPUT_DIR = BASE_DIR / "src/output"
SCENES = ["city.png", "sky.png", "seagull.jpg", "1665_Girl_with_a_Pearl_Earring.jpg"]   # src/images 안의 실습 이미지

PIPELINE = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

FRAME_W, FRAME_H = 640, 360
FLIP_VERTICAL = True     # meow.py처럼 카메라 영상이 뒤집혀 있으면 True
MIRROR = False           # 좌우 반전 추가 여부 (실행 중 m 키로 전환)

TRAIL_SEC = 2.0          # 손끝 궤적을 기억하는 시간
MIN_POINTS = 12
MIN_RADIUS = 30          # 이보다 작은 원은 무시 (px)
ROUNDNESS = 0.30         # 반지름 표준편차 / 평균 이 이보다 작아야 원
MIN_TURN = 1.7 * np.pi   # 중심을 이만큼(약 306도) 이상 돌아야 원
MAX_RADIUS = 170
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))   # (끝, 둘째 마디) 검지, 중지, 약지, 소지


def fingers_up(pts):
    """검지~소지 펴짐 여부 (손목에서 손끝이 둘째 마디보다 충분히 멀면 펴진 것)"""
    wrist = pts[0]
    return [bool(np.linalg.norm(pts[t] - wrist) > np.linalg.norm(pts[p] - wrist) * 1.15) for t, p in FINGERS]


def gesture(pts):
    up = fingers_up(pts)
    if up == [True, False, False, False]:
        return "POINT"
    if all(up):
        return "PALM"
    if not any(up):
        return "FIST"
    return "OTHER"


def find_circle(points):
    """궤적이 원이면 (중심, 반지름), 아니면 None
    1) 중심 = 점들의 평균  2) 반지름이 고른지(둥근지)  3) 중심을 한 바퀴 가까이 돌았는지"""
    if len(points) < MIN_POINTS:
        return None
    pts = np.asarray(points, np.float32)
    center = pts.mean(axis=0)
    r = np.linalg.norm(pts - center, axis=1)
    if r.mean() < MIN_RADIUS or r.std() / r.mean() > ROUNDNESS:
        return None
    ang = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    d = np.diff(ang)
    d = (d + np.pi) % (2 * np.pi) - np.pi      # -180~180도로 맞춰서 각도가 넘어가는 곳 처리
    if abs(d.sum()) < MIN_TURN:
        return None
    return center, float(r.mean())


def load_scenes():
    scenes = []
    for name in SCENES:
        img = cv2.imread(str(BASE_DIR / "src/images" / name))
        if img is not None:
            scenes.append(cv2.resize(img, (FRAME_W, FRAME_H)))
    if not scenes:   # 이미지가 없으면 우주 같은 그라데이션으로 대신
        y = np.linspace(0, 1, FRAME_H)[:, None, None]
        scenes.append((np.array([90, 20, 40]) * (1 - y) + np.array([20, 0, 10]) * y).astype(np.uint8)
                      * np.ones((1, FRAME_W, 1), np.uint8))
    return scenes


class Portal:
    def __init__(self):
        self.center = None
        self.radius = 0.0       # 지금 보이는 반지름
        self.target = 0.0       # 목표 반지름 (열리면 커지고, 닫히면 0)
        self.spin = 0.0
        self.rng = np.random.default_rng()
        self.sparks = []        # [x, y, vx, vy, life]

    @property
    def is_open(self):
        return self.center is not None and self.target > 0

    def open(self, center, radius):
        self.center = np.asarray(center, np.float32)
        self.target = float(np.clip(radius, MIN_RADIUS, MAX_RADIUS))
        self.radius = 5.0

    def close(self):
        self.target = 0.0

    def update(self, dt):
        if self.center is None:
            return
        self.radius += (self.target - self.radius) * min(1.0, dt * 6)
        self.spin += dt * 4
        if self.target == 0 and self.radius < 3:
            self.center = None
            return
        # 고리를 따라 접선 방향으로 튀어나가는 불꽃
        n = int(self.radius * 0.5)
        ang = self.rng.uniform(0, 2 * np.pi, n)
        for a in ang:
            pos = self.center + np.array([np.cos(a), np.sin(a)]) * self.radius
            tangent = np.array([-np.sin(a), np.cos(a)])
            v = tangent * self.rng.uniform(60, 160) + np.array([np.cos(a), np.sin(a)]) * self.rng.uniform(0, 40)
            self.sparks.append([pos[0], pos[1], v[0], v[1], self.rng.uniform(0.2, 0.5)])

    def draw(self, frame, scene, dt):
        # 1. 안쪽: 다른 세계 (원 마스크로 합성)
        if self.center is not None and self.radius > 2:
            mask = np.zeros(frame.shape[:2], np.uint8)
            cv2.circle(mask, tuple(self.center.astype(int)), int(self.radius), 255, -1, cv2.LINE_AA)
            frame = np.where(mask[:, :, None] > 0, scene, frame)

        # 2. 불꽃 고리와 불꽃 파티클 (따로 그린 뒤 빛 번짐과 함께 더하기)
        layer = np.zeros_like(frame)
        if self.center is not None and self.radius > 2:
            c, r = tuple(self.center.astype(int)), int(self.radius)
            cv2.circle(layer, c, r, (0, 140, 255), 6, cv2.LINE_AA)
            cv2.circle(layer, c, r, (120, 230, 255), 2, cv2.LINE_AA)
            for k in range(3):   # 돌아가는 룬 고리 (호 조각)
                start = np.degrees(self.spin) * (1 if k % 2 else -1) + k * 120
                cv2.ellipse(layer, c, (r + 10 + 4 * k, r + 10 + 4 * k), start, 0, 70, (0, 200, 255), 2, cv2.LINE_AA)
        alive = []
        for p in self.sparks:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] += 200 * dt
            p[4] -= dt
            if p[4] > 0:
                t = min(1.0, p[4] / 0.5)
                color = (int(60 * t), int(120 + 120 * t), 255)
                cv2.circle(layer, (int(p[0]), int(p[1])), 2, color, -1, cv2.LINE_AA)
                alive.append(p)
        self.sparks = alive[-1500:]
        if layer.any():
            frame = cv2.add(frame, cv2.GaussianBlur(layer, (0, 0), 6))
            frame = cv2.add(frame, layer)
        return frame


def draw_trail(frame, trail):
    pts = [p for _, p in trail]
    for i in range(1, len(pts)):
        k = i / len(pts)
        cv2.line(frame, tuple(pts[i - 1].astype(int)), tuple(pts[i].astype(int)),
                 (int(40 * k), int(160 * k + 60), 255), max(1, int(5 * k)), cv2.LINE_AA)


def main():
    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ))
    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)

    scenes = load_scenes()
    scene_idx = 0
    portal = Portal()
    trail = deque()            # (시간, 손끝 좌표)
    mirror, debug = MIRROR, False
    last_ts, fps, t_prev = 0, 0.0, time.monotonic()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("카메라 프레임을 받지 못했습니다. 다른 카메라 프로그램을 끄거나 nvargus-daemon을 재시작하세요.")
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            mirror = not mirror
        elif key == ord("d"):
            debug = not debug
        elif key == ord("n"):
            scene_idx = (scene_idx + 1) % len(scenes)
        elif key == ord("o"):
            portal.open((FRAME_W / 2, FRAME_H / 2), 100)
        elif key == ord("c"):
            portal.close()

        if FLIP_VERTICAL:
            frame = cv2.flip(frame, 0)
        if mirror:
            frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        now = time.monotonic()
        dt = min(now - t_prev, 0.1)
        t_prev = now

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(int(now * 1000), last_ts + 1)
        last_ts = ts
        result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

        g = "NONE"
        if result.hand_landmarks:
            pts = np.array([[lm.x * FRAME_W, lm.y * FRAME_H] for lm in result.hand_landmarks[0]], np.float32)
            g = gesture(pts)

            # 1. 검지로 원 그리기 → 포탈 열기
            if g == "POINT" and not portal.is_open:
                trail.append((now, pts[8]))
                found = find_circle([p for _, p in trail])
                if found is not None:
                    portal.open(*found)
                    trail.clear()
            # 2. 손바닥 펴면 커지고, 주먹 쥐면 닫힘
            elif g == "PALM" and portal.is_open:
                portal.target = min(MAX_RADIUS, portal.target + 80 * dt)
            elif g == "FIST" and portal.is_open:
                portal.close()

            if debug:
                for p in pts:
                    cv2.circle(frame, tuple(p.astype(int)), 2, (0, 255, 255), -1)
        if g != "POINT":
            trail.clear()
        while trail and now - trail[0][0] > TRAIL_SEC:
            trail.popleft()

        portal.update(dt)
        frame = portal.draw(frame, scenes[scene_idx], dt)
        draw_trail(frame, trail)

        if portal.is_open:
            msg = "Open palm: bigger / Fist: close"
        else:
            msg = "Draw a circle with your index finger"
        fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6))
        cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        info = f"{fps:4.1f} fps" + (f"  {g}" if debug else "")
        cv2.putText(frame, info, (10, FRAME_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("Magic Portal", frame)

        if key == ord("s"):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUTPUT_DIR / f"portal_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), frame)
            print(f"저장: {path}")

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
