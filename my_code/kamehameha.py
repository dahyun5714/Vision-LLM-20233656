"""
에네르기파 (Kamehameha)
두 손을 가까이 모으면 손 사이에 파란 에너지 구가 모이고 (KA-ME-HA-ME...),
충분히 모인 상태에서 양손을 카메라 쪽으로 쭉 밀면 "HA!!!" 하고 에너지파가 발사된다.
손 인식(MediaPipe)부터 효과까지 전부 Jetson 안에서 실시간 처리.

키보드 (영상 창 클릭 후): q 종료 / f 바로 발사 / d 인식 표시 / s 저장 / m 좌우 반전
실행: python my_code/kamehameha.py  (venv를 안 켜도 자동으로 venv 파이썬으로 실행됨)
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

HANDS_CLOSE = 1.8        # 두 손바닥 중심 거리 / 손 크기 가 이보다 작으면 "모음"
CHARGE_SEC = 1.2         # 최대 충전까지 걸리는 시간
MIN_CHARGE = 0.5         # 이만큼 이상 모여야 발사 가능
PUSH_RATIO = 1.18        # PUSH_WINDOW 사이에 손이 이 배 이상 커지면 "카메라 쪽으로 밀기"
PUSH_WINDOW = 0.35
BEAM_SEC = 1.1

ENERGY_OUTER = (255, 140, 30)    # BGR: 파랑
ENERGY_MID = (255, 210, 120)     # 하늘색
WHITE = (255, 255, 255)
PALM = (0, 5, 9, 13, 17)


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float32) - np.asarray(b, np.float32)))


def palm_center(pts):
    return pts[list(PALM)].mean(axis=0)


def hand_size(pts):
    return max(dist(pts[0], pts[9]), 1.0)


class Charger:
    """두 손 모으기 → 충전, 충전 중 손이 빠르게 커지면(카메라 쪽으로 밀면) 발사"""

    def __init__(self):
        self.charge = 0.0
        self.pos = None
        self.size = 40.0
        self.history = deque()     # (시간, 두 손 평균 크기)

    def update(self, hands, now, dt):
        """hands: 손 landmark 배열 목록. 발사하면 (위치, 세기) 반환"""
        together = False
        if len(hands) >= 2:
            a, b = hands[0], hands[1]
            hs = (hand_size(a) + hand_size(b)) / 2
            ca, cb = palm_center(a), palm_center(b)
            together = dist(ca, cb) / hs < HANDS_CLOSE
        if not together:
            self.charge = max(0.0, self.charge - dt * 1.5)   # 손을 떼면 에너지가 흩어짐
            self.history.clear()
            return None

        mid = (ca + cb) / 2
        self.pos = mid if self.pos is None else 0.5 * mid + 0.5 * self.pos
        self.size = hs
        self.charge = min(1.0, self.charge + dt / CHARGE_SEC)

        self.history.append((now, hs))
        while self.history and now - self.history[0][0] > PUSH_WINDOW:
            self.history.popleft()
        smallest = min(s for _, s in self.history)
        if self.charge >= MIN_CHARGE and hs / smallest >= PUSH_RATIO:
            return self.fire()
        return None

    def fire(self):
        if self.pos is None:
            return None
        shot = (self.pos.copy(), max(self.charge, MIN_CHARGE))
        self.charge = 0.0
        self.history.clear()
        return shot


class EnergyBall:
    """충전 중 손 사이에 보이는 에너지 구: 맥동, 번개, 빨려 들어가는 입자"""

    def __init__(self):
        self.rng = np.random.default_rng()
        self.inflow = []    # [x, y, 목표x, 목표y, 속도]

    def draw(self, layer, pos, charge, hand_sz, t):
        if charge <= 0.01 or pos is None:
            self.inflow.clear()
            return
        r = hand_sz * (0.12 + 0.45 * charge) * (1 + 0.08 * np.sin(t * 25))
        c = tuple(int(v) for v in pos)
        cv2.circle(layer, c, int(r * 1.35), ENERGY_OUTER, -1, cv2.LINE_AA)
        cv2.circle(layer, c, int(r), ENERGY_MID, -1, cv2.LINE_AA)
        cv2.circle(layer, c, int(r * 0.5), WHITE, -1, cv2.LINE_AA)
        # 번개
        for _ in range(2 + int(4 * charge)):
            ang = self.rng.uniform(0, 2 * np.pi)
            p = np.array(pos, np.float32)
            for k in range(5):
                step = r * 0.35
                ang += self.rng.uniform(-0.7, 0.7)
                q = p + np.array([np.cos(ang), np.sin(ang)]) * step
                cv2.line(layer, tuple(p.astype(int)), tuple(q.astype(int)), (255, 240, 200), 1, cv2.LINE_AA)
                p = q
        # 바깥에서 빨려 들어가는 입자
        for _ in range(int(3 + 6 * charge)):
            ang = self.rng.uniform(0, 2 * np.pi)
            start = np.array(pos) + np.array([np.cos(ang), np.sin(ang)]) * r * 3.2
            self.inflow.append([start[0], start[1], self.rng.uniform(0.15, 0.3)])
        alive = []
        for p in self.inflow:
            p[0] += (pos[0] - p[0]) * p[2]
            p[1] += (pos[1] - p[1]) * p[2]
            if dist(p[:2], pos) > r * 0.6:
                cv2.circle(layer, (int(p[0]), int(p[1])), 2, ENERGY_MID, -1, cv2.LINE_AA)
                alive.append(p)
        self.inflow = alive[-300:]


class Beam:
    """발사: 공 위치에서 화면 전체로 터져 나오는 에너지파 (카메라 쪽으로 날아오는 느낌)"""

    def __init__(self, origin, power, rng):
        self.o = np.asarray(origin, np.float32)
        self.power = power
        self.age = 0.0
        self.angles = rng.uniform(0, 2 * np.pi, 48)
        self.offsets = rng.uniform(0, 1, 48)

    @property
    def done(self):
        return self.age > BEAM_SEC

    def draw(self, layer, dt):
        self.age += dt
        k = self.age / BEAM_SEC
        diag = np.hypot(FRAME_W, FRAME_H)
        grow = min(self.age / 0.3, 1.0)
        fade = 1.0 if k < 0.55 else max(0.0, 1 - (k - 0.55) / 0.45)
        R = int(20 + diag * 0.38 * (1 - (1 - grow) ** 3) * (0.6 + 0.4 * self.power))   # 화면을 다 덮지 않게
        c = tuple(self.o.astype(int))
        col = lambda base: tuple(int(v * fade) for v in base)
        cv2.circle(layer, c, R, col((150, 80, 15)), -1, cv2.LINE_AA)
        cv2.circle(layer, c, int(R * 0.7), col((210, 160, 80)), -1, cv2.LINE_AA)
        cv2.circle(layer, c, int(R * 0.4), col(WHITE), -1, cv2.LINE_AA)
        # 방사형 집중선
        for ang, off in zip(self.angles, self.offsets):
            r1 = (0.25 + ((off + self.age * 2.5) % 1.0)) * diag * 0.5
            r2 = r1 + diag * 0.25
            d = np.array([np.cos(ang), np.sin(ang)])
            p1, p2 = self.o + d * r1, self.o + d * r2
            cv2.line(layer, tuple(p1.astype(int)), tuple(p2.astype(int)), col((200, 170, 120)), 2, cv2.LINE_AA)

    def draw_text(self, frame):
        """HA!!! 글자는 빔을 합성한 뒤 맨 위에 테두리와 함께 그림 (하얀 빔에 묻히지 않게)"""
        k = self.age / BEAM_SEC
        if k < 0.8:
            scale = 1.5 + 1.5 * k
            (tw, th), _ = cv2.getTextSize("HA!!!", cv2.FONT_HERSHEY_DUPLEX, scale, 4)
            org = (FRAME_W // 2 - tw // 2, FRAME_H // 2 + th // 2)
            cv2.putText(frame, "HA!!!", org, cv2.FONT_HERSHEY_DUPLEX, scale, (120, 40, 0), 10, cv2.LINE_AA)
            cv2.putText(frame, "HA!!!", org, cv2.FONT_HERSHEY_DUPLEX, scale, (60, 230, 255), 4, cv2.LINE_AA)


def chant(charge):
    """충전 정도에 따라 KA-ME-HA-ME 글자"""
    words = ["KA", "ME", "HA", "ME"]
    n = min(len(words), int(charge * 4.999) + 1) if charge > 0.02 else 0
    return "-".join(words[:n]) + ("..." if n else "")


def main():
    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ))
    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)

    rng = np.random.default_rng()
    charger, ball = Charger(), EnergyBall()
    beams = []
    shake, flash = 0.0, 0.0
    mirror, debug = MIRROR, False
    shots = 0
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
        hands = [np.array([[lm.x * FRAME_W, lm.y * FRAME_H] for lm in h], np.float32) for h in result.hand_landmarks]

        # 1. 충전과 발사 판정
        shot = charger.update(hands, now, dt)
        if key == ord("f"):
            if charger.pos is None:
                charger.pos = np.array([FRAME_W / 2, FRAME_H / 2], np.float32)
            charger.charge = max(charger.charge, MIN_CHARGE)
            shot = charger.fire()
        if shot is not None:
            beams.append(Beam(shot[0], shot[1], rng))
            shake, flash = 18.0, 0.5
            shots += 1

        # 2. 화면 흔들림
        if shake > 0.5:
            dx, dy = rng.uniform(-shake, shake, 2)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            frame = cv2.warpAffine(frame, M, (FRAME_W, FRAME_H), borderMode=cv2.BORDER_REFLECT)
        shake *= 0.86 ** (dt * 30)

        # 3. 에너지 구와 빔을 따로 그린 뒤 빛 번짐과 함께 더하기
        layer = np.zeros_like(frame)
        ball.draw(layer, charger.pos, charger.charge, charger.size, now)
        for b in beams:
            b.draw(layer, dt)
        beams = [b for b in beams if not b.done]
        if layer.any():
            frame = cv2.add(frame, cv2.GaussianBlur(layer, (0, 0), 10) // 2)
            frame = cv2.add(frame, layer)
        for b in beams:
            b.draw_text(frame)

        if flash > 0.02:
            frame = cv2.addWeighted(frame, 1 - flash, np.full_like(frame, 255), flash, 0)
        flash *= 0.8 ** (dt * 30)

        # 4. 글자와 안내
        text = chant(charger.charge)
        if text and not beams:
            cv2.putText(frame, text, (10, 70), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 230, 120), 3, cv2.LINE_AA)
        if debug:
            for h in hands:
                for p in h:
                    cv2.circle(frame, tuple(p.astype(int)), 2, (0, 255, 255), -1)
            cv2.putText(frame, f"hands {len(hands)}  charge {charger.charge:.2f}", (10, FRAME_H - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6))
        cv2.putText(frame, f"Bring hands together, then push!  x{shots}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"{fps:4.1f} fps", (10, FRAME_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("Kamehameha", frame)

        if key == ord("s"):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUTPUT_DIR / f"kamehameha_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), frame)
            print(f"저장: {path}")

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
