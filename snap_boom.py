"""
손가락 스냅 펑! (Snap Boom)
엄지와 중지로 "딱" 스냅하면 그 자리에서 불꽃, 충격파, 섬광, 화면 흔들림과 함께 펑 터진다.
손 인식(MediaPipe)부터 효과까지 전부 Jetson 안에서 실시간 처리.

스냅 판정: 엄지 끝(4)과 중지 끝(12)이 붙어 있다가 → 0.3초 안에 확 벌어지면서 중지가 접히면 스냅
키보드 (영상 창 클릭 후): q 종료 / b 테스트로 터뜨리기 / d 판정 값 표시 / s 저장 / m 좌우 반전
실행: venv 켜고 python snap_boom.py
"""
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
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

PINCH_ON = 0.25          # 엄지-중지 거리 / 손 크기 가 이보다 작으면 "붙음"
RELEASE_OFF = 0.50       # 이보다 커지면 "떨어짐"
PINCH_FRAMES = 2         # 붙음이 이 프레임 이상 이어져야 스냅 준비
SNAP_WINDOW = 0.30       # 붙음 → 떨어짐이 이 시간 안이면 스냅
COOLDOWN = 0.5           # 한 번 터진 뒤 다음 스냅까지 최소 시간


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float32) - np.asarray(b, np.float32)))


class SnapDetector:
    """손 하나(왼손/오른손)의 스냅 상태를 프레임마다 추적"""

    def __init__(self):
        self.pinch_frames = 0
        self.pinch_time = None     # 마지막으로 붙어 있던 시간
        self.pinch_pos = None      # 붙어 있던 위치 (터질 자리)
        self.last_snap = -10.0
        self.ratio = None

    def update(self, pts, now):
        """pts: 손 landmark 21개 픽셀 좌표. 스냅이면 터질 위치, 아니면 None"""
        hand_size = max(dist(pts[0], pts[9]), 1.0)
        self.ratio = dist(pts[4], pts[12]) / hand_size

        if self.ratio < PINCH_ON:
            self.pinch_frames += 1
            if self.pinch_frames >= PINCH_FRAMES:
                self.pinch_time = now
                self.pinch_pos = ((np.asarray(pts[4]) + np.asarray(pts[12])) / 2).astype(np.float32)
            return None
        self.pinch_frames = 0

        middle_curled = dist(pts[12], pts[0]) < dist(pts[10], pts[0]) * 1.05
        recent = self.pinch_time is not None and now - self.pinch_time <= SNAP_WINDOW
        if self.ratio > RELEASE_OFF and middle_curled and recent and now - self.last_snap > COOLDOWN:
            self.last_snap = now
            self.pinch_time = None
            return self.pinch_pos
        return None


class Boom:
    """펑 효과 하나: 불꽃 파티클 + 충격파 + 글자"""

    def __init__(self, pos, rng):
        self.pos = np.asarray(pos, np.float32)
        self.age = 0.0
        n = 180
        ang = rng.uniform(0, 2 * np.pi, n)
        speed = rng.uniform(150, 600, n)
        self.p = np.stack([np.full(n, self.pos[0]), np.full(n, self.pos[1])], 1).astype(np.float32)
        self.v = np.stack([np.cos(ang) * speed, np.sin(ang) * speed], 1).astype(np.float32)
        self.life = rng.uniform(0.5, 1.0, n).astype(np.float32)
        self.size = rng.uniform(2, 5, n).astype(np.float32)

    @property
    def done(self):
        return self.age > 1.2

    @staticmethod
    def fire_color(t):
        """t: 남은 수명 비율 1→0. 흰색 → 노랑 → 주황 → 빨강 → 연기(회색)"""
        stops = [(1.0, (255, 255, 255)), (0.8, (80, 240, 255)), (0.55, (0, 150, 255)),
                 (0.3, (0, 40, 220)), (0.0, (70, 70, 70))]
        for (t1, c1), (t0, c0) in zip(stops, stops[1:]):
            if t >= t0:
                k = (t - t0) / (t1 - t0)
                return tuple(int(c0[i] + (c1[i] - c0[i]) * k) for i in range(3))
        return stops[-1][1]

    def update(self, dt):
        self.age += dt
        self.v *= 0.92 ** (dt * 30)          # 공기 저항
        self.v[:, 1] += 120 * dt             # 살짝 아래로 떨어짐
        self.p += self.v * dt

    def draw(self, layer):
        for (x, y), life, s in zip(self.p, self.life, self.size):
            t = 1.0 - self.age / life
            if t > 0:
                cv2.circle(layer, (int(x), int(y)), max(1, int(s * (0.5 + t))), self.fire_color(t), -1, cv2.LINE_AA)
        # 충격파 고리
        if self.age < 0.4:
            k = self.age / 0.4
            r = int(15 + 160 * k)
            cv2.circle(layer, tuple(self.pos.astype(int)), r, (200, 230, 255), max(1, int(8 * (1 - k))), cv2.LINE_AA)
        # POP! 글자
        if self.age < 0.7:
            k = self.age / 0.7
            scale = 0.8 + 1.4 * k
            color = tuple(int(c * (1 - k)) for c in (60, 220, 255))
            (tw, th), _ = cv2.getTextSize("POP!", cv2.FONT_HERSHEY_DUPLEX, scale, 3)
            org = (int(self.pos[0] - tw / 2), int(self.pos[1] - 40 - 30 * k))
            cv2.putText(layer, "POP!", org, cv2.FONT_HERSHEY_DUPLEX, scale, color, 3, cv2.LINE_AA)


class Effects:
    """여러 개의 펑 + 섬광 + 화면 흔들림을 관리"""

    def __init__(self):
        self.booms = []
        self.flash = 0.0
        self.shake = 0.0
        self.rng = np.random.default_rng()

    def trigger(self, pos):
        self.booms.append(Boom(pos, self.rng))
        self.flash = 0.6
        self.shake = 12.0

    def apply(self, frame, dt):
        # 화면 흔들림 (빈 가장자리는 BORDER_REFLECT로 채움)
        if self.shake > 0.5:
            dx, dy = self.rng.uniform(-self.shake, self.shake, 2)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            frame = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REFLECT)
        self.shake *= 0.85 ** (dt * 30)

        # 파티클을 따로 그린 뒤, 흐린 빛 번짐과 함께 더하기 (빛나는 느낌)
        layer = np.zeros_like(frame)
        for b in self.booms:
            b.update(dt)
            b.draw(layer)
        self.booms = [b for b in self.booms if not b.done]
        if self.booms:
            glow = cv2.GaussianBlur(layer, (0, 0), 8)
            frame = cv2.add(frame, glow)
            frame = cv2.add(frame, layer)

        # 순간 섬광
        if self.flash > 0.02:
            white = np.full_like(frame, 255)
            frame = cv2.addWeighted(frame, 1 - self.flash, white, self.flash, 0)
        self.flash *= 0.75 ** (dt * 30)
        return frame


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

    snaps = {"Left": SnapDetector(), "Right": SnapDetector()}
    effects = Effects()
    mirror, debug = MIRROR, False
    boom_count = 0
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

        # 손마다 스냅 판정 (왼손/오른손 따로 기억해서 잠깐 놓쳐도 이어서 판정)
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            pts = np.array([[lm.x * FRAME_W, lm.y * FRAME_H] for lm in lms], np.float32)
            det = snaps.setdefault(handed[0].category_name, SnapDetector())
            pos = det.update(pts, now)
            if pos is not None:
                effects.trigger(pos)
                boom_count += 1
            if debug:
                for i in (4, 12):
                    cv2.circle(frame, tuple(pts[i].astype(int)), 5, (0, 255, 255), -1)
                cv2.putText(frame, f"{handed[0].category_name} {det.ratio:.2f}", tuple((pts[0] + (0, 20)).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if key == ord("b"):
            effects.trigger((FRAME_W / 2, FRAME_H / 2))
            boom_count += 1

        frame = effects.apply(frame, dt)

        fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6))
        cv2.putText(frame, f"Snap your fingers!  BOOM x{boom_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"{fps:4.1f} fps", (10, FRAME_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("Snap Boom", frame)

        if key == ord("s"):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUTPUT_DIR / f"snap_boom_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), frame)
            print(f"저장: {path}")

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
