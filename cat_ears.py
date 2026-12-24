"""
고양이 귀 마법 (Cat Ears Magic)
양손으로 브이(V)를 만들어 머리 위에 대고 잠깐 유지하면, 반짝이와 함께 고양이 귀와 볼 수염이 생긴다.
같은 동작을 한 번 더 하면 사라진다. 귀는 머리를 따라다니고 기울기도 따라간다.
Pose(머리 위치) + Hand(브이 판정) 두 모델 모두 Jetson 안에서 실시간으로 동작.

키보드 (영상 창 클릭 후): q 종료 / e 귀 켜고 끄기 / s 저장(src/output) / m 좌우 반전 / d 인식 점 표시
실행: venv 켜고 python cat_ears.py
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
POSE_MODEL = BASE_DIR / "src/models/MediaPipe/pose_landmarker_full.task"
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

HOLD_SEC = 0.4           # 머리 위 브이를 이 시간 동안 유지하면 마법 발동
REQUIRE_BOTH_HANDS = True
EAR_OUTER = (60, 60, 60)        # 귀 바깥색 (BGR)
EAR_INNER = (180, 150, 255)     # 귀 안쪽 분홍 (BGR)
WHISKER = (40, 40, 40)

# Pose landmark index
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, MOUTH_L, MOUTH_R = 0, 2, 5, 7, 8, 9, 10
# Hand: (끝, 둘째 마디) 검지, 중지, 약지, 소지
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def fingers_up(pts):
    """검지~소지 펴짐 여부 (손목에서 손끝이 둘째 마디보다 충분히 멀면 펴진 것)"""
    wrist = pts[0]
    return [bool(np.linalg.norm(pts[t] - wrist) > np.linalg.norm(pts[p] - wrist) * 1.15) for t, p in FINGERS]


def is_v_sign(pts):
    """검지·중지만 펴고, 두 손가락 끝이 벌어져 있으면 브이"""
    index, middle, ring, pinky = fingers_up(pts)
    hand_size = np.linalg.norm(pts[9] - pts[0])
    spread = np.linalg.norm(pts[8] - pts[12])
    return index and middle and not ring and not pinky and spread > hand_size * 0.25


def head_geometry(pose):
    """눈·귀 좌표로 정수리 위치, 머리 폭, 오른쪽/위쪽 방향(머리 기울기 반영) 계산"""
    eye_l, eye_r = pose[L_EYE], pose[R_EYE]
    right = unit(eye_r - eye_l)
    if right[0] < 0:                     # 화면 기준 오른쪽을 향하게
        right = -right
    up = np.array([right[1], -right[0]])  # 오른쪽 방향을 -90도 돌리면 화면 위쪽
    width = np.linalg.norm(pose[L_EAR] - pose[R_EAR])
    width = max(width, np.linalg.norm(eye_r - eye_l) * 2.2)
    eye_mid = (eye_l + eye_r) / 2
    top = eye_mid + up * width * 0.7      # 눈에서 정수리까지 ≈ 머리 폭의 0.7배
    return top, width, right, up


def hand_on_head(pts, top, width, eye_y):
    """손이 눈보다 위에 있고 정수리 근처인지"""
    knuckles = (pts[5] + pts[9]) / 2
    return knuckles[1] < eye_y and np.linalg.norm(knuckles - top) < width * 2.0


def draw_cat_ears(img, top, width, right, up):
    size = width * 0.55
    for side in (-1, 1):
        base = top + right * side * width * 0.32 - up * size * 0.12    # 밑부분을 머리에 살짝 묻기
        b1, b2 = base - right * size * 0.38, base + right * size * 0.38
        tip = base + up * size * 0.95 + right * side * size * 0.18     # 바깥쪽으로 살짝 기울기
        outer = np.array([b1, tip, b2], np.int32)
        c = (b1 + b2 + tip) / 3
        inner = np.array([c + (p - c) * 0.55 + up * size * 0.05 for p in (b1, tip, b2)], np.int32)
        cv2.fillPoly(img, [outer], EAR_OUTER, cv2.LINE_AA)
        cv2.fillPoly(img, [inner], EAR_INNER, cv2.LINE_AA)


def draw_whiskers(img, pose, width, right, up):
    """양쪽 볼에서 바깥으로 수염 3가닥씩. 볼 = 코와 입꼬리 사이를 옆으로 벌린 위치"""
    down = -up
    nose = pose[NOSE]
    mouth_mid = (pose[MOUTH_L] + pose[MOUTH_R]) / 2
    cheek_center = nose * 0.6 + mouth_mid * 0.4
    length = width * 0.38
    for side in (-1, 1):
        cheek = cheek_center + right * side * width * 0.27
        for tilt in (-0.25, 0.0, 0.25):
            direction = unit(right * side + down * tilt)
            start = cheek + right * side * width * 0.03
            end = start + direction * length
            cv2.line(img, tuple(start.astype(int)), tuple(end.astype(int)), WHISKER, 2, cv2.LINE_AA)


class Sparkles:
    """마법 반짝이 파티클"""

    def __init__(self):
        self.items = []   # [x, y, vx, vy, life]
        self.rng = np.random.default_rng()

    def emit(self, pos, n, speed):
        for _ in range(n):
            ang = self.rng.uniform(0, 2 * np.pi)
            v = self.rng.uniform(0.3, 1.0) * speed
            self.items.append([pos[0], pos[1], np.cos(ang) * v, np.sin(ang) * v, 1.0])

    def update_draw(self, img):
        alive = []
        for p in self.items:
            p[0] += p[2]
            p[1] += p[3]
            p[3] += 0.15
            p[4] -= 0.04
            if p[4] > 0:
                r = max(1, int(4 * p[4]))
                color = (int(200 + 55 * p[4]), 255, 255) if self.rng.random() < 0.5 else (120, 220, 255)
                cv2.circle(img, (int(p[0]), int(p[1])), r, color, -1, cv2.LINE_AA)
                alive.append(p)
        self.items = alive[-400:]


def to_px(landmarks):
    return np.array([[lm.x * FRAME_W, lm.y * FRAME_H] for lm in landmarks], np.float32)


def main():
    hand_detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ))
    pose_detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ))

    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
    sparkles = Sparkles()

    mirror, debug = MIRROR, False
    ears_on = False
    hold_start, armed = None, True     # armed: 손을 내렸다가 다시 해야 다음 토글
    head_s = None                      # 머리 위치 보정용 [top_x, top_y, width]
    last_ts, fps, t_prev = 0, 0.0, time.monotonic()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("카메라 프레임을 받지 못했습니다. 다른 카메라 프로그램을 끄거나 nvargus-daemon을 재시작하세요.")
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("e"):
            ears_on = not ears_on
        elif key == ord("m"):
            mirror = not mirror
        elif key == ord("d"):
            debug = not debug

        if FLIP_VERTICAL:
            frame = cv2.flip(frame, 0)
        if mirror:
            frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), last_ts + 1)
        last_ts = ts
        pose_result = pose_detector.detect_for_video(mp_img, ts)
        hand_result = hand_detector.detect_for_video(mp_img, ts)

        # 1. 머리 위치 (떨리지 않게 부드럽게)
        head = None
        pose = None
        if pose_result.pose_landmarks:
            pose = to_px(pose_result.pose_landmarks[0])
            top, width, right, up = head_geometry(pose)
            cur = np.array([top[0], top[1], width])
            head_s = cur if head_s is None else 0.5 * cur + 0.5 * head_s
            head = (head_s[:2], head_s[2], right, up)
        else:
            head_s = None

        # 2. 머리 위 브이 판정
        hands = [to_px(h) for h in hand_result.hand_landmarks]
        v_on_head = []
        if head is not None:
            eye_y = (pose[L_EYE][1] + pose[R_EYE][1]) / 2
            v_on_head = [h for h in hands if is_v_sign(h) and hand_on_head(h, head[0], head[1], eye_y)]
        need = 2 if REQUIRE_BOTH_HANDS else 1
        casting = len(v_on_head) >= need

        # 3. 유지 시간 채우면 마법 발동 (켜기/끄기 토글)
        charge = 0.0
        if casting and armed:
            if hold_start is None:
                hold_start = time.monotonic()
            charge = min((time.monotonic() - hold_start) / HOLD_SEC, 1.0)
            for h in v_on_head:
                sparkles.emit(h[8], 1, 3)
                sparkles.emit(h[12], 1, 3)
            if charge >= 1.0:
                ears_on = not ears_on
                armed = False
                if head is not None:
                    sparkles.emit(head[0], 60, 7)
        elif not casting:
            hold_start, armed = None, True

        # 4. 그리기
        if ears_on and head is not None:
            draw_cat_ears(frame, *head)
            draw_whiskers(frame, pose, head[1], head[2], head[3])
        sparkles.update_draw(frame)

        if debug:
            if pose is not None:
                for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR, MOUTH_L, MOUTH_R):
                    cv2.circle(frame, tuple(pose[i].astype(int)), 3, (0, 255, 0), -1)
            for h in hands:
                c = (0, 0, 255) if is_v_sign(h) else (255, 255, 255)
                for p in h:
                    cv2.circle(frame, tuple(p.astype(int)), 2, c, -1)

        if charge > 0 and head is not None:
            cv2.ellipse(frame, tuple(head[0].astype(int)), (25, 25), -90, 0, int(360 * charge), (255, 255, 0), 4)

        if pose is None:
            msg = "Show your face to the camera"
        elif ears_on:
            msg = "Meow! (V on head again to remove)"
        else:
            msg = "Put two V signs on your head!"
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"{fps:4.1f} fps", (10, FRAME_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("Cat Ears Magic", frame)

        if key == ord("s"):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUTPUT_DIR / f"cat_ears_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), frame)
            print(f"저장: {path}")

    hand_detector.close()
    pose_detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
