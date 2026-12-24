"""
허공 그림판 (Air Canvas)
검지 하나로 허공에 그림을 그린다. 손 인식(MediaPipe)부터 그리기까지 전부 Jetson 안에서 처리.

손 모양
  검지만 펴기            : 그리기
  검지 + 중지 펴기       : 펜 들기(이동). 위쪽 팔레트에 가져가면 색 선택
  손바닥 펴기 1초 유지    : 전체 지우기
키보드 (영상 창 클릭 후)
  q 종료 / c 지우기 / s 저장(src/output) / m 좌우 반전 / + - 붓 굵기 / h 손 뼈대 표시
실행: venv 켜고 python air_canvas.py
"""
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "src/models/MediaPipe/hand_landmarker.task"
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

FRAME_W, FRAME_H = 640, 360   # 화면 표시와 그리기 크기 (손 인식은 원본 1280x720으로 해서 정확도 유지)
FLIP_VERTICAL = True     # meow.py처럼 카메라 영상이 뒤집혀 있으면 True
MIRROR = False           # 좌우 반전 추가 여부 (flip 0만으로 이미 거울처럼 보임, 실행 중 m 키로 전환)

# 손끝 떨림 보정 (One Euro 필터): 손이 멈춰 있으면 강하게, 빨리 움직이면 약하게 보정
FILTER_MIN_CUTOFF = 1.5  # 작을수록 멈춰 있을 때 더 부드러움 (떨리면 낮추기)
FILTER_BETA = 0.01       # 클수록 빠른 움직임을 덜 늦게 따라옴 (선이 늦게 따라오면 올리기)
STABLE_FRAMES = 3        # 손 모양이 이 프레임 수만큼 연속으로 같아야 모드 변경 (오인식 방지)
CLEAR_HOLD_SEC = 1.0     # 손바닥을 이 시간 동안 펴고 있으면 전체 지우기
MAX_JUMP = 120           # 손끝이 한 프레임에 이보다 멀리 튀면 선을 잇지 않음
ERASER_SCALE = 4         # 지우개는 붓보다 이만큼 굵게

PALETTE = [              # (이름, BGR 색)
    ("RED", (0, 0, 255)),
    ("ORANGE", (0, 140, 255)),
    ("YELLOW", (0, 255, 255)),
    ("GREEN", (0, 200, 0)),
    ("BLUE", (255, 80, 0)),
    ("PURPLE", (200, 0, 160)),
    ("WHITE", (255, 255, 255)),
    ("ERASER", (0, 0, 0)),
]
BAR_H = 50               # 위쪽 팔레트 높이

# 손가락별 (끝, 둘째 마디) landmark index: 검지, 중지, 약지, 소지
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))
INDEX_TIP = 8


class OneEuroFilter:
    """좌표 떨림 보정. 속도가 느리면 많이 거르고, 빠르면 적게 걸러서 지연을 줄인다."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = self.dx_prev = self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x_prev = self.dx_prev = self.t_prev = None

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float32)
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


def fingers_up(pts):
    """검지~소지 펴짐 여부. 손목에서 손끝까지가 둘째 마디까지보다 충분히 멀면 펴진 것 (손을 기울여도 동작)."""
    wrist = np.array(pts[0], dtype=np.float32)
    up = []
    for tip, pip in FINGERS:
        d_tip = np.linalg.norm(np.array(pts[tip], dtype=np.float32) - wrist)
        d_pip = np.linalg.norm(np.array(pts[pip], dtype=np.float32) - wrist)
        up.append(bool(d_tip > d_pip * 1.15))
    return up


def classify(up):
    """펴진 손가락 조합 → 모드 이름"""
    index, middle, ring, pinky = up
    if all(up):
        return "CLEAR"
    if index and not middle and not ring and not pinky:
        return "DRAW"
    if index and middle and not ring and not pinky:
        return "SELECT"
    return "IDLE"


def overlay_canvas(frame, canvas):
    """캔버스에서 칠해진(검정이 아닌) 픽셀만 카메라 화면 위에 덮기"""
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, empty = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV)   # 안 칠한 곳 = 255
    frame = cv2.bitwise_and(frame, frame, mask=empty)
    return cv2.bitwise_or(frame, canvas)


def draw_palette(img, selected):
    box_w = FRAME_W // len(PALETTE)
    for i, (name, color) in enumerate(PALETTE):
        x1, x2 = i * box_w, (i + 1) * box_w
        fill = (60, 60, 60) if name == "ERASER" else color
        cv2.rectangle(img, (x1, 0), (x2, BAR_H), fill, -1)
        label_color = (0, 0, 0) if sum(fill) > 400 else (255, 255, 255)
        cv2.putText(img, name, (x1 + 4, BAR_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, label_color, 1)
        if i == selected:
            cv2.rectangle(img, (x1 + 2, 2), (x2 - 2, BAR_H - 2), (255, 255, 255), 3)


def main():
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,      # 이전 프레임을 이어서 추적 → 덜 끊기고 빠름
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)

    canvas = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    mirror, show_skeleton = MIRROR, True
    color_idx, brush = 0, 8
    mode, candidate, candidate_count = "IDLE", "IDLE", 0
    tip_filter, prev_point = OneEuroFilter(FILTER_MIN_CUTOFF, FILTER_BETA), None
    clear_start, cleared = None, False
    last_ts, fps, t_prev = 0, 0.0, time.monotonic()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("카메라 프레임을 받지 못했습니다. 다른 카메라 프로그램을 끄거나 nvargus-daemon을 재시작하세요.")
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            canvas[:] = 0
        elif key == ord("m"):
            mirror = not mirror
            canvas = cv2.flip(canvas, 1)
        elif key == ord("h"):
            show_skeleton = not show_skeleton
        elif key in (ord("+"), ord("=")):
            brush = min(brush + 2, 40)
        elif key in (ord("-"), ord("_")):
            brush = max(brush - 2, 2)

        # 1. 프레임 준비
        if FLIP_VERTICAL:
            frame = cv2.flip(frame, 0)
        if mirror:
            frame = cv2.flip(frame, 1)
        full = frame                                     # 손 인식용 원본 해상도
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))    # 화면 표시용

        # 2. 손 인식은 원본 해상도로 (손이 크게 찍혀서 손가락 끝이 더 정확함)
        #    VIDEO 모드는 시간이 계속 증가해야 함
        rgb = cv2.cvtColor(full, cv2.COLOR_BGR2RGB)
        ts = max(int(time.monotonic() * 1000), last_ts + 1)
        last_ts = ts
        result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

        # 3. 손 모양 → 모드 (몇 프레임 연속 같아야 바꿈)
        tip = None
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            pts = [(lm.x * FRAME_W, lm.y * FRAME_H) for lm in hand]

            gesture = classify(fingers_up(pts))
            if gesture == candidate:
                candidate_count += 1
            else:
                candidate, candidate_count = gesture, 1
            if candidate_count >= STABLE_FRAMES:
                mode = candidate

            # 검지 끝 떨림 보정
            smooth = tip_filter(pts[INDEX_TIP], ts / 1000.0)
            tip = (int(smooth[0]), int(smooth[1]))

            if show_skeleton:
                ipts = [(int(x), int(y)) for x, y in pts]
                for c in connections:
                    cv2.line(frame, ipts[c.start], ipts[c.end], (180, 180, 180), 1)
                for p in ipts:
                    cv2.circle(frame, p, 2, (120, 120, 120), -1)
        else:
            mode, candidate, candidate_count = "IDLE", "IDLE", 0
            tip_filter.reset()

        # 4. 그리기
        name, color = PALETTE[color_idx]
        thickness = brush * ERASER_SCALE if name == "ERASER" else brush
        if mode == "DRAW" and tip is not None and tip[1] > BAR_H:
            if prev_point is not None and np.hypot(tip[0] - prev_point[0], tip[1] - prev_point[1]) < MAX_JUMP:
                cv2.line(canvas, prev_point, tip, color, thickness)
            else:
                cv2.circle(canvas, tip, thickness // 2, color, -1)
            prev_point = tip
        else:
            prev_point = None

        # 5. 색 선택 (검지 + 중지로 팔레트 가리키기)
        if mode == "SELECT" and tip is not None and tip[1] < BAR_H:
            color_idx = min(tip[0] * len(PALETTE) // FRAME_W, len(PALETTE) - 1)

        # 6. 손바닥 1초 유지 → 전체 지우기
        clear_progress = 0.0
        if mode == "CLEAR":
            if clear_start is None:
                clear_start = time.monotonic()
            clear_progress = min((time.monotonic() - clear_start) / CLEAR_HOLD_SEC, 1.0)
            if clear_progress >= 1.0 and not cleared:
                canvas[:] = 0
                cleared = True
        else:
            clear_start, cleared = None, False

        # 7. 화면 합성과 표시
        output = overlay_canvas(frame, canvas)
        draw_palette(output, color_idx)

        if tip is not None:
            if mode == "DRAW":
                cv2.circle(output, tip, max(thickness // 2, 4), (255, 255, 255) if name == "ERASER" else color, 2)
            elif mode == "SELECT":
                cv2.circle(output, tip, 10, (255, 255, 255), 2)
        if mode == "CLEAR":
            center = (FRAME_W // 2, FRAME_H // 2)
            cv2.ellipse(output, center, (40, 40), -90, 0, int(360 * clear_progress), (0, 0, 255), 6)
            cv2.putText(output, "CLEAR", (center[0] - 32, center[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        now = time.monotonic()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(output, f"{mode}  brush {brush}  {fps:4.1f} fps", (10, FRAME_H - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(output, "index: draw | index+middle: move/select | palm 1s: clear | q quit",
                    (10, FRAME_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        cv2.imshow("Air Canvas", output)

        if key == ord("s"):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUTPUT_DIR / f"air_canvas_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), output)
            print(f"저장: {path}")

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
