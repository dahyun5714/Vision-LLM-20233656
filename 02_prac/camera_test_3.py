import cv2
import numpy as np

# 밀린 프레임은 버리는 파이프라인 (meow.py와 같은 버전)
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
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

# 초록 LAB lower/upper range
green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)

# 매 프레임 새로 만들 필요 없는 것은 반복문 밖에서 한 번만
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

while True:
    ret, frame = cap.read()

    if not ret:
        print("카메라 프레임을 받지 못했습니다. 다른 카메라 프로그램을 끄거나 nvargus-daemon을 재시작하세요.")
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # 각 프레임 이미지를 전처리 (LAB 변환 + L 채널 CLAHE)
    frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(frame_lab)
    l_enhanced = clahe.apply(l)
    enhanced_lab = cv2.merge((l_enhanced, a, b))

    # Color Segmentation으로 Binary Mask 생성
    mask = cv2.inRange(enhanced_lab, green_lower, green_upper)

    # Morphological Operation을 적용하여 객체 영역 추출
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 객체의 중심과 반지름을 구해 프레임 위에 overlay
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)

        # 너무 작은 조각(노이즈)은 공으로 보지 않음
        if cv2.contourArea(largest_contour) > 300:
            (x, y), radius = cv2.minEnclosingCircle(largest_contour)
            center = (int(x), int(y))
            radius = int(radius)

            # frame은 BGR이라 색도 (B, G, R) 순서
            cv2.drawContours(frame, [largest_contour], -1, (0, 0, 255), 2)  # 빨간 외곽선
            cv2.circle(frame, center, radius, (255, 0, 0), 3)               # 파란 원
            cv2.circle(frame, center, 5, (255, 0, 0), -1)                   # 파란 중심점

    cv2.imshow("Ball Detection", frame)
    cv2.imshow("Mask", mask)

cap.release()
cv2.destroyAllWindows()
