import cv2, numpy as np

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

while True:
    ret, frame = cap.read()


    if not ret:
        print("카메라 프레임을 받지 못했습니다. 다른 카메라 프로그램을 끄거나 nvargus-daemon을 재시작하세요.")
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

        # TODO: LAB 색공간으로 변환
    cap_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    # TODO: 각 채널 분리
    l, a, b = cv2.split(cap_lab)

    # TODO: CLAHE 생성 (clipLimit은 2.0, tileGridSize는 8x8로 설정)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # TODO: L 채널에 CLAHE 적용 후 강화된 이미지 생성
    l_clahe_enhanced = clahe.apply(l)
    cap_enhanced_lab = cv2.merge((l_clahe_enhanced, a, b))

    # TODO: 강화된 이미지로 binary mask 생성
    mask_enhanced = cv2.inRange(cap_enhanced_lab, green_lower, green_upper)

    # TODO: 강화된 이미지를 RGB로 변환 후 마스크를 통해 이미지 내 관심 영역만 추출
    cap_enhanced_rgb =cv2.cvtColor(cap_enhanced_lab, cv2.COLOR_LAB2RGB)
    final_result = cv2.bitwise_and(cap_enhanced_rgb, cap_enhanced_rgb, mask=mask_enhanced)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    cap_mask_opened = cv2.morphologyEx(mask_enhanced, cv2.MORPH_OPEN, kernel)
    cap_mask_closed = cv2.morphologyEx(mask_enhanced, cv2.MORPH_CLOSE, kernel)


    # TODO: Morphological operation을 적용하여 최종 binary mask 생성

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    cap_mask_opened2 = cv2.morphologyEx(mask_enhanced, cv2.MORPH_OPEN, kernel, iterations=2)
    cap_mask_closed3 = cv2.morphologyEx(cap_mask_opened2, cv2.MORPH_CLOSE, kernel, iterations=3)
    final_cap_mask = cap_mask_closed3

    # TODO: Binary mask로 외곽선 검출
    final_img_enhanced = cap_enhanced_rgb.copy()

    # 컨투어 추출 (두 번째 반환값인 hierarchy는 바깥쪽 테두리만 검출하는 현재 방식상 무의미하기에 저장하지 않음)
    contours, _ = cv2.findContours(
        final_cap_mask,        # binary mask
        cv2.RETR_EXTERNAL,       # 구멍 뚫린 객체의 바깥쪽 테두리만 검출
        cv2.CHAIN_APPROX_SIMPLE  # 직선 경로 위에 있는 픽셀 좌표 전체 대신 꼭짓점 좌표만 저장
    )

    # TODO: 최종 농구공 영역 및 외곽선 선택
    if len(contours) > 0:
        # 가장 큰 contour
        largest_contour = max(contours, key=cv2.contourArea)

        # 가장 큰 contour만 채운 binary mask 생성
        largest_mask = np.zeros_like(final_cap_mask)
        cv2.drawContours(
            largest_mask,
            [largest_contour],
            -1,
            255,
            thickness=cv2.FILLED
        )

        # 가장 큰 contour만 채운 binary mask를 반투명 초록색으로 overlay
        mask_color = np.zeros_like(final_img_enhanced)
        mask_color[:, :, 1] = largest_mask
        alpha = 0.35
        final_img_enhanced = cv2.addWeighted(final_img_enhanced, 1.0, mask_color, alpha, 0)

        # Contour 그리기 (초록색 외곽선)
        cv2.drawContours(final_img_enhanced, [largest_contour], -1, (0,255,0), 2)
    # TODO: 최종 binary mask

    # Contour 및 외접원을 그릴 원본 이미지 copy
    final_img_enhanced = cap_enhanced_rgb.copy()

    if len(contours) > 0:
        # 가장 큰 contour
        largest_contour = max(contours, key=cv2.contourArea)

        # 가장 큰 contour만 채운 binary mask 생성
        largest_mask = np.zeros_like(final_cap_mask)
        cv2.drawContours(
            largest_mask,
            [largest_contour],
            -1,
            255,
            thickness=cv2.FILLED
        )

        # 가장 큰 contour만 채운 binary mask를 반투명 빨간색으로 overlay
        mask_color = np.zeros_like(final_img_enhanced)
        mask_color[:, :, 0] = largest_mask
        alpha = 0.15
        final_img_enhanced = cv2.addWeighted(final_img_enhanced, 1.0, mask_color, alpha, 0)

        # Contour 그리기 (빨간색 외곽선)
        cv2.drawContours(final_img_enhanced, [largest_contour], -1, (255,0,0), 2)

        # 최소 외접원 중심 및 반지름
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center_circle = (int(x), int(y))
        radius = int(radius)

        # 파란색 원
        cv2.circle(final_img_enhanced, center_circle, radius, (0,0,255), 3)
        cv2.circle(final_img_enhanced, center_circle, 5, (0,0,255), -1)

    new = final_img_enhanced

    #------------------------------------------
    cv2.imshow("VideoCapture with GStreamer", cv2.cvtColor(final_img_enhanced, cv2.COLOR_RGB2BGR))

cap.release()
cv2.destroyAllWindows() #poop poop

# TODO: 배운 기술(이미지 전처리, 특징 추출)을 활용하여 실시간으로 객체를 검출

# TODO: 각 프레임 이미지를 전처리

# TODO: Color Segmentation으로 Binary Mask 생성

# TODO: Morphological Operation을 적용하여 객체 영역 추출

# TODO: 객체의 중심과 반지름을 구해 프레임 위에 overlay
