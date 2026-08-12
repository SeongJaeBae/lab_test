"""
Stage 1: 프레임 품질 스코어링 (휴리스틱 버전)

- 선명도(sharpness): 라플라시안 분산 -> 블러가 심할수록 낮음
- saturation 비율: 픽셀값이 클리핑(반사)된 비율 -> 높을수록 나쁨
- 로컬 대비(contrast): 표준편차 기반

세 지표를 0~1로 정규화한 뒤 가중합해서 최종 quality score q_i를 만든다.
나중에 라벨(사람이 매긴 "읽기 쉬움/어려움")이 쌓이면, 이 휴리스틱을
작은 회귀 네트워크로 대체할 수 있다 (Stage 1의 "경량 모델" 옵션).
"""

import cv2
import numpy as np


def _normalize(value: float, lo: float, hi: float) -> float:
    """value를 [lo, hi] 범위 기준으로 0~1로 클리핑 정규화."""
    if hi <= lo:
        return 0.0
    return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))


def sharpness_score(gray: np.ndarray) -> float:
    """라플라시안 분산 기반 선명도. 값이 클수록 선명함."""
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    # 경험적 정규화 범위 (도메인 데이터로 캘리브레이션 필요)
    return _normalize(lap_var, lo=5.0, hi=300.0)


def saturation_penalty(gray: np.ndarray, clip_thresh: int = 250) -> float:
    """클리핑(반사로 인한 saturation)된 픽셀 비율. 값이 클수록 나쁨(페널티)."""
    ratio = float(np.mean(gray >= clip_thresh))
    return ratio  # 이미 0~1 범위


def contrast_score(gray: np.ndarray) -> float:
    """로컬 대비. 표준편차가 클수록 문자-배경 구분이 잘 됨."""
    std = float(gray.std())
    return _normalize(std, lo=5.0, hi=80.0)


def compute_quality_score(
    image_bgr: np.ndarray,
    w_sharp: float = 0.5,
    w_sat: float = 0.3,
    w_contrast: float = 0.2,
) -> float:
    """
    프레임 하나(BGR 이미지, OpenCV 포맷)에 대한 품질 스코어 q_i in [0, 1] 반환.
    높을수록 신뢰할 만한(반사/블러가 덜한) 프레임.
    """
    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr

    s = sharpness_score(gray)
    sat_pen = saturation_penalty(gray)
    c = contrast_score(gray)

    q = w_sharp * s + w_sat * (1.0 - sat_pen) + w_contrast * c
    return float(np.clip(q, 0.0, 1.0))


if __name__ == "__main__":
    # 간단한 자체 테스트: 랜덤 이미지 vs saturation 심한 이미지 vs 블러 이미지 비교
    rng = np.random.default_rng(0)

    sharp_img = (rng.integers(0, 255, (32, 128, 3))).astype(np.uint8)
    # 체커보드 패턴으로 인위적 선명도 부여
    sharp_img[:, ::4] = 0
    sharp_img[:, 1::4] = 255

    blurred_img = cv2.GaussianBlur(sharp_img, (9, 9), 0)

    saturated_img = sharp_img.copy()
    saturated_img[:, 40:90] = 255  # 반사로 인한 saturation 영역 시뮬레이션

    print("sharp     :", round(compute_quality_score(sharp_img), 3))
    print("blurred   :", round(compute_quality_score(blurred_img), 3))
    print("saturated :", round(compute_quality_score(saturated_img), 3))
