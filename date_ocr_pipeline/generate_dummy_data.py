"""
실제 캡처 데이터(100개)가 아직 준비되지 않았을 때,
파이프라인 전체(학습+추론)가 정상 동작하는지 먼저 확인하기 위한 더미 데이터 생성기.

- 각 샘플: 날짜 문자열 하나를 렌더링한 뒤, 프레임마다 서로 다른 정도의
  블러/노이즈/saturation(반사 시뮬레이션)을 씌워서 N장의 "가짜 멀티프레임"을 만든다.
- 실제 100개 캡처가 준비되면, data/train, data/val 폴더 구조를 그대로 실제 이미지로
  교체하면 된다 (아래 "실제 데이터로 교체하는 법" 참고).

폴더 구조:
    data/{split}/sample_XXXX/frames/frame_00.png ... frame_0{N-1}.png
    data/{split}/sample_XXXX/label.txt   (정답 날짜 문자열)
"""

import os
import random
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CHARS_FOR_DATE = "0123456789"


def random_date_string() -> str:
    """DD/MM/YY 형식의 랜덤 날짜 문자열 생성 (대부분 유효한 형식으로)."""
    dd = random.randint(1, 28)
    mm = random.randint(1, 12)
    yy = random.randint(24, 29)
    return f"{dd:02d}/{mm:02d}/{yy:02d}"


def random_invalid_date_string() -> str:
    """의도적으로 형식이 틀린 날짜 문자열 (Stage 5 오류 검출 검증용)."""
    choices = [
        f"{random.randint(32, 39)}/{random.randint(1,12):02d}/{random.randint(24,29):02d}",  # 잘못된 일(day)
        f"{random.randint(1,28):02d}/{random.randint(13, 19)}/{random.randint(24,29):02d}",  # 잘못된 월(month)
        f"{random.randint(1,28):02d}/{random.randint(1,12):02d}",  # 자릿수 누락
    ]
    return random.choice(choices)


def render_text_image(text: str, width: int = 128, height: int = 32) -> np.ndarray:
    """텍스트를 렌더링해서 (H, W, 3) uint8 BGR 이미지로 반환."""
    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pos = ((width - tw) // 2 - bbox[0], (height - th) // 2 - bbox[1])
    draw.text(pos, text, fill=(20, 20, 20), font=font)

    arr = np.array(img)[:, :, ::-1].copy()  # RGB -> BGR (OpenCV 컨벤션)
    return arr


def apply_degradation(img: np.ndarray, blur_sigma: float, noise_std: float,
                       glare_box=None) -> np.ndarray:
    """블러 + 가우시안 노이즈 + (옵션) 반사(saturation) 패치를 적용."""
    out = img.copy().astype(np.float32)

    if blur_sigma > 0:
        k = max(3, int(blur_sigma * 3) | 1)  # 홀수로 보정
        out = cv2.GaussianBlur(out, (k, k), blur_sigma)

    if noise_std > 0:
        out += np.random.normal(0, noise_std, out.shape)

    out = np.clip(out, 0, 255)

    if glare_box is not None:
        x0, x1 = glare_box
        out[:, x0:x1] = 255.0  # saturation(반사) 시뮬레이션

    return out.astype(np.uint8)


def generate_sample(sample_dir: str, text: str, n_frames: int, belt_translation: bool = True):
    os.makedirs(os.path.join(sample_dir, "frames"), exist_ok=True)
    base_img = render_text_image(text)
    h, w = base_img.shape[:2]

    for i in range(n_frames):
        # 프레임마다 블러 정도를 랜덤화 (노출/모션블러 잔차 시뮬레이션)
        blur_sigma = random.uniform(0.0, 1.8)
        noise_std = random.uniform(2.0, 10.0)

        # 반사(glare)가 벨트 진행에 따라 위치가 이동한다고 가정 (조명-벨트 스윕 시뮬레이션)
        glare_width = w // 4
        if random.random() < 0.5:  # 절반 정도의 프레임에만 반사 발생
            glare_x0 = int((i / max(n_frames - 1, 1)) * (w - glare_width))
            glare_box = (glare_x0, glare_x0 + glare_width)
        else:
            glare_box = None

        frame = apply_degradation(base_img, blur_sigma, noise_std, glare_box)
        cv2.imwrite(os.path.join(sample_dir, "frames", f"frame_{i:02d}.png"), frame)

    with open(os.path.join(sample_dir, "label.txt"), "w") as f:
        f.write(text)


def build_dataset(root: str, n_samples: int, n_frames_range=(6, 10),
                   invalid_ratio: float = 0.15, seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)

    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(root)

    n_invalid = int(n_samples * invalid_ratio)
    for idx in range(n_samples):
        text = random_invalid_date_string() if idx < n_invalid else random_date_string()
        n_frames = random.randint(*n_frames_range)
        sample_dir = os.path.join(root, f"sample_{idx:04d}")
        generate_sample(sample_dir, text, n_frames)

    print(f"[{root}] {n_samples}개 샘플 생성 완료 "
          f"(정상 {n_samples - n_invalid}개 / 의도적 오류 {n_invalid}개)")


if __name__ == "__main__":
    # 파일럿 규모(100개 정도)에 맞춘 기본값. 실제 규모에 맞게 인자만 바꿔서 재사용 가능.
    build_dataset("data/train", n_samples=80, seed=1)
    build_dataset("data/val", n_samples=20, seed=2)
