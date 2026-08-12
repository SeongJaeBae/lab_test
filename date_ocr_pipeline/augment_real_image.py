"""
실제로 촬영한 단일 이미지 1장에 프레임마다 다른 블러/노이즈/반사(위치 이동)를
씌워서 N장의 "가짜 멀티프레임" 시퀀스를 만드는 스크립트.

generate_dummy_data.py의 열화 로직(apply_degradation)을 그대로 재사용하되,
렌더링된 텍스트 대신 실제 촬영 이미지를 입력으로 받는다.

용도와 한계:
- 코드/파이프라인이 실제 인쇄 폰트/배경 위에서 정상 동작하는지 확인하는 용도로 유용함
- 반사 위치를 프레임마다 이동시키므로("glare sweep"), "어떤 프레임에서 가려진 숫자가
  다른 프레임에서는 보이는" 상보적 occlusion 상황도 어느 정도 시뮬레이션됨
- 다만 실제 모션블러의 방향성/실제 반사의 물리적 움직임까지 재현하지는 못하므로,
  이 데이터만으로 논문의 최종 성능 수치를 내면 안 되고, 100개 실측 캡처 전
  "중간 검증" 용도로만 사용할 것

사용 예:
    python augment_real_image.py --image path/to/real_crop.jpg \
        --label "12/08/26" --n_frames 8 --out_dir data/real_pilot/sample_0000

    # 여러 장 있으면 반복 실행하면 됨 (out_dir만 sample_0001, 0002 ... 로 바꿔가며)
"""

import argparse
import os
import random

import cv2
import numpy as np

from generate_dummy_data import apply_degradation


def build_sample_from_real_image(image_path: str, label: str, n_frames: int,
                                  out_dir: str, seed: int = 0,
                                  blur_range=(0.0, 1.8), noise_range=(2.0, 10.0),
                                  glare_prob: float = 0.5):
    random.seed(seed)
    np.random.seed(seed)

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(
            f"이미지를 읽을 수 없음: {image_path} (경로/확장자 확인)"
        )

    h, w = img.shape[:2]
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    for i in range(n_frames):
        blur_sigma = random.uniform(*blur_range)
        noise_std = random.uniform(*noise_range)

        # 반사(glare)가 벨트 진행에 따라 위치가 이동한다고 가정 (조명-벨트 스윕 시뮬레이션)
        # -> 프레임마다 다른 위치가 가려지므로, 상보적 occlusion 상황을 어느 정도 재현
        glare_width = max(w // 4, 1)
        if random.random() < glare_prob:
            glare_x0 = int((i / max(n_frames - 1, 1)) * (w - glare_width))
            glare_box = (glare_x0, glare_x0 + glare_width)
        else:
            glare_box = None

        frame = apply_degradation(img, blur_sigma, noise_std, glare_box)
        cv2.imwrite(os.path.join(frames_dir, f"frame_{i:02d}.png"), frame)

    with open(os.path.join(out_dir, "label.txt"), "w") as f:
        f.write(label)

    print(f"[{out_dir}] 원본 1장 -> {n_frames}장 생성 완료 (라벨: '{label}')")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="실제 촬영한 날짜 크롭 이미지 경로")
    parser.add_argument("--label", required=True, help="정답 날짜 문자열 (예: 12/08/26)")
    parser.add_argument("--n_frames", type=int, default=8)
    parser.add_argument("--out_dir", required=True, help="예: data/real_pilot/sample_0000")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    build_sample_from_real_image(
        image_path=args.image, label=args.label, n_frames=args.n_frames,
        out_dir=args.out_dir, seed=args.seed,
    )
