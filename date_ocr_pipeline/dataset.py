"""
폴더 구조:
    data_root/sample_XXXX/frames/frame_00.png ...
    data_root/sample_XXXX/label.txt

각 배치는 프레임 수(N)가 샘플마다 다를 수 있으므로, collate_fn에서
최대 N에 맞춰 패딩하고 frame_mask를 같이 반환한다.
"""

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.decode import text_to_indices
from utils.quality import compute_quality_score

TARGET_H, TARGET_W = 32, 128


def letterbox_resize(img: np.ndarray, target_h: int = TARGET_H, target_w: int = TARGET_W,
                      pad_value: int = 240) -> np.ndarray:
    """
    종횡비를 유지하며 리사이즈한 뒤, 남는 여백을 pad_value(밝은 회색, 인쇄 라벨
    배경과 비슷한 톤)로 채워서 target_h x target_w 크기로 맞춘다 (letterbox).

    단순 cv2.resize로 강제로 늘리면(stretch) 숫자 폭/자간 비율이 크롭마다
    달라져서 같은 폰트도 다르게 보일 수 있다. letterbox는 이 왜곡을 막아준다.
    세로 방향으로 중앙 정렬, 가로 방향으로 왼쪽 정렬(날짜 문자열이 보통
    왼쪽부터 채워지는 관례를 고려; 필요시 중앙 정렬로 바꿔도 무방).
    """
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    y_off = (target_h - new_h) // 2       # 세로: 중앙 정렬
    x_off = 0                              # 가로: 왼쪽 정렬
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def load_and_preprocess_frame(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없음: {path}")
    if img.shape[:2] != (TARGET_H, TARGET_W):
        img = letterbox_resize(img, TARGET_H, TARGET_W)
    return img


class MultiFrameDateDataset(Dataset):
    def __init__(self, root: str, max_frames: int = 16):
        self.root = root
        self.max_frames = max_frames
        self.sample_dirs = sorted(
            os.path.join(root, d) for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))
        )
        if len(self.sample_dirs) == 0:
            raise ValueError(f"'{root}' 안에 샘플 폴더가 없습니다. "
                              f"generate_dummy_data.py를 먼저 실행했는지, "
                              f"혹은 실제 캡처 데이터 경로가 맞는지 확인하세요.")

    def __len__(self):
        return len(self.sample_dirs)

    def __getitem__(self, idx: int):
        sample_dir = self.sample_dirs[idx]
        frame_dir = os.path.join(sample_dir, "frames")
        frame_files = sorted(os.listdir(frame_dir))[: self.max_frames]

        frames, qualities = [], []
        for fname in frame_files:
            img_bgr = load_and_preprocess_frame(os.path.join(frame_dir, fname))
            q = compute_quality_score(img_bgr)
            qualities.append(q)

            img_rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0  # 0~1 정규화
            img_chw = np.transpose(img_rgb, (2, 0, 1))                # (3, H, W)
            frames.append(img_chw)

        with open(os.path.join(sample_dir, "label.txt")) as f:
            label_text = f.read().strip()

        target_indices = text_to_indices(label_text)

        return {
            "frames": np.stack(frames, axis=0).astype(np.float32),  # (N, 3, H, W)
            "quality": np.array(qualities, dtype=np.float32),        # (N,)
            "target": np.array(target_indices, dtype=np.int64),      # (S,)
            "label_text": label_text,
            "sample_dir": sample_dir,
        }


def collate_fn(batch, max_frames: int = 16):
    """가변 N(프레임 수)과 가변 S(정답 길이)를 배치 내 최대값에 맞춰 패딩."""
    B = len(batch)
    n_max = min(max(item["frames"].shape[0] for item in batch), max_frames)
    s_max = max(item["target"].shape[0] for item in batch)

    frames = torch.zeros(B, n_max, 3, TARGET_H, TARGET_W, dtype=torch.float32)
    quality = torch.zeros(B, n_max, dtype=torch.float32)
    frame_mask = torch.zeros(B, n_max, dtype=torch.bool)
    targets = torch.zeros(B, s_max, dtype=torch.int64)
    target_lengths = torch.zeros(B, dtype=torch.int64)
    label_texts, sample_dirs = [], []

    for i, item in enumerate(batch):
        n = min(item["frames"].shape[0], n_max)
        frames[i, :n] = torch.from_numpy(item["frames"][:n])
        quality[i, :n] = torch.from_numpy(item["quality"][:n])
        frame_mask[i, :n] = True

        s = item["target"].shape[0]
        targets[i, :s] = torch.from_numpy(item["target"])
        target_lengths[i] = s

        label_texts.append(item["label_text"])
        sample_dirs.append(item["sample_dir"])

    return {
        "frames": frames,
        "quality": quality,
        "frame_mask": frame_mask,
        "targets": targets,
        "target_lengths": target_lengths,
        "label_texts": label_texts,
        "sample_dirs": sample_dirs,
    }


if __name__ == "__main__":
    # generate_dummy_data.py 실행 후 이 스크립트로 데이터 로딩 파이프라인만 점검
    # (torch 텐서 변환까지 포함하므로 torch 설치 환경에서 실행할 것)
    ds = MultiFrameDateDataset("data/train")
    print(f"데이터셋 크기: {len(ds)}")
    sample = ds[0]
    print("frames shape:", sample["frames"].shape)
    print("quality     :", sample["quality"])
    print("label_text  :", sample["label_text"])
    print("target idx  :", sample["target"])

    batch = collate_fn([ds[0], ds[1], ds[2]])
    print("\n배치 결과:")
    print("frames      :", batch["frames"].shape)
    print("frame_mask  :", batch["frame_mask"])
    print("targets     :", batch["targets"].shape)
    print("target_lens :", batch["target_lengths"])
