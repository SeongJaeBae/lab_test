"""
학습된 체크포인트로 새 샘플(프레임 폴더) 하나에 대해 추론.

사용 예:
    python infer.py --checkpoint checkpoints/fqtan.pt \
        --sample_dir data/val/sample_0000

출력: 예측 날짜 문자열, confidence, Stage 5 판정 결과(정상/오류/판독불가)
"""

import argparse
import os

import numpy as np
import torch

from dataset import load_and_preprocess_frame, TARGET_H, TARGET_W
from model import FQTAN
from utils.decode import VOCAB_SIZE, ctc_greedy_decode, validate_date
from utils.quality import compute_quality_score


def load_sample_frames(sample_dir: str, max_frames: int = 16):
    frame_dir = os.path.join(sample_dir, "frames")
    frame_files = sorted(os.listdir(frame_dir))[:max_frames]

    frames, qualities = [], []
    for fname in frame_files:
        img_bgr = load_and_preprocess_frame(os.path.join(frame_dir, fname))
        qualities.append(compute_quality_score(img_bgr))
        img_rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
        frames.append(np.transpose(img_rgb, (2, 0, 1)))

    frames_arr = np.stack(frames, axis=0)[None, ...]     # (1, N, 3, H, W)
    quality_arr = np.array(qualities, dtype=np.float32)[None, ...]  # (1, N)
    return frames_arr, quality_arr, frame_files


def confidence_from_log_probs(log_probs: np.ndarray) -> float:
    """CTC 출력에서 blank가 아닌 최고 확률 위치들의 평균 확률을 confidence로 근사."""
    probs = np.exp(log_probs)                 # (T, vocab)
    best_idx = np.argmax(probs, axis=-1)
    best_prob = np.max(probs, axis=-1)
    non_blank_mask = best_idx != 0
    if non_blank_mask.sum() == 0:
        return 0.0
    return float(best_prob[non_blank_mask].mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sample_dir", required=True)
    parser.add_argument("--max_frames", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)

    model = FQTAN(vocab_size=ckpt["vocab_size"], use_aux_loss=False).to(device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.eval()

    frames_np, quality_np, frame_files = load_sample_frames(args.sample_dir, args.max_frames)
    frames = torch.from_numpy(frames_np).to(device)
    quality = torch.from_numpy(quality_np).to(device)
    frame_mask = torch.ones(frames.shape[:2], dtype=torch.bool, device=device)

    with torch.no_grad():
        out = model(frames, quality, frame_mask)
        log_probs = out["log_probs"][:, 0, :].cpu().numpy()  # (T, vocab), 배치 크기 1

    pred_text = ctc_greedy_decode(log_probs)
    confidence = confidence_from_log_probs(log_probs)
    result = validate_date(pred_text, confidence)

    print(f"샘플 경로     : {args.sample_dir}")
    print(f"사용 프레임 수: {len(frame_files)}")
    print(f"프레임별 품질 : {[round(q, 2) for q in quality_np[0].tolist()]}")
    print(f"예측 문자열   : {pred_text}")
    print(f"confidence    : {confidence:.3f}")
    print(f"판정 결과     : {result.status}")

    attn = out["attn_weights"][0].mean(dim=0).cpu().numpy()  # (N,) 문자 위치 평균 어텐션
    top_frames = np.argsort(-attn)[:3]
    print(f"판단에 가장 기여한 프레임 Top-3: "
          f"{[frame_files[i] for i in top_frames if i < len(frame_files)]}")


if __name__ == "__main__":
    main()
