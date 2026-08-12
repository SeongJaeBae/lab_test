"""
사용 예:
    python train.py --train_root data/train --val_root data/val \
        --epochs 30 --batch_size 8 --lr 3e-4 --out checkpoints/fqtan.pt

torch가 설치된 환경(로컬/서버, GPU 권장)에서 실행할 것.
"""

import argparse
import os

import torch
from torch.utils.data import DataLoader

from dataset import MultiFrameDateDataset, collate_fn
from model import FQTAN
from utils.decode import BLANK_IDX, VOCAB_SIZE, ctc_greedy_decode
from utils.metrics import batch_cer


def run_epoch(model, loader, ctc_loss_fn, optimizer, device, aux_lambda, train: bool):
    model.train(mode=train)
    total_loss, total_main, total_aux, n_batches = 0.0, 0.0, 0.0, 0
    all_preds, all_targets = [], []

    for batch in loader:
        frames = batch["frames"].to(device)
        quality = batch["quality"].to(device)
        frame_mask = batch["frame_mask"].to(device)
        targets = batch["targets"].to(device)
        target_lengths = batch["target_lengths"].to(device)

        with torch.set_grad_enabled(train):
            out = model(frames, quality, frame_mask)
            log_probs = out["log_probs"]  # (T, B, vocab)
            T, B, _ = log_probs.shape
            input_lengths = torch.full((B,), T, dtype=torch.int64, device=device)

            main_loss = ctc_loss_fn(log_probs, targets, input_lengths, target_lengths)

            loss = main_loss
            aux_loss_val = torch.tensor(0.0, device=device)
            if out["aux_log_probs"] is not None and out["aux_log_probs"].shape[1] > 0:
                aux_log_probs = out["aux_log_probs"]           # (T, M, vocab)
                aux_batch_idx = out["aux_batch_idx"]             # (M,)
                M = aux_log_probs.shape[1]
                aux_input_lengths = torch.full((M,), T, dtype=torch.int64, device=device)
                aux_targets = targets[aux_batch_idx]              # (M, S_max)
                aux_target_lengths = target_lengths[aux_batch_idx]

                aux_loss_val = ctc_loss_fn(aux_log_probs, aux_targets, aux_input_lengths,
                                            aux_target_lengths)
                loss = main_loss + aux_lambda * aux_loss_val

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        total_loss += loss.item()
        total_main += main_loss.item()
        total_aux += aux_loss_val.item()
        n_batches += 1

        if not train:
            # CER 계산을 위해 예측/정답 문자열 수집
            log_probs_np = log_probs.detach().cpu().numpy()
            for b in range(B):
                pred_text = ctc_greedy_decode(log_probs_np[:, b, :])
                all_preds.append(pred_text)
            all_targets.extend(batch["label_texts"])

    metrics = {
        "loss": total_loss / max(n_batches, 1),
        "main_loss": total_main / max(n_batches, 1),
        "aux_loss": total_aux / max(n_batches, 1),
    }
    if not train:
        metrics["cer"] = batch_cer(all_preds, all_targets)
        metrics["exact_match"] = sum(p == t for p, t in zip(all_preds, all_targets)) / len(all_targets)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_root", default="data/train")
    parser.add_argument("--val_root", default="data/val")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--aux_lambda", type=float, default=0.3)
    parser.add_argument("--max_frames", type=int, default=16)
    parser.add_argument("--out", default="checkpoints/fqtan.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"device: {device}")

    train_ds = MultiFrameDateDataset(args.train_root, max_frames=args.max_frames)
    val_ds = MultiFrameDateDataset(args.val_root, max_frames=args.max_frames)

    collate = lambda b: collate_fn(b, max_frames=args.max_frames)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               collate_fn=collate, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate, drop_last=False)

    model = FQTAN(vocab_size=VOCAB_SIZE, use_aux_loss=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"총 파라미터 수: {n_params:,}")

    ctc_loss_fn = torch.nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best_cer = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, ctc_loss_fn, optimizer,
                                   device, args.aux_lambda, train=True)
        val_metrics = run_epoch(model, val_loader, ctc_loss_fn, optimizer,
                                 device, args.aux_lambda, train=False)
        scheduler.step()

        print(f"[epoch {epoch:03d}] "
              f"train_loss={train_metrics['loss']:.4f} "
              f"val_loss={val_metrics['loss']:.4f} "
              f"val_CER={val_metrics['cer']:.4f} "
              f"val_exact_match={val_metrics['exact_match']:.4f}")

        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            torch.save({"model_state": model.state_dict(),
                        "vocab_size": VOCAB_SIZE,
                        "epoch": epoch,
                        "val_cer": best_cer}, args.out)
            print(f"  -> 체크포인트 저장 (val_CER={best_cer:.4f}) : {args.out}")

    print(f"학습 완료. best val_CER={best_cer:.4f}, 체크포인트: {args.out}")


if __name__ == "__main__":
    main()
