#!/usr/bin/env bash
# 전체 파이프라인을 한 번 돌려보는 스크립트.
# 1) (더미 데이터 모드일 때만) 합성 데이터 생성
# 2) 학습
# 3) val set 첫 샘플에 대해 추론

set -e

MODE=${1:-dummy}   # "dummy" 또는 "real"

if [ "$MODE" = "dummy" ]; then
    echo "=== [1/3] 더미 데이터 생성 (실제 캡처 준비 전 파이프라인 검증용) ==="
    python3 generate_dummy_data.py
else
    echo "=== [1/3] 더미 데이터 생성 건너뜀 (실제 캡처 데이터 사용, data/train, data/val 폴더가 준비되어 있어야 함) ==="
fi

echo ""
echo "=== [2/3] 학습 시작 ==="
python3 train.py --train_root data/train --val_root data/val \
    --epochs 30 --batch_size 8 --lr 3e-4 --out checkpoints/fqtan.pt

echo ""
echo "=== [3/3] val set 첫 샘플에 대해 추론 ==="
FIRST_VAL_SAMPLE=$(ls -d data/val/*/ | head -n 1)
python3 infer.py --checkpoint checkpoints/fqtan.pt --sample_dir "$FIRST_VAL_SAMPLE"
