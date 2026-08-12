"""
FQ-TAN (Frame-Quality-aware Temporal Attention Network)

입력 : N개의 정렬된 프레임 크롭 + 프레임별 품질 스코어
출력 : CTC용 로그 확률 시퀀스 (문자 인식 결과)

구조: 공유 CNN 백본 -> 프레임 간 어텐션 융합 -> BiLSTM 시퀀스 인코더 -> CTC 헤드
(대화에서 설계한 Stage 2+3 통합 네트워크를 그대로 구현)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedCNNBackbone(nn.Module):
    """CRNN 스타일 백본. 입력 (B, 3, 32, 128) -> 출력 (B, W', 256)."""

    def __init__(self, in_channels: int = 3):
        super().__init__()

        def conv_bn_relu(c_in, c_out, k=3, s=1, p=1):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=p),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        self.net = nn.Sequential(
            conv_bn_relu(in_channels, 32),
            nn.MaxPool2d(2, 2),                      # H=16, W=64
            conv_bn_relu(32, 64),
            nn.MaxPool2d(2, 2),                       # H=8,  W=32
            conv_bn_relu(64, 128),
            conv_bn_relu(128, 128),
            nn.MaxPool2d((2, 1), (2, 1)),              # H=4,  W=32
            conv_bn_relu(128, 256),
            conv_bn_relu(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),              # H=2,  W=32
            nn.Conv2d(256, 256, kernel_size=2, stride=1, padding=0),  # H=1, W=31
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W)
        feat = self.net(x)              # (B, 256, 1, W')
        feat = feat.squeeze(2)          # (B, 256, W')
        feat = feat.permute(0, 2, 1)    # (B, W', 256)
        return feat


class FrameAttentionFusion(nn.Module):
    """
    프레임 축으로만 self-attention을 수행한 뒤, learnable query로 풀링.
    위치(w) 축은 서로 독립적으로 처리하므로 프레임 수 N이 가변이어도 동작.
    """

    def __init__(self, dim: int = 256, num_heads: int = 2, num_layers: int = 2):
        super().__init__()
        self.quality_proj = nn.Linear(1, dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=num_heads, dim_feedforward=dim * 2,
            batch_first=True, dropout=0.1,
        )
        self.frame_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pool_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, feats: torch.Tensor, quality: torch.Tensor,
                frame_mask: torch.Tensor) -> torch.Tensor:
        """
        feats:      (B, N, W, C)
        quality:    (B, N)          - Stage 1에서 계산된 품질 스코어 [0,1]
        frame_mask: (B, N)          - True = 유효한 프레임, False = 패딩
        반환:        (B, W, C)       - 융합된 특징
        """
        B, N, W, C = feats.shape

        q_embed = self.quality_proj(quality.unsqueeze(-1))       # (B, N, C)
        q_embed = q_embed.unsqueeze(2).expand(-1, -1, W, -1)     # (B, N, W, C)
        x = feats + q_embed

        # (B, N, W, C) -> (B*W, N, C)  : 위치(w)별로 독립적인 배치처럼 취급
        x = x.permute(0, 2, 1, 3).reshape(B * W, N, C)
        key_padding_mask = (~frame_mask).unsqueeze(1).expand(-1, W, -1).reshape(B * W, N)

        # 모든 프레임이 패딩인 경우(이론상 없어야 하나 방어적으로 처리)
        all_masked = key_padding_mask.all(dim=1)
        if all_masked.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked, 0] = False

        x = self.frame_encoder(x, src_key_padding_mask=key_padding_mask)

        query = self.query.expand(B * W, -1, -1)                 # (B*W, 1, C)
        pooled, attn_weights = self.pool_attn(
            query, x, x, key_padding_mask=key_padding_mask, need_weights=True,
        )
        pooled = pooled.squeeze(1).reshape(B, W, C)               # (B, W, C)
        attn_weights = attn_weights.reshape(B, W, N)               # 해석/시각화용 (Stage 6)
        return pooled, attn_weights


class SequenceEncoder(nn.Module):
    def __init__(self, in_dim: int = 256, hidden: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            in_dim, hidden, num_layers=num_layers,
            bidirectional=True, batch_first=True, dropout=0.1 if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)  # (B, W, 2*hidden)
        return out


class FQTAN(nn.Module):
    def __init__(self, vocab_size: int, cnn_channels: int = 256,
                 seq_hidden: int = 128, use_aux_loss: bool = True):
        super().__init__()
        self.backbone = SharedCNNBackbone()
        self.fusion = FrameAttentionFusion(dim=cnn_channels)
        self.seq_encoder = SequenceEncoder(in_dim=cnn_channels, hidden=seq_hidden)
        self.ctc_head = nn.Linear(seq_hidden * 2, vocab_size)

        self.use_aux_loss = use_aux_loss
        if use_aux_loss:
            # deep supervision: 융합 이전 프레임 단독 CTC 헤드
            self.aux_ctc_head = nn.Linear(cnn_channels, vocab_size)

    def extract_frame_features(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (B, N, 3, H, W) -> (B, N, W', C)"""
        B, N, C_in, H, W = frames.shape
        flat = frames.view(B * N, C_in, H, W)
        feat = self.backbone(flat)              # (B*N, W', C)
        Wp, C = feat.shape[1], feat.shape[2]
        feat = feat.view(B, N, Wp, C)
        return feat

    def forward(self, frames: torch.Tensor, quality: torch.Tensor,
                frame_mask: torch.Tensor):
        """
        frames:     (B, N, 3, H, W)
        quality:    (B, N)
        frame_mask: (B, N) bool, True=유효

        반환: dict with
            log_probs      : (T, B, vocab)   CTCLoss 입력 포맷 (main)
            aux_log_probs  : (T, M, vocab) or None  (유효 프레임 전체를 펼친 보조 출력)
            aux_batch_idx  : (M,) or None   aux_log_probs의 각 행이 원래 batch의 몇 번째인지
            attn_weights   : (B, W, N)       해석용 (Stage 6)
        """
        feat = self.extract_frame_features(frames)          # (B, N, W, C)
        fused, attn_weights = self.fusion(feat, quality, frame_mask)  # (B, W, C)

        seq_out = self.seq_encoder(fused)                    # (B, W, 2*hidden)
        logits = self.ctc_head(seq_out)                       # (B, W, vocab)
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)  # (W, B, vocab)

        result = {"log_probs": log_probs, "attn_weights": attn_weights,
                  "aux_log_probs": None, "aux_batch_idx": None}

        if self.use_aux_loss:
            B, N, W, C = feat.shape
            aux_logits = self.aux_ctc_head(feat)               # (B, N, W, vocab)
            aux_log_probs_full = F.log_softmax(aux_logits, dim=-1)

            valid = frame_mask.nonzero(as_tuple=False)          # (M, 2) [batch_idx, frame_idx]
            b_idx, n_idx = valid[:, 0], valid[:, 1]
            aux_selected = aux_log_probs_full[b_idx, n_idx]     # (M, W, vocab)
            aux_selected = aux_selected.permute(1, 0, 2)         # (W, M, vocab)

            result["aux_log_probs"] = aux_selected
            result["aux_batch_idx"] = b_idx

        return result


if __name__ == "__main__":
    # 간단한 forward pass shape 점검. torch가 설치된 환경(실제 학습 서버)에서 실행할 것.
    import sys
    import os

    sys.path.append(os.path.dirname(__file__))
    from utils.decode import VOCAB_SIZE

    B, N, H, W = 4, 8, 32, 128
    model = FQTAN(vocab_size=VOCAB_SIZE)

    frames = torch.randn(B, N, 3, H, W)
    quality = torch.rand(B, N)
    frame_mask = torch.ones(B, N, dtype=torch.bool)
    frame_mask[0, 5:] = False  # 배치 내 프레임 수가 다른 상황(패딩) 시뮬레이션

    out = model(frames, quality, frame_mask)
    print("log_probs shape     :", tuple(out["log_probs"].shape))     # (T, B, vocab)
    print("attn_weights shape  :", tuple(out["attn_weights"].shape))  # (B, T, N)
    if out["aux_log_probs"] is not None:
        print("aux_log_probs shape:", tuple(out["aux_log_probs"].shape))
        print("aux_batch_idx shape:", tuple(out["aux_batch_idx"].shape))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"총 파라미터 수: {n_params:,}")
    print("forward pass 정상 동작 확인")
