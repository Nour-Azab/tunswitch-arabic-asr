"""Optional Stage 2 lightweight BiLSTM mixer for trilingual code-switched ASR."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def align_and_concat(feature_list: Sequence[torch.Tensor]) -> torch.Tensor:
    """Interpolate each ``(B, T_i, D_i)`` tensor to ``T_0`` and concatenate along features."""
    if not feature_list:
        raise ValueError("feature_list must not be empty")
    target_len = feature_list[0].size(1)
    aligned = [feature_list[0]]
    for feat in feature_list[1:]:
        if feat.size(1) != target_len:
            # (B, T_i, D_i) -> (B, D_i, T_i) -> interpolate -> (B, T_0, D_i)
            resized = F.interpolate(
                feat.transpose(1, 2),
                size=target_len,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
            aligned.append(resized)
        else:
            aligned.append(feat)
    return torch.cat(aligned, dim=-1)


class CodeSwitchedMixer(nn.Module):
    """Two-layer BiLSTM + linear CTC head over concatenated AR/FR/EN features & posteriors."""

    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=int(input_dim),
            hidden_size=int(hidden_dim),
            num_layers=int(num_layers),
            batch_first=True,
            bidirectional=True,
            dropout=float(dropout) if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(int(hidden_dim) * 2, int(vocab_size))

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(fused_features)
        return self.classifier(self.dropout(out))
