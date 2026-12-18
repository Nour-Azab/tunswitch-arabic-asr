"""Waveform and feature-level augmentations for TunSwitch ASR."""

from __future__ import annotations

import random
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torchaudio


class SpeedPerturb:
    """Randomly resample a 1D waveform to simulate speed perturbation (e.g. 95/100/105%)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        speeds: Sequence[float] = (0.95, 1.0, 1.05),
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.speeds = [float(s) for s in speeds]
        if not self.speeds:
            raise ValueError("speeds must contain at least one factor")

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        speed = random.choice(self.speeds)
        if abs(speed - 1.0) < 1e-6:
            return waveform
        # Resampling from sample_rate to round(sample_rate / speed) compresses duration by 1/speed.
        target_freq = max(1000, int(round(self.sample_rate / speed)))
        perturbed = torchaudio.functional.resample(
            waveform.unsqueeze(0),
            orig_freq=self.sample_rate,
            new_freq=target_freq,
        )
        return perturbed.squeeze(0).contiguous()


class SpecAugmentTimeMask(nn.Module):
    """Apply random contiguous time masking over encoder features ``(B, T, C)`` during training."""

    def __init__(
        self,
        mask_time_prob: float = 0.05,
        mask_time_length: int = 10,
        num_time_masks: int = 2,
    ) -> None:
        super().__init__()
        self.mask_time_prob = float(mask_time_prob)
        self.mask_time_length = int(mask_time_length)
        self.num_time_masks = int(num_time_masks)

    def forward(
        self,
        features: torch.Tensor,
        output_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.training or self.num_time_masks <= 0 or self.mask_time_length <= 0:
            return features

        batch_size, max_len, _ = features.shape
        if max_len <= 1:
            return features

        masked = features.clone()
        for b in range(batch_size):
            valid_len = int(output_lengths[b].item()) if output_lengths is not None else max_len
            if valid_len <= 2:
                continue
            max_span = min(self.mask_time_length, max(1, int(valid_len * self.mask_time_prob * 2)))
            for _ in range(self.num_time_masks):
                width = random.randint(0, max_span)
                if width == 0 or width >= valid_len:
                    continue
                start = random.randint(0, valid_len - width)
                masked[b, start : start + width, :] = 0.0
        return masked
