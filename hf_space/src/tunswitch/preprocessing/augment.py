"""Waveform and feature-level augmentations for TunSwitch ASR."""

from __future__ import annotations

from fractions import Fraction
import random
from typing import Any, Dict, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torchaudio
except ImportError:  # pragma: no cover - allows importing pure helpers without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    torchaudio = None  # type: ignore[assignment]

_BaseModule = nn.Module if nn is not None else object


def speed_to_resample_ratio(speed: float, max_denominator: int = 25) -> Tuple[int, int]:
    """Return compact ``(orig_freq, new_freq)`` integer ratio approximating ``1 / speed``.

    For example, ``0.95 -> (19, 20)`` and ``1.05 -> (21, 20)`` so ``torchaudio`` builds
    a tiny ~20-phase polyphase filter instead of an 8,421-phase filter from ``16000/16842``.
    """
    frac = Fraction(1.0 / float(speed)).limit_denominator(max_denominator)
    return int(frac.denominator), int(frac.numerator)


class SpeedPerturb:
    """Fast polyphase speed perturbation (e.g. 95/100/105%) with cached resamplers."""

    def __init__(
        self,
        sample_rate: int = 16000,
        speeds: Sequence[float] = (0.95, 1.0, 1.05),
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.speeds = [float(s) for s in speeds]
        if not self.speeds:
            raise ValueError("speeds must contain at least one factor")
        self._resamplers: Dict[float, Any] = {}

    def _get_resampler(self, speed: float) -> Any:
        if speed not in self._resamplers:
            orig_f, new_f = speed_to_resample_ratio(speed)
            self._resamplers[speed] = torchaudio.transforms.Resample(
                orig_freq=orig_f,
                new_freq=new_f,
            )
        return self._resamplers[speed]

    def __call__(self, waveform: Any) -> Any:
        speed = random.choice(self.speeds)
        if abs(speed - 1.0) < 1e-6:
            return waveform
        resampler = self._get_resampler(speed)
        return resampler(waveform.unsqueeze(0)).squeeze(0).contiguous()


class SpecAugmentTimeMask(_BaseModule):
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
        features: Any,
        output_lengths: Optional[Any] = None,
    ) -> Any:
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
