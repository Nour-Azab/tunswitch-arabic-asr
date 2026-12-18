"""PyTorch Dataset, length-bucketed batch sampler, and CTC collate function."""

from __future__ import annotations

import random
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset, Sampler

from tunswitch.preprocessing.text import CharTokenizer


def load_waveform(path: str | Path, sample_rate: int = 16000) -> torch.Tensor:
    """Load an audio file as a 1D float32 tensor at ``sample_rate`` Hz."""
    path_str = str(path)
    try:
        audio, sr = sf.read(path_str, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        wav = torch.from_numpy(np.ascontiguousarray(audio)).float()
        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, sample_rate).squeeze(0)
        return wav
    except Exception:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                path_str,
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-f",
                "f32le",
                "-",
            ],
            capture_output=True,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(f"Failed to decode audio file: {path_str}")
        arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        return torch.from_numpy(arr).float()


def normalize_waveform(waveform: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply per-utterance zero-mean, unit-variance normalization."""
    mean = waveform.mean()
    std = waveform.std(unbiased=False)
    return (waveform - mean) / torch.clamp(std, min=eps)


class TunSwitchDataset(Dataset):
    """Dataset reading cleaned TunSwitch CSV manifests and returning normalized waveforms."""

    def __init__(
        self,
        csv_path: str | Path,
        tokenizer: CharTokenizer,
        sample_rate: int = 16000,
        speed_perturb: Optional[Any] = None,
    ) -> None:
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.sample_rate = int(sample_rate)
        self.speed_perturb = speed_perturb

    def __len__(self) -> int:
        return len(self.df)

    @property
    def durations(self) -> List[float]:
        if "duration" in self.df.columns:
            return self.df["duration"].astype(float).tolist()
        return [1.0] * len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        wav = load_waveform(row["wav"], sample_rate=self.sample_rate)
        if self.speed_perturb is not None:
            wav = self.speed_perturb(wav)
        wav = normalize_waveform(wav)

        text = "" if pd.isna(row["wrd"]) else str(row["wrd"])
        target_ids = self.tokenizer.encode(text)
        targets = torch.tensor(target_ids, dtype=torch.long)

        return {
            "id": str(row["id"]),
            "subset": str(row["subset"]) if "subset" in row else "unknown",
            "text": text,
            "waveform": wav,
            "waveform_length": int(wav.numel()),
            "targets": targets,
            "target_length": int(targets.numel()),
            "lang_tags": str(row["lang_tags"]) if "lang_tags" in row and not pd.isna(row["lang_tags"]) else "[]",
        }


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Sort utterances by duration into batches to minimize padding overhead."""

    def __init__(
        self,
        durations: Sequence[float],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 1234,
    ) -> None:
        self.durations = list(durations)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return (len(self.durations) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[List[int]]:
        ordered = sorted(range(len(self.durations)), key=lambda i: self.durations[i])
        batches = [
            ordered[i : i + self.batch_size]
            for i in range(0, len(ordered), self.batch_size)
        ]
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(batches)
        return iter(batches)


def ctc_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad waveforms to ``(B, T_max)`` and concatenate targets for ``nn.CTCLoss``."""
    batch_size = len(batch)
    max_wav_len = max(item["waveform_length"] for item in batch)

    waveforms = torch.zeros((batch_size, max_wav_len), dtype=torch.float32)
    attention_mask = torch.zeros((batch_size, max_wav_len), dtype=torch.long)
    waveform_lengths = torch.empty(batch_size, dtype=torch.long)
    target_lengths = torch.empty(batch_size, dtype=torch.long)

    target_chunks: List[torch.Tensor] = []
    for i, item in enumerate(batch):
        wlen = item["waveform_length"]
        waveforms[i, :wlen] = item["waveform"]
        attention_mask[i, :wlen] = 1
        waveform_lengths[i] = wlen
        target_lengths[i] = item["target_length"]
        target_chunks.append(item["targets"])

    targets = torch.cat(target_chunks, dim=0) if target_chunks else torch.empty(0, dtype=torch.long)
    return {
        "ids": [item["id"] for item in batch],
        "subsets": [item["subset"] for item in batch],
        "texts": [item["text"] for item in batch],
        "lang_tags": [item["lang_tags"] for item in batch],
        "waveforms": waveforms,
        "attention_mask": attention_mask,
        "waveform_lengths": waveform_lengths,
        "targets": targets,
        "target_lengths": target_lengths,
    }
