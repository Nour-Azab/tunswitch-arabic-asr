"""Pure-PyTorch WavLM-Large + 3-layer Dense CTC Head architecture."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import WavLMConfig, WavLMModel

from tunswitch.preprocessing.augment import SpecAugmentTimeMask
from tunswitch.preprocessing.text import CharTokenizer


class BatchNorm1dTimeLast(nn.Module):
    """Apply 1D BatchNorm over feature channels for ``(B, T, C)`` sequences."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, C) -> (B, C, T) -> BatchNorm1d -> (B, T, C)
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class DenseCTCHead(nn.Module):
    """Three-layer dense CTC head matching TunSwitch's SpeechBrain architecture."""

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 1024,
        vocab_size: int = 79,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim, bias=True)
        self.bn1 = BatchNorm1dTimeLast(hidden_dim)
        self.act1 = nn.LeakyReLU()
        self.drop1 = nn.Dropout(dropout)

        self.linear2 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.bn2 = BatchNorm1dTimeLast(hidden_dim)
        self.act2 = nn.LeakyReLU()
        self.drop2 = nn.Dropout(dropout)

        self.linear3 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.bn3 = BatchNorm1dTimeLast(hidden_dim)
        self.act3 = nn.LeakyReLU()

        self.ctc_lin = nn.Linear(hidden_dim, vocab_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act1(self.bn1(self.linear1(x))))
        x = self.drop2(self.act2(self.bn2(self.linear2(x))))
        x = self.act3(self.bn3(self.linear3(x)))
        return self.ctc_lin(x)


class TunSwitchWavLMCTC(nn.Module):
    """WavLM encoder with frozen CNN front-end and 3-layer dense CTC head."""

    def __init__(
        self,
        vocab_size: int,
        pretrained_name: str = "microsoft/wavlm-large",
        wavlm_config: Optional[WavLMConfig] = None,
        freeze_feature_extractor: bool = True,
        gradient_checkpointing: bool = True,
        dnn_neurons: int = 1024,
        dropout: float = 0.15,
        spec_augment: bool = False,
        mask_time_prob: float = 0.05,
        mask_time_length: int = 10,
        num_time_masks: int = 2,
    ) -> None:
        super().__init__()
        self.model_config: Dict[str, Any] = {
            "vocab_size": int(vocab_size),
            "pretrained_name": pretrained_name,
            "freeze_feature_extractor": bool(freeze_feature_extractor),
            "gradient_checkpointing": bool(gradient_checkpointing),
            "dnn_neurons": int(dnn_neurons),
            "dropout": float(dropout),
            "spec_augment": bool(spec_augment),
            "mask_time_prob": float(mask_time_prob),
            "mask_time_length": int(mask_time_length),
            "num_time_masks": int(num_time_masks),
        }

        if wavlm_config is not None:
            self.wavlm = WavLMModel(wavlm_config)
        else:
            self.wavlm = WavLMModel.from_pretrained(pretrained_name)

        # Control SpecAugment strictly via our explicit SpecAugmentTimeMask module.
        self.wavlm.config.apply_spec_augment = False

        if freeze_feature_extractor:
            self.wavlm.freeze_feature_encoder()
        if gradient_checkpointing:
            self.wavlm.gradient_checkpointing_enable()

        self.spec_aug: Optional[SpecAugmentTimeMask] = (
            SpecAugmentTimeMask(
                mask_time_prob=mask_time_prob,
                mask_time_length=mask_time_length,
                num_time_masks=num_time_masks,
            )
            if spec_augment
            else None
        )

        encoder_dim = int(self.wavlm.config.hidden_size)
        self.head = DenseCTCHead(
            input_dim=encoder_dim,
            hidden_dim=int(dnn_neurons),
            vocab_size=int(vocab_size),
            dropout=float(dropout),
        )

    def get_output_lengths(self, waveform_lengths: torch.Tensor) -> torch.Tensor:
        """Compute encoder frame counts corresponding to raw ``waveform_lengths``."""
        return self.wavlm._get_feat_extract_output_lengths(waveform_lengths).to(torch.long)

    def extract_encoder_features(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run WavLM encoder and return ``(hidden_states, output_lengths)``."""
        outputs = self.wavlm(input_values=waveforms, attention_mask=attention_mask)
        features = outputs.last_hidden_state
        if waveform_lengths is not None:
            output_lengths = torch.clamp(
                self.get_output_lengths(waveform_lengths),
                min=1,
                max=features.size(1),
            )
        else:
            output_lengths = torch.full(
                (features.size(0),),
                features.size(1),
                dtype=torch.long,
                device=features.device,
            )
        return features, output_lengths

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        features, output_lengths = self.extract_encoder_features(
            waveforms=waveforms,
            waveform_lengths=waveform_lengths,
            attention_mask=attention_mask,
        )
        if self.spec_aug is not None and self.training:
            features = self.spec_aug(features, output_lengths=output_lengths)
        # Run dense BatchNorm/CTC head strictly in float32 to prevent fp16 overflows.
        with torch.amp.autocast("cuda", enabled=False):
            logits = self.head(features.float())
        return logits, output_lengths

    def save_pretrained(
        self,
        save_dir: str | Path,
        tokenizer: Optional[CharTokenizer] = None,
    ) -> Path:
        """Save model config, state_dict, WavLM config, and optional tokenizer vocabulary."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_payload = dict(self.model_config)
        cfg_payload["wavlm_config"] = self.wavlm.config.to_dict()
        (out_dir / "model_config.json").write_text(
            json.dumps(cfg_payload, indent=2),
            encoding="utf-8",
        )
        torch.save(self.state_dict(), out_dir / "model.pt")
        if tokenizer is not None:
            tokenizer.save(out_dir / "vocab.json")
        return out_dir

    @classmethod
    def from_pretrained(
        cls,
        save_dir: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> Tuple["TunSwitchWavLMCTC", Optional[CharTokenizer]]:
        """Load a saved ``TunSwitchWavLMCTC`` model (and ``vocab.json`` if present)."""
        model_dir = Path(save_dir)
        cfg_payload = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
        wavlm_cfg = WavLMConfig.from_dict(cfg_payload["wavlm_config"])
        model = cls(
            vocab_size=cfg_payload["vocab_size"],
            pretrained_name=cfg_payload.get("pretrained_name", "microsoft/wavlm-large"),
            wavlm_config=wavlm_cfg,
            freeze_feature_extractor=cfg_payload.get("freeze_feature_extractor", True),
            gradient_checkpointing=cfg_payload.get("gradient_checkpointing", False),
            dnn_neurons=cfg_payload.get("dnn_neurons", 1024),
            dropout=cfg_payload.get("dropout", 0.15),
            spec_augment=cfg_payload.get("spec_augment", False),
            mask_time_prob=cfg_payload.get("mask_time_prob", 0.05),
            mask_time_length=cfg_payload.get("mask_time_length", 10),
            num_time_masks=cfg_payload.get("num_time_masks", 2),
        )
        state = torch.load(model_dir / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state, strict=True)
        model = model.to(map_location)
        vocab_path = model_dir / "vocab.json"
        tokenizer = CharTokenizer.load(vocab_path) if vocab_path.exists() else None
        return model, tokenizer
