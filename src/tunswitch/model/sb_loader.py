"""Load TunSwitch's released SpeechBrain checkpoints directly into pure PyTorch."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from transformers import WavLMConfig

from tunswitch.model.wavlm_ctc import TunSwitchWavLMCTC
from tunswitch.preprocessing.text import CharTokenizer


def _unwrap_state_dict(raw_obj: object) -> Dict[str, torch.Tensor]:
    if isinstance(raw_obj, dict):
        if "state_dict" in raw_obj and isinstance(raw_obj["state_dict"], dict):
            raw_obj = raw_obj["state_dict"]
        elif "model" in raw_obj and isinstance(raw_obj["model"], dict):
            raw_obj = raw_obj["model"]
    if not isinstance(raw_obj, dict):
        raise TypeError(f"Expected checkpoint state dict, got {type(raw_obj).__name__}")
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in raw_obj.items():
        key = k[7:] if k.startswith("module.") else k
        cleaned[key] = v
    return cleaned


def _map_wavlm_state(sb_wav2vec_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    mapped: Dict[str, torch.Tensor] = {}
    for k, v in sb_wav2vec_state.items():
        new_key = k[len("model.") :] if k.startswith("model.") else k
        mapped[new_key] = v
    return mapped


def _map_head_state(sb_model_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    mapped: Dict[str, torch.Tensor] = {}
    for k, v in sb_model_state.items():
        if k.startswith("0.linear"):
            # e.g. 0.linear1.w.weight -> linear1.weight
            rest = k[len("0.") :].replace(".w.", ".")
            mapped[rest] = v
        elif k.startswith("0.bn"):
            # e.g. 0.bn1.norm.weight -> bn1.bn.weight
            rest = k[len("0.") :].replace(".norm.", ".bn.")
            mapped[rest] = v
        elif k.startswith("1.w."):
            # e.g. 1.w.weight -> ctc_lin.weight
            rest = "ctc_lin." + k[len("1.w.") :]
            mapped[rest] = v
        else:
            raise KeyError(f"Unrecognized SpeechBrain head key: {k}")
    return mapped


def load_speechbrain_tunisian_checkpoint(
    wav2vec2_ckpt_path: str | Path,
    model_ckpt_path: str | Path,
    label_encoder_path: str | Path,
    wavlm_config_name: str = "microsoft/wavlm-large",
    wavlm_config: Optional[WavLMConfig] = None,
    map_location: str | torch.device = "cpu",
) -> Tuple[TunSwitchWavLMCTC, CharTokenizer]:
    """Load SpeechBrain ``wav2vec2.ckpt`` + ``model.ckpt`` into ``TunSwitchWavLMCTC``."""
    tokenizer = CharTokenizer.from_speechbrain_label_encoder(label_encoder_path)
    cfg = wavlm_config if wavlm_config is not None else WavLMConfig.from_pretrained(wavlm_config_name)

    model = TunSwitchWavLMCTC(
        vocab_size=tokenizer.vocab_size,
        pretrained_name=wavlm_config_name,
        wavlm_config=cfg,
        freeze_feature_extractor=True,
        gradient_checkpointing=False,
        dnn_neurons=int(cfg.hidden_size),
        dropout=0.15,
        spec_augment=False,
    )

    raw_wavlm = _unwrap_state_dict(
        torch.load(wav2vec2_ckpt_path, map_location=map_location, weights_only=False)
    )
    raw_head = _unwrap_state_dict(
        torch.load(model_ckpt_path, map_location=map_location, weights_only=False)
    )

    wavlm_mapped = _map_wavlm_state(raw_wavlm)
    head_mapped = _map_head_state(raw_head)

    missing_w, unexpected_w = model.wavlm.load_state_dict(wavlm_mapped, strict=False)
    if missing_w or unexpected_w:
        raise RuntimeError(
            f"WavLM weight mismatch — missing: {missing_w}, unexpected: {unexpected_w}"
        )

    missing_h, unexpected_h = model.head.load_state_dict(head_mapped, strict=False)
    if missing_h or unexpected_h:
        raise RuntimeError(
            f"Head weight mismatch — missing: {missing_h}, unexpected: {unexpected_h}"
        )

    return model, tokenizer
