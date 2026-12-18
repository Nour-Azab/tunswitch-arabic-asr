"""Greedy and pyctcdecode beam-search CTC decoders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tunswitch.preprocessing.text import CharTokenizer


def greedy_decode(
    log_probs: Any,
    output_lengths: Any,
    tokenizer: CharTokenizer,
) -> List[str]:
    """Decode ``(B, T, V)`` log-probabilities or logits with greedy argmax + CTC collapse."""
    if hasattr(log_probs, "detach"):
        lp_np = log_probs.detach().cpu().numpy()
    else:
        lp_np = log_probs

    if hasattr(output_lengths, "detach"):
        lens = output_lengths.detach().cpu().tolist()
    else:
        lens = list(output_lengths)

    results: List[str] = []
    for row, length in zip(lp_np, lens):
        valid_len = max(1, int(length))
        ids = row[:valid_len].argmax(axis=-1)
        results.append(tokenizer.decode(ids, collapse_ctc=True).strip())
    return results


class BeamCTCDecoder:
    """Wrapper around ``pyctcdecode`` supporting optional KenLM n-gram rescoring."""

    def __init__(
        self,
        tokenizer: CharTokenizer,
        kenlm_model_path: Optional[str | Path] = None,
        alpha: float = 0.5,
        beta: float = 1.0,
    ) -> None:
        from pyctcdecode import build_ctcdecoder

        self.tokenizer = tokenizer
        self.kenlm_model_path = str(kenlm_model_path) if kenlm_model_path else None
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.decoder = build_ctcdecoder(
            labels=tokenizer.pyctcdecode_labels(),
            kenlm_model_path=self.kenlm_model_path,
            alpha=self.alpha,
            beta=self.beta,
        )

    def decode(self, log_probs_np: Any, beam_width: int = 100) -> str:
        """Decode a single ``(T, V)`` log-probability array."""
        return self.decoder.decode(log_probs_np, beam_width=int(beam_width)).strip()

    def decode_nbest(
        self,
        log_probs_np: Any,
        beam_width: int = 100,
        n_best: int = 3,
    ) -> List[Dict[str, Any]]:
        """Return top-``n_best`` beam hypotheses with acoustic (logit) and LM scores."""
        beams = self.decoder.decode_beams(log_probs_np, beam_width=int(beam_width))
        seen = set()
        rows: List[Dict[str, Any]] = []
        for beam in beams:
            text = str(beam[0]).strip()
            if text in seen:
                continue
            seen.add(text)
            logit_score = float(beam[3]) if len(beam) > 3 else 0.0
            lm_score = float(beam[4]) if len(beam) > 4 else logit_score
            rows.append(
                {
                    "rank": len(rows) + 1,
                    "text": text,
                    "logit_score": round(logit_score, 3),
                    "lm_score": round(lm_score, 3),
                }
            )
            if len(rows) >= n_best:
                break
        return rows

    def decode_batch(
        self,
        log_probs_list: Sequence[Any],
        beam_width: int = 100,
    ) -> List[str]:
        """Decode a sequence of ``(T_i, V)`` log-probability arrays."""
        return [self.decode(lp, beam_width=beam_width) for lp in log_probs_list]


def transcribe_manifest(
    model: Any,
    dataloader: Any,
    tokenizer: CharTokenizer,
    beam_decoder: Optional[BeamCTCDecoder] = None,
    beam_width: int = 100,
    device: str = "cuda",
    return_log_probs: bool = False,
) -> Tuple[Any, List[Any]]:
    """Run batch inference over a DataLoader and return a predictions DataFrame."""
    import pandas as pd
    import torch
    import torch.nn.functional as F

    model.eval()
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = model.to(dev)

    records: List[Dict[str, Any]] = []
    cached_log_probs: List[Any] = []

    with torch.no_grad():
        for batch in dataloader:
            waveforms = batch["waveforms"].to(dev)
            attention_mask = batch["attention_mask"].to(dev)
            waveform_lengths = batch["waveform_lengths"].to(dev)

            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda"), dtype=torch.float16):
                logits, output_lengths = model(
                    waveforms=waveforms,
                    waveform_lengths=waveform_lengths,
                    attention_mask=attention_mask,
                )

            log_probs = F.log_softmax(logits.float(), dim=-1).cpu()
            out_lens = output_lengths.cpu().tolist()
            greedy_hyps = greedy_decode(log_probs, out_lens, tokenizer)

            for i in range(len(greedy_hyps)):
                lp_i = log_probs[i, : int(out_lens[i])].numpy()
                beam_hyp = (
                    beam_decoder.decode(lp_i, beam_width=beam_width)
                    if beam_decoder is not None
                    else greedy_hyps[i]
                )
                records.append(
                    {
                        "id": batch["ids"][i],
                        "subset": batch["subsets"][i],
                        "reference": batch["texts"][i],
                        "greedy_hypothesis": greedy_hyps[i],
                        "hypothesis": beam_hyp,
                        "lang_tags": batch["lang_tags"][i],
                    }
                )
                if return_log_probs:
                    cached_log_probs.append(lp_i)

    return pd.DataFrame(records), cached_log_probs
