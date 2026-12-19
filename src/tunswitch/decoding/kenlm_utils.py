"""KenLM n-gram language model training and dev-set hyperparameter tuning."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from tunswitch.decoding.ctc_decode import BeamCTCDecoder, load_unigrams_from_arpa
from tunswitch.evaluation.metrics import compute_asr_metrics
from tunswitch.preprocessing.text import CharTokenizer


def train_kenlm_arpa(
    texts: Iterable[str],
    arpa_path: str | Path,
    order: int = 4,
    lmplz_bin: str = "lmplz",
) -> Path:
    """Train an ``order``-gram KenLM ARPA language model using ``lmplz``."""
    exe = shutil.which(lmplz_bin) or lmplz_bin
    out_arpa = Path(arpa_path)
    out_arpa.parent.mkdir(parents=True, exist_ok=True)
    corpus_path = out_arpa.with_suffix(".corpus.txt")

    clean_lines = [str(t).strip() for t in texts if str(t).strip()]
    corpus_path.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")

    cmd = [exe, "-o", str(int(order)), "--discount_fallback"]
    with corpus_path.open("rb") as fin, out_arpa.open("wb") as fout:
        proc = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"lmplz failed ({proc.returncode}): {err}")
    return out_arpa


def arpa_to_binary(
    arpa_path: str | Path,
    build_binary_bin: str = "build_binary",
) -> Path:
    """Convert a KenLM ``.arpa`` file to ``.bin`` for fast loading, falling back to ``.arpa``."""
    in_arpa = Path(arpa_path)
    out_bin = in_arpa.with_suffix(".bin")
    unigrams_txt = in_arpa.with_suffix(".unigrams.txt")
    if not unigrams_txt.exists() and in_arpa.exists():
        unigrams = load_unigrams_from_arpa(in_arpa)
        if unigrams:
            unigrams_txt.write_text("\n".join(unigrams) + "\n", encoding="utf-8")
    if out_bin.exists() and out_bin.stat().st_size > 0:
        return out_bin
    exe = shutil.which(build_binary_bin)
    if exe is None:
        print(f"Warning: {build_binary_bin!r} not found on PATH; using {in_arpa.name} directly.")
        return in_arpa
    proc = subprocess.run([exe, str(in_arpa), str(out_bin)], capture_output=True, text=True)
    if proc.returncode != 0 or not out_bin.exists():
        print(f"Warning: build_binary failed for {in_arpa.name}; using .arpa directly.")
        if out_bin.exists():
            out_bin.unlink()
        return in_arpa
    return out_bin


def tune_lm_hyperparams(
    log_probs_list: Sequence[Any],
    references: Sequence[str],
    tokenizer: CharTokenizer,
    kenlm_path: str | Path,
    alphas: Sequence[float] = (0.3, 0.5, 0.7, 1.0),
    betas: Sequence[float] = (0.0, 0.5, 1.0, 1.5),
    beam_width: int = 50,
) -> Tuple[Dict[str, float], Any]:
    """Grid-search ``(alpha, beta)`` on dev log-probabilities and return best params + table."""
    import pandas as pd

    rows: List[Dict[str, Any]] = []
    best_wer = float("inf")
    best_params: Dict[str, float] = {"alpha": float(alphas[0]), "beta": float(betas[0])}

    for alpha in alphas:
        for beta in betas:
            decoder = BeamCTCDecoder(
                tokenizer=tokenizer,
                kenlm_model_path=kenlm_path,
                alpha=float(alpha),
                beta=float(beta),
            )
            hyps = decoder.decode_batch(log_probs_list, beam_width=beam_width)
            m = compute_asr_metrics(references, hyps)
            rows.append(
                {
                    "alpha": float(alpha),
                    "beta": float(beta),
                    "wer": round(m["wer"], 4),
                    "cer": round(m["cer"], 4),
                    "ser": round(m["ser"], 4),
                }
            )
            if m["wer"] < best_wer:
                best_wer = m["wer"]
                best_params = {"alpha": float(alpha), "beta": float(beta)}

    return best_params, pd.DataFrame(rows).sort_values("wer").reset_index(drop=True)
