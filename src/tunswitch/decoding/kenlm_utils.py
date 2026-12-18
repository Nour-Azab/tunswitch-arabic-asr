"""KenLM n-gram language model training and dev-set hyperparameter tuning."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from tunswitch.decoding.ctc_decode import BeamCTCDecoder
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
