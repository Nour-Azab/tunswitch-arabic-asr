"""Error analysis: top substitutions, Arabic vs. Latin script breakdown, and figures."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[a-zA-Z\u00C0-\u024F]")


def classify_word_script(word: str, tag: Optional[str] = None) -> str:
    """Classify a word as ``arabic``, ``latin``, or ``other`` (optionally using Doccano tag)."""
    if tag:
        upper = str(tag).strip().upper()
        if any(tok in upper for tok in ("AR", "TN", "TUN", "ARB")):
            return "arabic"
        if any(tok in upper for tok in ("FR", "EN", "ENG", "FRE", "LAT")):
            return "latin"
    if _ARABIC_RE.search(word or ""):
        return "arabic"
    if _LATIN_RE.search(word or ""):
        return "latin"
    return "other"


def extract_top_substitutions(
    references: Sequence[str],
    hypotheses: Sequence[str],
    top_k: int = 25,
) -> Any:
    """Extract the most frequent word-level substitution pairs ``(ref_word, hyp_word)``."""
    import jiwer
    import pandas as pd

    counts: Counter[Tuple[str, str]] = Counter()
    for ref, hyp in zip(references, hypotheses):
        ref_s = str(ref).strip()
        hyp_s = str(hyp).strip()
        if not ref_s:
            continue
        out = jiwer.process_words(ref_s, hyp_s)
        ref_words = out.references[0]
        hyp_words = out.hypotheses[0]
        for chunk in out.alignments[0]:
            if chunk.type != "substitute":
                continue
            r_span = ref_words[chunk.ref_start_idx : chunk.ref_end_idx]
            h_span = hyp_words[chunk.hyp_start_idx : chunk.hyp_end_idx]
            if len(r_span) == len(h_span):
                for rw, hw in zip(r_span, h_span):
                    counts[(rw, hw)] += 1
            else:
                counts[(" ".join(r_span), " ".join(h_span))] += 1

    rows = [
        {"ref_word": rw, "hyp_word": hw, "count": cnt}
        for (rw, hw), cnt in counts.most_common(top_k)
    ]
    return pd.DataFrame(rows, columns=["ref_word", "hyp_word", "count"])


def _parse_word_tag_lookup(lang_tags_raw: Any) -> Dict[str, str]:
    if not lang_tags_raw or (isinstance(lang_tags_raw, float)):
        return {}
    try:
        items = json.loads(str(lang_tags_raw)) if isinstance(lang_tags_raw, str) else lang_tags_raw
    except json.JSONDecodeError:
        return {}
    lookup: Dict[str, str] = {}
    if isinstance(items, list):
        for entry in items:
            if not isinstance(entry, dict):
                continue
            lang = str(entry.get("lang", "")).strip()
            for token in str(entry.get("text", "")).split():
                if token and lang:
                    lookup[token] = lang
    return lookup


def script_breakdown(
    references: Sequence[str],
    hypotheses: Sequence[str],
    lang_tags_list: Optional[Sequence[Any]] = None,
) -> Any:
    """Compute aligned word error rate separately for Arabic-script vs. Latin-script words."""
    import jiwer
    import pandas as pd

    stats: Dict[str, Dict[str, int]] = {
        "arabic": {"hits": 0, "subs": 0, "dels": 0, "total_ref": 0},
        "latin": {"hits": 0, "subs": 0, "dels": 0, "total_ref": 0},
        "other": {"hits": 0, "subs": 0, "dels": 0, "total_ref": 0},
    }

    tags_seq = lang_tags_list if lang_tags_list is not None else [None] * len(references)
    for ref, hyp, raw_tags in zip(references, hypotheses, tags_seq):
        ref_s = str(ref).strip()
        hyp_s = str(hyp).strip()
        if not ref_s:
            continue
        tag_lookup = _parse_word_tag_lookup(raw_tags)
        out = jiwer.process_words(ref_s, hyp_s)
        ref_words = out.references[0]
        for chunk in out.alignments[0]:
            if chunk.type == "insert":
                continue
            for rw in ref_words[chunk.ref_start_idx : chunk.ref_end_idx]:
                script = classify_word_script(rw, tag=tag_lookup.get(rw))
                stats[script]["total_ref"] += 1
                if chunk.type == "equal":
                    stats[script]["hits"] += 1
                elif chunk.type == "substitute":
                    stats[script]["subs"] += 1
                elif chunk.type == "delete":
                    stats[script]["dels"] += 1

    rows: List[Dict[str, Any]] = []
    for script in ("arabic", "latin", "other"):
        s = stats[script]
        if s["total_ref"] == 0:
            continue
        err_rate = (s["subs"] + s["dels"]) / s["total_ref"]
        rows.append(
            {
                "script": script,
                "ref_words": s["total_ref"],
                "hits": s["hits"],
                "substitutions": s["subs"],
                "deletions": s["dels"],
                "word_error_rate": round(err_rate, 4),
            }
        )
    return pd.DataFrame(rows)


def subset_breakdown(
    df: Any,
    ref_col: str = "reference",
    hyp_col: str = "hypothesis",
    group_col: str = "subset",
) -> Any:
    """Compute ASR metrics grouped by ``group_col`` (e.g. ``to`` vs. ``cs``)."""
    import pandas as pd

    from tunswitch.evaluation.metrics import compute_asr_metrics

    rows: List[Dict[str, Any]] = []
    for group_val, sub_df in df.groupby(group_col):
        m = compute_asr_metrics(sub_df[ref_col].tolist(), sub_df[hyp_col].tolist())
        m[group_col] = group_val
        rows.append(m)
    return pd.DataFrame(rows)


def plot_wer_comparison(results_df: Any, out_path: str | Path) -> Path:
    """Save a grouped bar chart comparing WER (%) across decoding setups and subsets."""
    import matplotlib.pyplot as plt

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    if "subset" in results_df.columns and "setup" in results_df.columns:
        pivoted = results_df.pivot(index="setup", columns="subset", values="wer") * 100.0
        pivoted.plot(kind="bar", ax=ax)
    elif "setup" in results_df.columns:
        (results_df.set_index("setup")["wer"] * 100.0).plot(kind="bar", ax=ax)
    else:
        (results_df["wer"] * 100.0).plot(kind="bar", ax=ax)

    ax.set_ylabel("WER (%)")
    ax.set_title("TunSwitch Decoding Comparison (Lower is Better)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    return out_file
