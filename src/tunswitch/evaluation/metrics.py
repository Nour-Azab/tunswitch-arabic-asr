"""WER, CER, SER, and edit-operation shares computed via ``jiwer``."""

from __future__ import annotations

from typing import Dict, Sequence


def compute_asr_metrics(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> Dict[str, float]:
    """Compute WER, CER, SER, and substitution/deletion/insertion rates."""
    import jiwer

    pairs = [
        (str(r).strip(), str(h).strip())
        for r, h in zip(references, hypotheses)
        if str(r).strip() != ""
    ]
    if not pairs:
        return {
            "wer": 0.0,
            "cer": 0.0,
            "ser": 0.0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
            "hits": 0,
            "sub_rate": 0.0,
            "del_rate": 0.0,
            "ins_rate": 0.0,
            "num_utterances": 0,
        }

    refs = [p[0] for p in pairs]
    hyps = [p[1] for p in pairs]

    word_out = jiwer.process_words(refs, hyps)
    char_out = jiwer.process_characters(refs, hyps)

    total_ref_words = max(
        1,
        int(word_out.hits + word_out.substitutions + word_out.deletions),
    )
    ser = sum(1 for r, h in pairs if r != h) / len(pairs)

    return {
        "wer": float(word_out.wer),
        "cer": float(char_out.cer),
        "ser": float(ser),
        "substitutions": int(word_out.substitutions),
        "deletions": int(word_out.deletions),
        "insertions": int(word_out.insertions),
        "hits": int(word_out.hits),
        "sub_rate": float(word_out.substitutions) / total_ref_words,
        "del_rate": float(word_out.deletions) / total_ref_words,
        "ins_rate": float(word_out.insertions) / total_ref_words,
        "num_utterances": len(pairs),
    }
