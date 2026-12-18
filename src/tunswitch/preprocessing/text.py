"""Text normalization and character-level CTC tokenizer for code-switched Tunisian Arabic."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

_DIGIT_RE = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
# Keep Arabic letters (including hamza forms, taa marbuta, alif maqsura, Tunisian gaf/ch/p/v),
# lowercase Latin letters, and standard French accented characters.
_ALLOWED_CHAR_RE = re.compile(
    r"[^a-zàâæçéèêëîïôœùûüÿ\u0621-\u064A\u0671\u067E\u0686\u06A4\u06A8\u06AF ]"
)
_MULTISPACE_RE = re.compile(r"\s+")


def has_digits(text: str) -> bool:
    """Return True if ``text`` contains ASCII, Arabic-Indic, or Extended Arabic-Indic digits."""
    return bool(_DIGIT_RE.search(text or ""))


def normalize_text(text: str) -> str:
    """Normalize Tunisian Arabic and French/English code-switched transcripts.

    Strips Arabic diacritics, tatweel, punctuation, special characters, and digits,
    lowercases Latin/French characters, and preserves hamza forms and taa marbuta
    to match the released ``outdomain.arpa`` vocabulary.
    """
    if not text:
        return ""
    cleaned = _DIACRITICS_RE.sub("", text)
    cleaned = cleaned.lower()
    cleaned = _DIGIT_RE.sub(" ", cleaned)
    cleaned = _ALLOWED_CHAR_RE.sub(" ", cleaned)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    return cleaned


class CharTokenizer:
    """Character-level tokenizer with index 0 reserved for the CTC blank token."""

    def __init__(
        self,
        vocab: Optional[List[str]] = None,
        blank_token: str = "<blank>",
        unk_token: str = "<unk>",
    ) -> None:
        self.blank_token = blank_token
        self.unk_token = unk_token
        if vocab is None:
            self.idx_to_token: List[str] = [blank_token, unk_token]
        else:
            if not vocab or vocab[0] != blank_token:
                raise ValueError(f"vocab[0] must be blank_token {blank_token!r}")
            self.idx_to_token = list(vocab)
            if unk_token not in self.idx_to_token:
                self.idx_to_token.append(unk_token)
        self.token_to_idx: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.idx_to_token)
        }

    @property
    def blank_id(self) -> int:
        """Index of the CTC blank token (always 0)."""
        return 0

    @property
    def unk_id(self) -> int:
        """Index of the unknown-character fallback token."""
        return self.token_to_idx[self.unk_token]

    @property
    def vocab_size(self) -> int:
        """Total number of output classes including blank and unk."""
        return len(self.idx_to_token)

    def fit(self, texts: Iterable[str]) -> "CharTokenizer":
        """Build deterministic character vocabulary from normalized ``texts``."""
        chars = sorted({ch for txt in texts for ch in txt})
        chars = [c for c in chars if c not in (self.blank_token, self.unk_token)]
        self.idx_to_token = [self.blank_token, *chars, self.unk_token]
        self.token_to_idx = {tok: idx for idx, tok in enumerate(self.idx_to_token)}
        return self

    def encode(self, text: str) -> List[int]:
        """Encode ``text`` into character token IDs."""
        unk = self.unk_id
        return [self.token_to_idx.get(ch, unk) for ch in text]

    def decode(self, ids: Iterable[int], collapse_ctc: bool = False) -> str:
        """Decode token IDs back into text, optionally collapsing CTC repeats and blanks."""
        out: List[str] = []
        prev: Optional[int] = None
        for idx in ids:
            idx_int = int(idx)
            if collapse_ctc:
                if idx_int == prev:
                    continue
                prev = idx_int
            if idx_int == self.blank_id or idx_int == self.unk_id:
                continue
            if 0 <= idx_int < len(self.idx_to_token):
                out.append(self.idx_to_token[idx_int])
        return "".join(out)

    def pyctcdecode_labels(self) -> List[str]:
        """Return label list formatted for ``pyctcdecode.build_ctcdecoder``.

        Index 0 (CTC blank) must be ``""``, and the unknown token is mapped to a
        non-empty placeholder symbol ``"1"`` matching the paper's decoding setup.
        """
        labels: List[str] = []
        for idx, tok in enumerate(self.idx_to_token):
            if idx == self.blank_id:
                labels.append("")
            elif tok == self.unk_token:
                labels.append("1")
            else:
                labels.append(tok)
        return labels

    def save(self, path: str | Path) -> None:
        """Save tokenizer vocabulary to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "blank_token": self.blank_token,
            "unk_token": self.unk_token,
            "vocab": self.idx_to_token,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        """Load tokenizer vocabulary from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            vocab=payload["vocab"],
            blank_token=payload.get("blank_token", "<blank>"),
            unk_token=payload.get("unk_token", "<unk>"),
        )

    @classmethod
    def from_speechbrain_label_encoder(cls, path: str | Path) -> "CharTokenizer":
        """Parse SpeechBrain ``label_encoder.txt`` into a ``CharTokenizer``."""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        id_map: Dict[int, str] = {}
        unk_raw_key: Optional[str] = None

        mapping_lines: List[str] = []
        in_footer = False
        for line in lines:
            stripped = line.rstrip("\r\n")
            if stripped.startswith("===="):
                in_footer = True
                continue
            if "=>" not in stripped:
                continue
            if in_footer:
                key_part, val_part = stripped.rsplit("=>", 1)
                if key_part.strip().strip("'\"") == "unk_label":
                    unk_raw_key = val_part.strip().strip("'\"")
            else:
                mapping_lines.append(stripped)

        for entry in mapping_lines:
            raw_key, raw_idx = entry.rsplit("=>", 1)
            idx = int(raw_idx.strip())
            key_str = raw_key.strip()
            if len(key_str) >= 2 and key_str[0] == "'" and key_str[-1] == "'":
                token = key_str[1:-1]
            else:
                token = key_str
            if unk_raw_key is not None and token == unk_raw_key:
                token = "<unk>"
            id_map[idx] = token

        if not id_map:
            raise ValueError(f"No token mappings found in {path}")
        max_idx = max(id_map)
        vocab = [id_map[i] for i in range(max_idx + 1)]
        return cls(vocab=vocab, blank_token="<blank>", unk_token="<unk>")
