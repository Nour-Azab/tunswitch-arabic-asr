"""Zenodo download, WebM-to-WAV repair, manifest cleaning, and Doccano tag loading."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from tunswitch.preprocessing.text import CharTokenizer, has_digits, normalize_text

ZENODO_FILES: Dict[str, str] = {
    "TunSwitchCS.zip": "https://zenodo.org/api/records/8370566/files/TunSwitchCS.zip/content",
    "TunSwitchTO.zip": "https://zenodo.org/api/records/8370566/files/TunSwitchTO.zip/content",
    "test_wavs.zip": "https://zenodo.org/api/records/8370566/files/test_wavs.zip/content",
    "language_annotation.zip": "https://zenodo.org/api/records/8370566/files/language_annotation.zip/content",
}


def is_riff_wav(path: str | Path) -> bool:
    """Return True if ``path`` begins with the RIFF/WAVE header (not WebM/Matroska)."""
    try:
        with Path(path).open("rb") as handle:
            header = handle.read(12)
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    except OSError:
        return False


def download_file(url: str, dest: str | Path, chunk_size: int = 1 << 20) -> Path:
    """Stream-download ``url`` to ``dest`` if it does not already exist."""
    import requests
    from tqdm import tqdm

    dest_path = Path(dest)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    headers = {
        "User-Agent": "tunswitch-asr/0.1 (research; https://github.com/Nour-Azab/tunswitch-arabic-asr)"
    }
    token = os.environ.get("ZENODO_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 403:
            raise RuntimeError(
                f"Zenodo returned 403 Forbidden for {url}. On Kaggle, either:\n"
                "  (A) Upload the 4 Zenodo 8370566 files (TunSwitchCS.zip, TunSwitchTO.zip, "
                "test_wavs.zip, language_annotation.zip) as a Kaggle Dataset and attach it via + Add Input, OR\n"
                "  (B) Add a Zenodo personal access token as Kaggle Secret ZENODO_TOKEN."
            )
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with tmp_path.open("wb") as handle, tqdm(
            total=total or None,
            unit="B",
            unit_scale=True,
            desc=dest_path.name,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)
                    pbar.update(len(chunk))
    os.replace(tmp_path, dest_path)
    return dest_path


def _find_mounted_archive_or_dir(
    filename: str,
    search_roots: Tuple[str, ...],
) -> Tuple[Optional[Path], Optional[Path]]:
    """Look in ``search_roots`` for a mounted ``.zip`` or pre-extracted folder."""
    stem = Path(filename).stem
    for root_str in search_roots:
        root_path = Path(root_str)
        if not root_path.exists():
            continue
        for zip_hit in sorted(root_path.rglob(filename)):
            if zip_hit.is_file():
                return zip_hit, None
        for dir_hit in sorted(root_path.rglob(stem)):
            if dir_hit.is_dir():
                return None, dir_hit
    return None, None


def download_and_extract_tunswitch(
    raw_dir: str | Path,
    cleanup_zips: bool = False,
    search_roots: Tuple[str, ...] = ("/kaggle/input",),
) -> Path:
    """Download/mount and extract the four Zenodo 8370566 TunSwitch archives."""
    raw_path = Path(raw_dir)
    zips_dir = raw_path / "zips"
    extract_dir = raw_path / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in ZENODO_FILES.items():
        zip_path = zips_dir / filename
        target_dir = extract_dir / Path(filename).stem
        marker = target_dir / ".extracted"
        if not marker.exists():
            mounted_zip, mounted_dir = _find_mounted_archive_or_dir(filename, search_roots)
            if mounted_zip is not None:
                print(f"Using mounted zip for {filename}: {mounted_zip}")
                target_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(mounted_zip, "r") as zf:
                    zf.extractall(target_dir)
                marker.write_text("ok", encoding="utf-8")
            elif mounted_dir is not None:
                print(f"Copying mounted directory for {filename}: {mounted_dir}")
                shutil.copytree(mounted_dir, target_dir, dirs_exist_ok=True)
                marker.write_text("ok", encoding="utf-8")
            else:
                zip_path = download_file(url, zip_path)
                target_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(target_dir)
                marker.write_text("ok", encoding="utf-8")
        if cleanup_zips and zip_path.exists():
            zip_path.unlink()
    return extract_dir


def convert_webm_to_wav(root_dir: str | Path, sample_rate: int = 16000) -> Dict[str, int]:
    """Convert non-RIFF (WebM) or wrong-format ``.wav`` files to 16 kHz mono PCM WAV."""
    import soundfile as sf

    stats = {"scanned": 0, "converted": 0, "already_ok": 0, "failed": 0}
    for wav_path in sorted(Path(root_dir).rglob("*.wav")):
        stats["scanned"] += 1
        needs_convert = not is_riff_wav(wav_path)
        if not needs_convert:
            try:
                info = sf.info(str(wav_path))
                if info.samplerate != sample_rate or info.channels != 1:
                    needs_convert = True
            except Exception:
                needs_convert = True

        if not needs_convert:
            stats["already_ok"] += 1
            continue

        tmp_wav = wav_path.with_suffix(".tmp.wav")
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(tmp_wav),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 0:
            os.replace(tmp_wav, wav_path)
            stats["converted"] += 1
        else:
            if tmp_wav.exists():
                tmp_wav.unlink()
            stats["failed"] += 1
    return stats


def build_audio_index(root_dir: str | Path) -> Dict[str, str]:
    """Build a lookup map from audio filename (and sanitized variants) to absolute path."""
    index: Dict[str, str] = {}
    for ext in ("*.wav", "*.webm", "*.flac", "*.mp3", "*.ogg"):
        for audio_file in Path(root_dir).rglob(ext):
            resolved = str(audio_file.resolve())
            name = audio_file.name
            index.setdefault(name, resolved)
            index.setdefault(name.replace(":", "_"), resolved)
            index.setdefault(audio_file.stem, resolved)
            index.setdefault(audio_file.stem.replace(":", "_"), resolved)
    return index


def resolve_audio_path(raw_wav_field: str, file_index: Dict[str, str]) -> Optional[str]:
    """Resolve a CSV ``wav`` entry to an on-disk path, fixing ``:`` -> ``_`` mismatches."""
    if not raw_wav_field:
        return None
    raw_str = str(raw_wav_field).strip().replace("\\", "/")
    candidate_names: List[str] = []
    basename = raw_str.rsplit("/", 1)[-1]
    for name in (basename, basename.replace(":", "_")):
        if name not in candidate_names:
            candidate_names.append(name)
        stem = name.rsplit(".", 1)[0]
        if stem not in candidate_names:
            candidate_names.append(stem)

    for key in candidate_names:
        hit = file_index.get(key)
        if hit is not None:
            return hit
    return None


def load_doccano_language_tags(annotation_dir: str | Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load Doccano word/span language tags (AR/FR/EN) from ``language_annotation.zip``."""
    ann_path = Path(annotation_dir)
    if not ann_path.exists():
        return {}

    tag_map: Dict[str, List[Dict[str, Any]]] = {}
    for file_path in sorted(ann_path.rglob("*")):
        if file_path.suffix.lower() not in (".jsonl", ".json"):
            continue
        raw_text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not raw_text:
            continue
        records: List[Dict[str, Any]] = []
        if file_path.suffix.lower() == ".jsonl":
            for line in raw_text.splitlines():
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        else:
            try:
                loaded = json.loads(raw_text)
                if isinstance(loaded, list):
                    records = [r for r in loaded if isinstance(r, dict)]
                elif isinstance(loaded, dict):
                    records = [loaded]
            except json.JSONDecodeError:
                continue

        for rec in records:
            text_val = str(rec.get("text") or rec.get("wrd") or "").strip()
            utt_id = str(rec.get("id") or rec.get("ID") or rec.get("audio_id") or "").strip()
            labels = rec.get("label") or rec.get("labels") or rec.get("entities") or []
            if not isinstance(labels, list) or not labels:
                continue
            parsed_spans: List[Dict[str, Any]] = []
            for item in labels:
                if isinstance(item, (list, tuple)) and len(item) >= 3:
                    start, end, lang = int(item[0]), int(item[1]), str(item[2])
                    span_txt = text_val[start:end] if text_val else ""
                    parsed_spans.append({"start": start, "end": end, "lang": lang, "text": span_txt})
                elif isinstance(item, dict):
                    lang = str(item.get("label") or item.get("lang") or item.get("tag") or "")
                    start = int(item.get("start_offset", item.get("start", 0)))
                    end = int(item.get("end_offset", item.get("end", 0)))
                    span_txt = str(item.get("text") or (text_val[start:end] if text_val else ""))
                    if lang:
                        parsed_spans.append({"start": start, "end": end, "lang": lang, "text": span_txt})
            if not parsed_spans:
                continue
            if utt_id:
                tag_map[utt_id] = parsed_spans
            if text_val:
                tag_map[normalize_text(text_val)] = parsed_spans
    return tag_map


def _find_column(columns: Iterable[str], candidates: Tuple[str, ...]) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _classify_csv(csv_path: Path) -> Optional[Tuple[str, str]]:
    """Return ``(split, subset)`` for a discovered TunSwitch CSV file."""
    stem = csv_path.stem.lower()
    parent_str = "/".join(p.lower() for p in csv_path.parts[:-1])
    stem_tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if t]
    parent_tokens = [t for t in re.split(r"[^a-z0-9]+", parent_str) if t]
    all_tokens = set(stem_tokens + parent_tokens)

    if any(bad in all_tokens for bad in ("taric", "iwslt", "stac", "weakly")):
        return None

    if "train" in stem:
        split = "train"
    elif "dev" in stem or "valid" in stem:
        split = "dev"
    elif "test" in stem:
        split = "test"
    else:
        return None

    # Check filename stem first (test_wavs/ holds both TO and CS test CSVs).
    if (
        any(t in ("cs", "tunswitchcs", "codeswitched", "switched") for t in stem_tokens)
        or stem.startswith("cs")
        or stem.endswith("cs")
    ):
        subset = "cs"
    elif (
        any(t in ("to", "tunswitchto", "tunisianonly") for t in stem_tokens)
        or stem.startswith("to")
        or stem.endswith("to")
    ):
        subset = "to"
    elif any(t in ("tunswitchcs", "cs") for t in parent_tokens):
        subset = "cs"
    elif any(t in ("tunswitchto", "to") for t in parent_tokens) or "tunisian_only" in parent_str:
        subset = "to"
    else:
        return None

    return split, subset


def _format_lang_tags(
    utt_id: str,
    raw_text: str,
    norm_text: str,
    tag_map: Dict[str, List[Dict[str, Any]]],
) -> str:
    spans = tag_map.get(utt_id) or tag_map.get(norm_text) or tag_map.get(normalize_text(raw_text))
    if not spans:
        return "[]"
    compact = []
    for sp in spans:
        word = normalize_text(sp.get("text", ""))
        lang = str(sp.get("lang", "")).strip().upper()
        if word and lang:
            compact.append({"text": word, "lang": lang})
    return json.dumps(compact, ensure_ascii=False)


def prepare_manifests(
    raw_dir: str | Path,
    out_dir: str | Path,
    min_duration: float = 1.2,
    max_duration: float = 20.0,
    sample_rate: int = 16000,
    download: bool = False,
    cleanup_zips: bool = False,
) -> Dict[str, Any]:
    """Repair TunSwitch audio files, build cleaned CSV manifests, and fit ``vocab.json``."""
    import pandas as pd
    import soundfile as sf

    raw_path = Path(raw_dir)
    if download:
        extract_dir = download_and_extract_tunswitch(raw_path, cleanup_zips=cleanup_zips)
    else:
        extract_dir = raw_path / "extracted" if (raw_path / "extracted").exists() else raw_path

    audio_stats = convert_webm_to_wav(extract_dir, sample_rate=sample_rate)
    file_index = build_audio_index(extract_dir)
    tag_map = load_doccano_language_tags(extract_dir)

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {
        ("train", "cs"): [],
        ("train", "to"): [],
        ("dev", "cs"): [],
        ("dev", "to"): [],
        ("test", "cs"): [],
        ("test", "to"): [],
    }
    counters: Dict[str, int] = {
        "missing_audio": 0,
        "dropped_digits": 0,
        "dropped_empty": 0,
        "dropped_duration": 0,
    }

    for csv_path in sorted(extract_dir.rglob("*.csv")):
        classified = _classify_csv(csv_path)
        if classified is None:
            continue
        split, subset = classified
        df = pd.read_csv(csv_path)
        print(f"Matched CSV [{split}/{subset}]: {csv_path} ({len(df)} rows)")
        id_col = _find_column(df.columns, ("id", "utt_id"))
        wav_col = _find_column(df.columns, ("wav", "path", "audio", "file"))
        wrd_col = _find_column(df.columns, ("wrd", "text", "transcript", "sentence"))
        dur_col = _find_column(df.columns, ("duration", "dur"))
        if wav_col is None or wrd_col is None:
            continue

        for row_idx, row in df.iterrows():
            utt_id = str(row[id_col]) if id_col is not None else f"{subset}_{split}_{row_idx}"
            resolved = resolve_audio_path(str(row[wav_col]), file_index)
            if resolved is None:
                counters["missing_audio"] += 1
                continue

            raw_text = "" if pd.isna(row[wrd_col]) else str(row[wrd_col])
            if has_digits(raw_text):
                counters["dropped_digits"] += 1
                if split in ("train", "dev"):
                    continue
            norm_text = normalize_text(raw_text)
            if not norm_text:
                counters["dropped_empty"] += 1
                continue

            try:
                info = sf.info(resolved)
                duration = float(info.duration)
            except Exception:
                duration = float(row[dur_col]) if dur_col is not None else 0.0

            if split in ("train", "dev") and (duration < min_duration or duration > max_duration):
                counters["dropped_duration"] += 1
                continue

            resolved_path = Path(resolved).resolve()
            try:
                rel_wav = resolved_path.relative_to(extract_dir.resolve()).as_posix()
            except ValueError:
                rel_wav = resolved_path.name

            grouped[(split, subset)].append(
                {
                    "id": utt_id,
                    "wav": resolved,
                    "rel_wav": rel_wav,
                    "wrd": norm_text,
                    "raw_wrd": raw_text,
                    "duration": round(duration, 4),
                    "subset": subset,
                    "lang_tags": _format_lang_tags(utt_id, raw_text, norm_text, tag_map),
                }
            )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest_cols = ["id", "wav", "rel_wav", "wrd", "raw_wrd", "duration", "subset", "lang_tags"]

    def _write_df(rows: List[Dict[str, Any]], filename: str) -> pd.DataFrame:
        frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=manifest_cols)
        if not frame.empty:
            frame = frame.drop_duplicates(subset=["wav"]).reset_index(drop=True)
        frame.to_csv(out_path / filename, index=False)
        return frame

    train_df = _write_df(grouped[("train", "cs")] + grouped[("train", "to")], "train.csv")
    dev_cs_df = _write_df(grouped[("dev", "cs")], "dev_cs.csv")
    dev_to_df = _write_df(grouped[("dev", "to")], "dev_to.csv")
    dev_df = _write_df(grouped[("dev", "cs")] + grouped[("dev", "to")], "dev.csv")
    test_cs_df = _write_df(grouped[("test", "cs")], "test_cs.csv")
    test_to_df = _write_df(grouped[("test", "to")], "test_to.csv")

    tokenizer = CharTokenizer().fit(train_df["wrd"].tolist() if not train_df.empty else [])
    tokenizer.save(out_path / "vocab.json")

    def _hours(frame: pd.DataFrame) -> float:
        return round(float(frame["duration"].sum()) / 3600.0, 4) if not frame.empty else 0.0

    summary = {
        "audio_repair": audio_stats,
        "cleaning_counters": counters,
        "vocab_size": tokenizer.vocab_size,
        "splits": {
            "train": {"clips": int(len(train_df)), "hours": _hours(train_df)},
            "dev": {"clips": int(len(dev_df)), "hours": _hours(dev_df)},
            "dev_cs": {"clips": int(len(dev_cs_df)), "hours": _hours(dev_cs_df)},
            "dev_to": {"clips": int(len(dev_to_df)), "hours": _hours(dev_to_df)},
            "test_cs": {"clips": int(len(test_cs_df)), "hours": _hours(test_cs_df)},
            "test_to": {"clips": int(len(test_to_df)), "hours": _hours(test_to_df)},
        },
    }
    (out_path / "prep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def rebase_manifest_paths(manifests_dir: str | Path, audio_root: str | Path) -> Dict[str, int]:
    """Rewrite manifest ``wav`` paths to point to ``audio_root`` when mounted elsewhere."""
    manifests_path = Path(manifests_dir)
    audio_path = Path(audio_root)
    file_index: Optional[Dict[str, str]] = None
    stats = {"files_updated": 0, "rows_rebased": 0, "missing": 0}

    for csv_path in sorted(manifests_path.glob("*.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)

        if not rows or "wav" not in fieldnames:
            continue

        changed = False
        for row in rows:
            cur_wav = str(row.get("wav") or "").strip()
            if cur_wav and Path(cur_wav).exists():
                continue

            rebased: Optional[str] = None
            rel_wav = str(row.get("rel_wav") or "").strip().replace("\\", "/")
            if rel_wav:
                cand = audio_path / rel_wav
                if cand.exists():
                    rebased = str(cand.resolve())

            if rebased is None and "extracted/" in cur_wav.replace("\\", "/"):
                suffix = cur_wav.replace("\\", "/").rsplit("extracted/", 1)[-1]
                cand = audio_path / suffix
                if cand.exists():
                    rebased = str(cand.resolve())

            if rebased is None:
                if file_index is None:
                    file_index = build_audio_index(audio_path)
                rebased = resolve_audio_path(cur_wav, file_index)

            if rebased is not None:
                row["wav"] = rebased
                stats["rows_rebased"] += 1
                changed = True
            else:
                stats["missing"] += 1

        if changed:
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            stats["files_updated"] += 1

    return stats


def _find_audio_root(src_dir: Path, search_root: Path) -> Path:
    """Locate the extracted audio directory associated with a mounted manifest folder."""
    candidates = [
        src_dir.parent / "raw" / "extracted",
        src_dir.parent / "extracted",
        src_dir / "extracted",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    mount_root = src_dir
    for parent in src_dir.parents:
        if parent == search_root:
            break
        mount_root = parent

    for hit in sorted(mount_root.rglob("extracted")):
        if hit.is_dir():
            return hit
    return src_dir.parent


def locate_and_prepare_manifests(
    local_manifests_dir: str | Path = "data/manifests",
    search_roots: Tuple[str, ...] = ("/kaggle/input", "/kaggle/working"),
    stage_audio_to: Optional[str | Path] = None,
) -> Optional[Path]:
    """Find pre-built manifests (local or mounted Kaggle input) and rebase audio paths."""
    local_dir = Path(local_manifests_dir)
    train_csv = local_dir / "train.csv"
    vocab_json = local_dir / "vocab.json"

    if train_csv.exists() and vocab_json.exists():
        with train_csv.open("r", encoding="utf-8", newline="") as handle:
            first_row = next(csv.DictReader(handle), None)
        if first_row and first_row.get("wav") and Path(first_row["wav"]).exists():
            return local_dir

    for root_str in search_roots:
        root_path = Path(root_str)
        if not root_path.exists():
            continue
        for cand_train in sorted(root_path.rglob("train.csv")):
            src_dir = cand_train.parent
            if not (src_dir / "vocab.json").exists():
                continue

            audio_root = _find_audio_root(src_dir, root_path)
            if not any(audio_root.rglob("*.wav")):
                continue

            if src_dir.resolve() != local_dir.resolve():
                local_dir.mkdir(parents=True, exist_ok=True)
                for item in src_dir.glob("*.csv"):
                    shutil.copy2(item, local_dir / item.name)
                for extra_name in ("vocab.json", "prep_summary.json"):
                    extra_file = src_dir / extra_name
                    if extra_file.exists():
                        shutil.copy2(extra_file, local_dir / extra_name)

            if stage_audio_to is not None and str(audio_root).startswith("/kaggle/input"):
                stage_dir = Path(stage_audio_to)
                stage_parent = stage_dir.parent if stage_dir.parent.exists() else Path("/tmp")
                free_bytes = shutil.disk_usage(stage_parent).free
                if free_bytes >= 6 * (1024**3):
                    marker = stage_dir / ".staged"
                    if not marker.exists():
                        print(f"Staging audio from {audio_root} to local SSD {stage_dir}...")
                        stage_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copytree(audio_root, stage_dir, dirs_exist_ok=True)
                        marker.write_text("ok", encoding="utf-8")
                    audio_root = stage_dir
                else:
                    print(
                        f"Skipping SSD staging ({free_bytes / (1024**3):.1f} GB free < 6 GB); "
                        f"reading directly from {audio_root}."
                    )

            stats = rebase_manifest_paths(local_dir, audio_root)
            print(f"Prepared manifests from {src_dir} (audio_root={audio_root}): {stats}")
            return local_dir

    return None
