"""Gradio demo app for TunSwitch Code-Switched Tunisian Arabic ASR.

Runs in three modes:
  1. Kaggle notebook  -> loads weights from /kaggle/input/**/best_model or local folder, launches with share=True
  2. Hugging Face Space -> downloads weights from HF_REPO_ID via huggingface_hub
  3. Local machine    -> loads MODEL_DIR or HF_REPO_ID and runs on GPU or CPU
"""

from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd
import torch
import torch.nn.functional as F

# Allow running directly as `python app/app.py` without pip-installing the package.
for candidate in (Path(__file__).resolve().parent / "src", Path(__file__).resolve().parent.parent / "src", Path.cwd() / "src"):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from tunswitch.data.dataset import load_waveform, normalize_waveform
from tunswitch.decoding.ctc_decode import BeamCTCDecoder, greedy_decode
from tunswitch.model.wavlm_ctc import TunSwitchWavLMCTC

try:
    import spaces

    GPU = spaces.GPU(duration=60)
except ImportError:
    GPU = lambda fn: fn

SR = 16_000
IN_KAGGLE = Path("/kaggle").exists()
HF_REPO_ID = os.environ.get("HF_REPO_ID", "Nour-Azab/tunswitch-wavlm-ctc")
MODEL_DIR_ENV = os.environ.get("MODEL_DIR", "")
LM_DIR_ENV = os.environ.get("LM_DIR", "")

DECODING_MODES = [
    "Beam + CS-Enriched LM (Best)",
    "Beam + Out-domain LM",
    "Beam + In-domain LM",
    "Beam (No LM)",
    "No LM (Greedy)",
]

_STATE: Dict[str, Any] = {
    "model": None,
    "tokenizer": None,
    "decoders": {},
    "lm_status": "",
    "model_source": "",
}


def _find_model_dir() -> Path:
    if MODEL_DIR_ENV and Path(MODEL_DIR_ENV).exists():
        return Path(MODEL_DIR_ENV)
    for local_cand in (
        Path("checkpoints/base/best_model"),
        Path("checkpoints/best_model"),
        Path("best_model"),
    ):
        if (local_cand / "model.pt").exists():
            return local_cand
    for hit in glob.glob("/kaggle/input/**/best_model/model.pt", recursive=True):
        return Path(hit).parent
    for hit in glob.glob("/kaggle/working/**/best_model/model.pt", recursive=True):
        return Path(hit).parent

    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(repo_id=HF_REPO_ID)
    return Path(downloaded)


def _find_lm_paths(model_dir: Path) -> Dict[str, Optional[Path]]:
    search_roots = [model_dir, Path("arpas"), Path("data")]
    if LM_DIR_ENV:
        search_roots.insert(0, Path(LM_DIR_ENV))

    lm_files = {
        "cs_enriched": ("pluslanguages_everything.bin", "pluslanguages_everything.arpa"),
        "outdomain": ("outdomain.bin", "outdomain.arpa"),
        "indomain": ("indomain.bin", "indomain.arpa"),
    }
    found: Dict[str, Optional[Path]] = {k: None for k in lm_files}
    for key, filenames in lm_files.items():
        for filename in filenames:
            for root in search_roots:
                cand = root / filename
                if cand.exists():
                    found[key] = cand
                    break
            if found[key] is not None:
                break
            if IN_KAGGLE:
                hits = glob.glob(f"/kaggle/**/{filename}", recursive=True)
                if hits:
                    found[key] = Path(hits[0])
                    break
    return found


def _load_resources() -> None:
    if _STATE["model"] is not None:
        return

    model_dir = _find_model_dir()
    model, tokenizer = TunSwitchWavLMCTC.from_pretrained(model_dir, map_location="cpu")
    if tokenizer is None:
        raise RuntimeError(f"vocab.json not found in {model_dir}")
    model = model.to("cpu").eval()

    _STATE["model"] = model
    _STATE["tokenizer"] = tokenizer
    _STATE["model_source"] = str(model_dir)

    lm_paths = _find_lm_paths(model_dir)
    decoders: Dict[str, Optional[BeamCTCDecoder]] = {}
    notes: List[str] = []

    try:
        decoders["Beam (No LM)"] = BeamCTCDecoder(tokenizer=tokenizer, kenlm_model_path=None)
        if lm_paths["cs_enriched"] is not None:
            decoders["Beam + CS-Enriched LM (Best)"] = BeamCTCDecoder(
                tokenizer=tokenizer,
                kenlm_model_path=lm_paths["cs_enriched"],
                alpha=0.5,
                beta=1.0,
            )
            notes.append(f"CS-enriched LM: `{lm_paths['cs_enriched'].name}`")
        if lm_paths["outdomain"] is not None:
            decoders["Beam + Out-domain LM"] = BeamCTCDecoder(
                tokenizer=tokenizer,
                kenlm_model_path=lm_paths["outdomain"],
                alpha=0.5,
                beta=1.0,
            )
            notes.append(f"out-domain LM: `{lm_paths['outdomain'].name}`")
        if lm_paths["indomain"] is not None:
            decoders["Beam + In-domain LM"] = BeamCTCDecoder(
                tokenizer=tokenizer,
                kenlm_model_path=lm_paths["indomain"],
                alpha=0.5,
                beta=1.0,
            )
            notes.append(f"in-domain LM: `{lm_paths['indomain'].name}`")
    except Exception as exc:
        notes.append(f"KenLM/pyctcdecode unavailable ({exc}); using greedy fallback")

    _STATE["decoders"] = decoders
    _STATE["lm_status"] = ", ".join(notes) if notes else "Greedy only (no .bin/.arpa LM files found)"


def _discover_examples() -> List[List[str]]:
    examples_dir = Path(__file__).resolve().parent / "examples"
    if not examples_dir.exists():
        return []
    clips = sorted(
        p
        for p in examples_dir.iterdir()
        if p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".webm", ".m4a")
    )
    return [[str(clip)] for clip in clips]


@GPU
@torch.no_grad()
def transcribe(
    audio_path: Optional[str],
    decoding_mode: str,
    beam_width: int,
) -> Tuple[str, str, pd.DataFrame, str]:
    empty_df = pd.DataFrame(columns=["rank", "text", "logit_score", "lm_score"])
    if not audio_path:
        return "", "", empty_df, "Upload an audio file or record with your microphone first."

    t0 = time.time()
    try:
        _load_resources()
    except Exception as exc:
        return "", "", empty_df, f"Model load error: {exc}"

    wav = load_waveform(audio_path, sample_rate=SR)
    if wav.numel() < SR // 4:
        return "", "", empty_df, "Audio is shorter than 0.25 s; please record or upload a longer clip."

    wav = normalize_waveform(wav).unsqueeze(0)
    wav_lens = torch.tensor([wav.size(1)], dtype=torch.long)

    model: TunSwitchWavLMCTC = _STATE["model"]
    tokenizer = _STATE["tokenizer"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        if device == "cuda":
            model.to(device)
        wav_dev = wav.to(device)
        lens_dev = wav_lens.to(device)
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            logits, out_lens = model(waveforms=wav_dev, waveform_lengths=lens_dev)
        log_probs = F.log_softmax(logits.float(), dim=-1).cpu()
        out_lens_cpu = out_lens.cpu()
    finally:
        if device == "cuda":
            model.to("cpu")

    greedy_text = greedy_decode(log_probs, out_lens_cpu, tokenizer)[0]
    lp_np = log_probs[0, : int(out_lens_cpu[0].item())].numpy()

    decoders: Dict[str, Optional[BeamCTCDecoder]] = _STATE["decoders"]
    selected_decoder = decoders.get(decoding_mode)
    if selected_decoder is None and decoding_mode != "No LM (Greedy)":
        selected_decoder = decoders.get("Beam (No LM)")

    if selected_decoder is not None:
        nbest_rows = selected_decoder.decode_nbest(lp_np, beam_width=int(beam_width), n_best=3)
        beam_text = nbest_rows[0]["text"] if nbest_rows else greedy_text
        top3_df = pd.DataFrame(nbest_rows)
    else:
        beam_text = greedy_text
        top3_df = pd.DataFrame(
            [{"rank": 1, "text": greedy_text, "logit_score": 0.0, "lm_score": 0.0}]
        )

    elapsed = time.time() - t0
    info = (
        f"Audio: {wav.size(1) / SR:.2f} s | Latency: {elapsed:.2f} s on {device.upper()} | "
        f"Source: `{_STATE['model_source']}` | {_STATE['lm_status']}"
    )
    return greedy_text, beam_text, top3_df, info


with gr.Blocks(title="TunSwitch Code-Switched Tunisian ASR") as demo:
    gr.Markdown(
        "# TunSwitch: Code-Switched Tunisian Arabic ASR\n"
        "Pure-PyTorch **WavLM-Large + 3-layer Dense CTC Head + 4-gram KenLM** "
        "(Ben Abdallah et al., ICASSP 2024). Upload Tunisian Arabic or Arabic-French-English "
        "code-switched speech, or record from your microphone."
    )
    with gr.Row():
        with gr.Column():
            audio_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio Input")
            mode_dd = gr.Dropdown(
                choices=DECODING_MODES,
                value="Beam + CS-Enriched LM (Best)",
                label="Beam / Language Model Mode",
            )
            beam_slider = gr.Slider(
                minimum=10,
                maximum=150,
                value=100,
                step=10,
                label="Beam Width",
            )
            run_btn = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            with gr.Row():
                greedy_out = gr.Textbox(label="Greedy Output (No LM)", lines=4, rtl=True)
                beam_out = gr.Textbox(label="Beam + LM Output", lines=4, rtl=True)
            top3_out = gr.Dataframe(
                label="Top-3 Beam Hypotheses with Scores",
                headers=["rank", "text", "logit_score", "lm_score"],
                wrap=True,
            )
            status_md = gr.Markdown()

    examples = _discover_examples()
    if examples:
        gr.Examples(examples=examples, inputs=[audio_in], label="Tunisian Example Clips")

    run_btn.click(
        fn=transcribe,
        inputs=[audio_in, mode_dd, beam_slider],
        outputs=[greedy_out, beam_out, top3_out, status_md],
    )
    gr.Markdown(
        "*Test WER (beam + CS-enriched 4-gram KenLM): "
        "**TunSwitch TO 33.26%** (CER 12.64%) · "
        "**TunSwitch CS 36.03%** Stage 1 / **35.73%** Stage 2 Mixer (CER 13.58%).*"
    )


# Pre-load weights and KenLM decoders on CPU at startup so ZeroGPU quota
# is only spent on inference rather than downloading from Hugging Face Hub.
try:
    _load_resources()
except Exception as _exc:
    print(f"Warning: deferred resource loading due to startup error: {_exc}")

if __name__ == "__main__":
    demo.queue().launch()
