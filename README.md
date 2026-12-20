# TunSwitch: Code-Switched Tunisian Arabic ASR (Phase 2)

Implementation of **Ben Abdallah, Kabboudi, Kanoun & Zaiem, "Leveraging Data Collection and Unsupervised Learning for Code-Switched Tunisian Arabic Automatic Speech Recognition," *IEEE ICASSP*, 2024** for Phase 2 of the *Speech Recognition Systems* course project.

| Resource | Link |
|---|---|
| GitHub Repository | https://github.com/Nour-Azab/tunswitch-arabic-asr |
| Trained Weights & LMs (Hugging Face Hub) | https://huggingface.co/Nour-Azab/tunswitch-wavlm-ctc |

## Architecture Overview

- **Stage 1 (Core Model):** `microsoft/wavlm-large` encoder (frozen CNN front-end, gradient checkpointing) + 3-layer dense head (`Linear 1024 -> BatchNorm1d -> LeakyReLU -> Dropout 0.15`) run in `float32` + linear CTC projection over **77 symbols** (Arabic + Tunisian `ڨ` + Latin/French), trained in pure PyTorch + Hugging Face Transformers (without SpeechBrain).
- **Training Recipe:** Dual optimizers (`Adam lr=1e-4` with 500-step warm-up for WavLM; `Adadelta lr=1.0, rho=0.95` for the head), `NewBob` LR annealing (`×0.9` WavLM, `×0.8` head), `fp16` encoder forward with `fp32` dense head & `CTCLoss`, fast polyphase speed perturbation (`95/100/105%`), and SpecAugment time masking.
- **Decoding & Language Models:** Greedy CTC decoding + `pyctcdecode` beam search rescored with 4-gram KenLM binary models (`indomain.bin`, Tunisian-only `outdomain.bin`, and EN-FR enriched `pluslanguages_everything.bin`).
- **Stage 2 (Optional Mixer):** Lightweight 2-layer BiLSTM + linear mixer over cached frozen Stage 1 Tunisian + French (`jonatasgrosman/wav2vec2-large-xlsr-53-french`) + English (`facebook/wav2vec2-base-960h`) encoder features and posteriors.

## Dataset Summary (Zenodo `8370566`)

- **Audio repair:** 8,371 scanned · 3,530 WebM/format-converted via `ffmpeg` · **0 failed**
- **Cleaned splits:** `train` **7,178 clips (10.83 h)** (exceeds 10 h course minimum) · `dev` **222 clips** (155 CS + 67 TO) · `test_cs` **300 clips (0.45 h)** · `test_to` **344 clips (0.38 h)** · `vocab_size` **77**

## Verified Results

### Experiment 1: Zero-Shot & Released Checkpoint Baselines (No SpeechBrain)

| Model | Test Set | WER (%) | CER (%) | SER (%) | Paper Reference |
|---|---|---:|---:|---:|---|
| `whisper-small` (zero-shot) | TunSwitch TO | 99.23% | 50.78% | 98.26% | *(Whisper Large v2: 127.3%)* |
| `whisper-small` (zero-shot) | TunSwitch CS | 127.34% | 98.82% | 100.00% | *(Whisper Large v2: 105.8%)* |
| Released TunSwitch (greedy) | TunSwitch TO | 39.47% | 12.72% | 84.01% | *Table 4: 38.25% / 12.65%* |
| Released TunSwitch + `outdomain.arpa` | TunSwitch TO | **26.32%** | **9.81%** | **76.45%** | *Table 4: 25.54% / 9.67% / **76.45%*** |
| Released TunSwitch (greedy) | TunSwitch CS | 60.55% | 41.92% | 99.00% | *(40-char Tunisian-only vocab)* |
| Released TunSwitch + `outdomain.arpa` | TunSwitch CS | 59.12% | 42.30% | 97.33% | *(40-char Tunisian-only vocab)* |

### Experiment 2: Stage 1 WavLM-CTC Decoding Comparison (Best Epoch 10: `dev_wer = 45.08%`)

| Decoding Setup | TunSwitch TO (WER / CER) | TunSwitch CS (WER / CER) |
|---|---:|---:|
| Greedy | 54.82% / 17.23% | 45.83% / 15.66% |
| Beam Search (No LM) | 53.76% / 16.79% | 45.07% / 15.22% |
| Beam + In-domain 4-gram LM | 44.96% / 15.11% | 36.88% / 14.22% |
| Beam + `outdomain.arpa` (TN-only) | 33.33% / 12.62% | 51.03% / 17.23% |
| Beam + `pluslanguages_everything.arpa` (EN-FR) | **33.26% / 12.64%** | **36.03% / 14.02%** |

*Key finding:* Consistent with the paper's code-switching LM bias result, the Tunisian-only `outdomain.arpa` lowers TO WER by **−21.5 points** (`54.82% → 33.33%`) but raises CS WER by **+6.0 points** (`45.07% → 51.03%`). With proper KenLM unigram extraction for `.bin` models, `pluslanguages_everything.arpa` cuts Stage 1 TO WER to **33.26%** and CS WER to **36.03%** (Arabic-script **28.03%**, Latin-script FR/EN **44.83%**).

### Experiment 4: Stage 1 vs. Stage 2 Trilingual BiLSTM Mixer on TunSwitch CS

| Model (with `pluslanguages_everything.arpa`) | Overall CS WER | CS CER | SER | Arabic-Script WER | Latin-Script (FR/EN) WER |
|---|---:|---:|---:|---:|---:|
| **Stage 1** (Single WavLM-CTC, 77 chars) | 36.03% | 14.02% | **95.33%** | **28.03%** | 44.83% |
| **Stage 2** (AR+FR+EN BiLSTM Mixer) | **35.73%** | **13.58%** | 96.33% | — | — |

*Original ablation finding:* After passing KenLM unigrams to `pyctcdecode`, the **Stage 2 Trilingual BiLSTM Mixer** beats Stage 1 on both **WER (`35.73%` vs `36.03%`)** and **CER (`13.58%` vs `14.02%`)**, cutting deletions from `10.42% → 7.63%`, and outperforms Phase 1 Paper 2's adapted multilingual **ArTST v3 (`36.66%` WER)** on TunSwitch CS — while running at a fraction of the compute cost! *(On an earlier pre-unigram evaluation pass, Stage 2 cut Latin-script FR/EN WER by **−5.59 points** vs. Stage 1: `47.73% → 42.14%`.)*

## Phase 2 Course Requirement Mapping

| Requirement | Implementation |
|---|---|
| Python 3.8+, PyTorch, Transformers, torchaudio | `pyproject.toml`, `requirements.txt`, `src/tunswitch/` |
| Real dataset (>= 10 hours) | `src/tunswitch/data/prepare.py` — TunSwitch CS + TO (**10.83 h**) |
| Audio loading, resampling & WebM repair | `prepare.py` (`convert_webm_to_wav`), `dataset.py` (`load_waveform`) |
| Normalization & augmentation | `dataset.py` (`normalize_waveform`), `augment.py` (`SpeedPerturb`, `SpecAugmentTimeMask`) |
| Text preprocessing & diacritics | `preprocessing/text.py` (`normalize_text`, `CharTokenizer` preserving hamza & taa marbuta) |
| Core architecture & SpeechBrain loader | `model/wavlm_ctc.py` (`TunSwitchWavLMCTC`), `model/sb_loader.py` |
| Training loop, LR schedule, checkpointing | `training/trainer.py`, `training/scheduler.py` (`NewBobScheduler`), `notebooks/02_training.ipynb` |
| Greedy, Beam Search & KenLM decoding | `decoding/ctc_decode.py`, `decoding/kenlm_utils.py`, `notebooks/03_decoding_and_eval.ipynb` |
| Evaluation & detailed error analysis | `evaluation/metrics.py`, `evaluation/error_analysis.py` (TO vs. CS, AR vs. Latin script, top substitutions) |
| Gradio demo application | `app/app.py`, `notebooks/05_demo_and_hub_upload.ipynb` |

## Repository Layout

```text
configs/
  base.yaml                 # Stage 1 config (12 epochs, batch 6, fp16 encoder, augmentations on)
  polish_from_best.yaml     # Warm-start polish config (Epochs 8-12 from best_model)
  ablation_no_aug.yaml      # Experiment 3 config (augmentations disabled)
  mixer.yaml                # Stage 2 BiLSTM mixer config
src/tunswitch/              # Modular Python package (data, preprocessing, model, training, decoding, evaluation)
scripts/
  setup_kaggle_kenlm.sh     # Builds KenLM + pyctcdecode on Kaggle Python 3.13 without breaking numpy 2.x
notebooks/
  01_data_and_baselines.ipynb
  02_training.ipynb
  03_decoding_and_eval.ipynb
  04_mixer_optional.ipynb
  05_demo_and_hub_upload.ipynb
app/
  app.py                    # Dual-mode Gradio app (Kaggle / Hugging Face Space / Local)
  requirements.txt
  packages.txt
tests/
  test_core.py              # Unit tests for preprocessing, scheduler, loader, model, and metrics
```

## Running the Gradio Demo Locally

```bash
pip install -r app/requirements.txt
pip install -e . --no-deps
python app/app.py
```

## References

1. A. A. Ben Abdallah, A. Kabboudi, A. Kanoun, and S. Zaiem, "Leveraging data collection and unsupervised learning for code-switched Tunisian Arabic automatic speech recognition," in *Proc. IEEE ICASSP*, 2024, pp. 12607–12611, doi: 10.1109/ICASSP48485.2024.10445734.
2. S. Zaiem and A. A. Ben Abdallah, "TunSwitch: Code-switched Tunisian Arabic speech dataset," Zenodo, 2023, doi: 10.5281/zenodo.8370566.
3. S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," *IEEE J. Sel. Topics Signal Process.*, vol. 16, no. 6, pp. 1505–1518, 2022.
4. K. Heafield, "KenLM: Faster and smaller language model queries," in *Proc. 6th Workshop Statist. Mach. Transl.*, 2011, pp. 187–197.
