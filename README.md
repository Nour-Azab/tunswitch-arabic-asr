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
| Beam + In-domain 4-gram LM | 47.55% / 15.96% | 39.08% / 14.80% |
| Beam + `outdomain.arpa` (TN-only) | 39.55% / 14.22% | 50.50% / 17.18% |
| Beam + `pluslanguages_everything.arpa` (EN-FR) | **39.29% / 14.21%** | **38.25% / 14.78%** |

*Key finding:* Consistent with the paper's code-switching LM bias result, the Tunisian-only `outdomain.arpa` lowers TO WER by **−15.3 points** (`54.82% → 39.55%`) but raises CS WER by **+5.4 points** (`45.07% → 50.50%`). Our single **10.83 h** Stage 1 model (**38.25% CS WER**) outperforms zero-shot Whisper (`127.34%`), the released Tunisian-only model (`59.12%`), and Phase 1 Paper 2's multilingual ArTST v3 zero-shot (`40.68%`).

### Experiment 4: Stage 1 vs. Stage 2 Trilingual BiLSTM Mixer on TunSwitch CS

| Model (with `pluslanguages_everything.arpa`) | Overall CS WER | CS CER | Arabic-Script WER | Latin-Script (FR/EN) WER |
|---|---:|---:|---:|---:|
| **Stage 1** (Single WavLM-CTC, 77 chars) | **38.25%** | **14.78%** | **30.57%** | 47.73% |
| **Stage 2** (AR+FR+EN BiLSTM Mixer) | 38.94% | 14.88% | 33.93% | **42.14% (−5.59 pts)** |

*Original ablation finding:* Adding frozen French & English CTC encoders cuts **Latin-script (FR/EN) error rate by 5.59 points** (`47.73% → 42.14%`), while trading off `+3.36 points` on Arabic-script words (`30.57% → 33.93%`) — showing why Stage 1 remains slightly stronger overall while Stage 2 excels on code-switched foreign words.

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
