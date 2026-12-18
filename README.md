# TunSwitch: Code-Switched Tunisian Arabic ASR (Phase 2)

Implementation of **Ben Abdallah, Kabboudi, Kanoun & Zaiem, "Leveraging Data Collection and Unsupervised Learning for Code-Switched Tunisian Arabic Automatic Speech Recognition," *IEEE ICASSP*, 2024** for Phase 2 of the *Speech Recognition Systems* course project.

## Architecture Overview

- **Stage 1 (Core Model):** `microsoft/wavlm-large` encoder (frozen CNN front-end, gradient checkpointing) + 3-layer dense head (`Linear 1024 -> BatchNorm1d -> LeakyReLU -> Dropout 0.15`) + linear CTC projection, trained in pure PyTorch + Hugging Face Transformers (without SpeechBrain).
- **Training Recipe:** Dual optimizers (`Adam lr=1e-4` with 500-step warm-up for WavLM; `Adadelta lr=1.0, rho=0.95` for the head), `NewBob` LR annealing (`×0.9` WavLM, `×0.8` head), `fp16` forward pass with `fp32` `CTCLoss`, speed perturbation (`95/100/105%`), and SpecAugment time masking.
- **Decoding & Language Models:** Greedy CTC decoding + `pyctcdecode` beam search rescored with a 4-gram KenLM (`indomain.arpa` trained on normalized transcripts vs. released `outdomain.arpa`).
- **Stage 2 (Optional):** Lightweight 2-layer BiLSTM mixer over cached frozen Tunisian, French, and English features/posteriors.

## Phase 2 Course Requirement Mapping

| Requirement | Implementation |
|---|---|
| Python 3.8+, PyTorch, Transformers, torchaudio | `pyproject.toml`, `requirements.txt`, `src/tunswitch/` |
| Real dataset (>= 10 hours) | `src/tunswitch/data/prepare.py` — TunSwitch CS + TO (~10.67 h after `1.2–20 s` filter) |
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
  base.yaml                 # Stage 1 config (12 epochs, batch 6, fp16, augmentations on)
  ablation_no_aug.yaml      # Experiment 3 config (augmentations disabled)
  mixer.yaml                # Optional Stage 2 BiLSTM mixer config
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

## Running on Kaggle (Recommended for Training)

1. Import notebooks `01` through `05` in order on Kaggle with **Accelerator -> GPU T4** and **Internet -> On**.
2. Run `notebooks/01_data_and_baselines.ipynb` to download Zenodo `8370566`, repair the 2,240 WebM TO files, build manifests (~10.67 h), and evaluate zero-shot Whisper + the released SpeechBrain checkpoint.
3. Run `notebooks/02_training.ipynb` (~6.2 h on 1× T4) to train Stage 1 and save `best_model/`.
4. Run `notebooks/03_decoding_and_eval.ipynb` (attaching Notebook 02 output via *Add Input*) to train `indomain.arpa`, tune `(alpha, beta)` on dev, evaluate all decoding modes, and export `results/`.

## Running the Gradio Demo Locally

```bash
pip install -r app/requirements.txt
pip install -e . --no-deps
HF_REPO_ID=<your-hf-username>/tunswitch-wavlm-ctc python app/app.py
```

## Paper Baseline Targets (No Self-Training)

| Test Set | No LM (WER %) | In-domain LM (WER %) | Out-domain / Best LM (WER %) |
|---|---|---|---|
| TunSwitch TO | 41.45 | 36.18 | 26.64 |
| TunSwitch CS | 40.65 | — | 29.47 (with mixer) |

*(Note: The paper's Tunisian-only base model was trained on additional IWSLT, TARIC, and STAC corpora, so Stage 1 trained strictly on TunSwitch CS+TO may differ.)*

## References

1. A. A. Ben Abdallah, A. Kabboudi, A. Kanoun, and S. Zaiem, "Leveraging data collection and unsupervised learning for code-switched Tunisian Arabic automatic speech recognition," in *Proc. IEEE ICASSP*, 2024, pp. 12607–12611, doi: 10.1109/ICASSP48485.2024.10445734.
2. S. Zaiem and A. A. Ben Abdallah, "TunSwitch: Code-switched Tunisian Arabic speech dataset," Zenodo, 2023, doi: 10.5281/zenodo.8370566.
3. S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," *IEEE J. Sel. Topics Signal Process.*, vol. 16, no. 6, pp. 1505–1518, 2022.
4. K. Heafield, "KenLM: Faster and smaller language model queries," in *Proc. 6th Workshop Statist. Mach. Transl.*, 2011, pp. 187–197.
