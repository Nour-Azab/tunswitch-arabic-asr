---
title: TunSwitch Code-Switched Tunisian ASR
emoji: 🎙️
colorFrom: indigo
colorTo: yellow
license: apache-2.0
short_description: Code-switched Tunisian Arabic ASR (WavLM-Large CTC + 4-gram KenLM, ICASSP 2024)
sdk: gradio
sdk_version: 5.23.3
python_version: "3.10"
app_file: app.py
pinned: false
---

# TunSwitch: Code-Switched Tunisian Arabic ASR

Interactive Gradio demo for our Phase 2 pure-PyTorch reproduction and extension of **Ben Abdallah, Kabboudi, Kanoun & Zaiem, IEEE ICASSP 2024**.

- **Trained weights, Stage 2 BiLSTM mixer & 4-gram KenLMs:** https://huggingface.co/Nour-Azab/tunswitch-wavlm-ctc
- **GitHub repository:** https://github.com/Nour-Azab/tunswitch-arabic-asr

## Features
- Upload any audio file or record directly from your microphone
- Built-in Tunisian-only (`TO`) and Arabic–French–English code-switched (`CS`) example clips
- Side-by-side **Greedy CTC** vs. **Beam Search + 4-gram KenLM** decoding (`CS-Enriched`, `Out-domain`, `In-domain`)
- Adjustable beam width and **Top-3 beam hypotheses** with acoustic and LM scores

## Verified Test Results (Beam + CS-Enriched 4-gram KenLM)
| Subset | Stage 1 WavLM-CTC | Stage 2 Trilingual BiLSTM Mixer |
|---|---:|---:|
| TunSwitch TO (344 clips) | **33.26%** WER / 12.64% CER | — |
| TunSwitch CS (300 clips) | 36.03% WER / 14.02% CER | **35.73%** WER / **13.58%** CER |
