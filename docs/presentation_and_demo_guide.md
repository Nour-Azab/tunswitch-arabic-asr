# TunSwitch Phase 2 — Presentation Split, Demo Script & Q&A Sheet

Companion guide to [`TunSwitch ASR - Phase 2 presentation.pptx`](../TunSwitch%20ASR%20-%20Phase%202%20presentation.pptx) and the live Hugging Face Space (`https://huggingface.co/spaces/Nour-Azab/tunswitch-asr`).

---

## 1. 10-Minute Presentation Plan (All 4 Team Members)

Matches the exact course rubric timing from `Final Project (1).pdf` (**10 min presentation + 5 min Q&A**):

| Time | Rubric Section | Slides | Speaker | Key Points to Hit |
|---|---|---|---|---|
| **0:00 – 2:00** *(2 min)* | Paper Selection Rationale | Slides 1–3 | **Nadine Mohamed** | Why Tunisian CS matters (`127.3%` zero-shot WER, 13.9% FR + 13.3% EN = 5× STAC); why TunSwitch complemented Whisper & ArTST (open CC BY 4.0 data, LMs, configs; distinct CTC + LM paradigm; fits free T4). |
| **2:00 – 3:00** *(1 min)* | Phase 1 Key Findings | Slide 4 | **Samaa Osama** | 4 takeaways: zero-shot collapse, CTC needs external LM, monolingual LM hurts CS (+6–7 pts), ArTST v3 set `36.66%` CS bar. |
| **3:00 – 5:00** *(2 min)* | Implementation & Architecture | Slides 5–6 | **Noureldin Ahmed** | Pure-PyTorch WavLM-Large + 3-layer dense CTC head (77 chars, no SpeechBrain) + Stage 2 trilingual BiLSTM mixer. Shaded `Ours` fixes: fp32 CTC head, NaN rollback, `1.2–20 s` filter, polyphase `19→20/21→20` (`6.5×` speedup). |
| **5:00 – 6:00** *(1 min)* | Dataset & Preprocessing | Slides 7–8 | **Samaa Osama** | Official Zenodo splits (`7,178` train clips = **10.83 h** ≥ 10 h rubric). 4 undocumented bugs fixed (3,530 WebM-as-WAV via `ffmpeg`, `:`→`_`, 64 missing dev clips, `.csv` bug). Keeping hamza & `ة`. |
| **6:00 – 9:00** *(3 min)* | Live Demonstration | Slides 9–10 | **Shams Nabih** | Live Gradio demo on `huggingface.co/spaces/Nour-Azab/tunswitch-asr`: TO clip Greedy vs. Beam+CS LM, CS clip `Out-domain` vs. `CS-Enriched` LM, Top-3 beam scores, quick mic recording. |
| **9:00 – 10:00** *(1 min)* | Results, Evaluation & Close | Slides 11–12 (+16–17 recap) | **Nadine Mohamed** (all wrap-up) | Exact Table 4 SER match (**76.45%**), Stage 1 **33.26%** TO / **36.03%** CS, **Stage 2 Mixer 35.73% CS** (beats Stage 1 & ArTST v3!), key challenges & open work. |
| **10:00 – 15:00** *(5 min)* | Q&A | Slides 13–15, 18–19 (backup) | **All** | Use the Q&A reference table below. |

> **Tip before presenting:** While recording your demo video (Section 2), snap a clean screenshot of the Gradio app showing an Arabic–French–English clip with Greedy vs. Beam+LM side-by-side and the Top-3 table, and drop it straight onto **Slide 10** in PowerPoint over the placeholder box!

---

## 2. ≤ 5-Minute Demo Video Recording Script (Target: ~4:15)

Record your screen + mic (e.g., OBS Studio or Windows Snipping Tool `Win+Shift+R`) on `https://huggingface.co/spaces/Nour-Azab/tunswitch-asr` (or the Kaggle Gradio link from Notebook 05 as backup).

| Timestamp | Action on Screen | What to Say |
|---|---|---|
| **0:00 – 0:30** | Show Space landing page & GitHub/HF Hub tabs briefly | *"Hi, this is our Phase 2 demo for TunSwitch — a pure-PyTorch WavLM-Large CTC system with 4-gram KenLM decoding for code-switched Tunisian Arabic, built without SpeechBrain. All weights, LMs, and our Stage 2 mixer are hosted on Hugging Face Hub."* |
| **0:30 – 1:30** | Click **`example_to_1.wav`**. Keep `Beam + CS-Enriched LM (Best)` (`beam_width=100`). Click **Transcribe**. Point to Greedy vs. Beam+LM. | *"First, a Tunisian-only read clip. Compare the raw greedy CTC output on the left with the 4-gram KenLM beam output on the right — notice how the language model cleans up character-level spelling errors and drops our TunSwitch TO WER from 54.8% down to 33.3%."* |
| **1:30 – 2:30** | Click **`example_cs_1.wav`**. First select **`Beam + Out-domain LM`** and click **Transcribe**. Then switch to **`Beam + CS-Enriched LM (Best)`** and click **Transcribe**. | *"Now watch a spontaneous Arabic-French-English code-switched clip. With the Tunisian-only out-domain LM, it suppresses Latin words — deletions jump from 8% to 23.5% (+6 WER points). Switching to the CS-enriched LM immediately recovers the embedded French and English words, cutting CS WER to 36.0% (and 35.7% with our Stage 2 trilingual mixer)."* |
| **2:30 – 3:10** | Hover/scroll over the **Top-3 Beam Hypotheses** table; optionally bump Beam Width slider (e.g., 50 → 100). | *"Here are the Top-3 beam hypotheses ranked by combined acoustic logit score and KenLM log-probability score, giving full transparency into how rescoring breaks ties."* |
| **3:10 – 3:55** | Switch Audio Input to **Microphone**, record a short phrase (e.g. a Tunisian/Arabic + English/French sentence like *"Salut, aujourd'hui we are presenting our speech project"* or Arabic greeting), click **Transcribe**. | *"It also supports live microphone recording in the browser, resampling automatically to 16 kHz mono and running end-to-end inference."* |
| **3:55 – 4:15** | Briefly show `huggingface.co/Nour-Azab/tunswitch-wavlm-ctc` model repo + README summary numbers. | *"Everything — Stage 1 weights, Stage 2 BiLSTM mixer, all three KenLM binary models with unigrams, and CSV results — is publicly available on Hugging Face Hub and GitHub. Thank you!"* |

---

## 3. 12 Likely Professor Q&A Questions & Concise Answers

1. **Why WavLM-Large instead of multilingual XLSR-53?**
   In the TunSwitch paper, WavLM-Large outperformed wav2vec 2.0 XLSR on Tunisian Arabic even though it was pre-trained on English — likely due to its masked speech prediction + denoising pre-training objective, which handles noisy spontaneous radio speech better. We then *add* French XLSR-53 in Stage 2 specifically for Latin code-switches.

2. **Why did you avoid SpeechBrain?**
   SpeechBrain's pinned dependencies (`scipy < 1.9`, older PyTorch/Transformers pins) conflict with current Kaggle Python 3.13 images (`numpy 2.1.3`, `transformers 5.20.2`). Re-implementing the exact 3-layer dense CTC head (`Linear 1024 → BatchNorm1d → LeakyReLU → Dropout 0.15`) in pure PyTorch let us load the released SpeechBrain weights cleanly and match Paper Table 4's exact **76.45%** automatic SER.

3. **Why use a 1.2–20 s length filter instead of the paper's 1.2–10 s?**
   The paper's 10 s cap discards 2.65 hours of valid TunSwitch CS training speech, dropping the training set to **8.10 h** — below the **10-hour course minimum**. Keeping clips up to 20 s gives us **10.83 h** (`7,178` clips) while still fitting comfortably in a 16 GB T4 at batch size 6.

4. **Why did Epoch 8 overflow to NaN, and how did you fix it?**
   Under mixed precision (`fp16`), the 3-layer `BatchNorm1d + LeakyReLU` dense head and `CTCLoss` produced exploding gradients at step 8,490. Moving `DenseCTCHead` and `CTCLoss` strictly into `float32` (`autocast(enabled=False)`), checking `torch.isfinite(total_norm)` before every optimizer step, and rolling back on NaN eliminated all NaNs for Epochs 8–12 and improved dev WER from `50.02%` → **`45.08%`**.

5. **How did you cut epoch time from 110 min to 16.8 min?**
   Two bottlenecks: (1) `torchaudio.functional.resample(wav, 16000, 16842)` has `gcd=2`, building an 8,421-phase CPU sinc filter per clip — replacing it with cached `torchaudio.transforms.Resample` using compact ratios (`19→20` and `21→20`, just 20 phases) slashed CPU time dramatically. (2) Staging WAVs onto `/tmp` local SSD instead of reading over `/kaggle/input` FUSE eliminated I/O stalls (`0.2%` data wait, **6.5× speedup**).

6. **Why did `outdomain.arpa` help TO by −21.5 pts yet hurt CS by +6.0 pts?**
   `outdomain.arpa` is trained purely on Tunisian Arabic text (Tunisiya corpus). On Tunisian-only read speech it fixes spelling and cuts WER from `54.82%` → `33.33%`. On code-switched speech it penalizes out-of-vocabulary French/English words, forcing CTC deletions to triple (`8.2% → 23.5%`). This directly reproduces the paper's code-switching LM bias result.

7. **What was the KenLM `.bin` unigrams bug you discovered?**
   Binary `.bin` KenLM files do not store the unigram word list inside the file, so `pyctcdecode` warns and loses word-boundary scoring accuracy. Writing a parser (`load_unigrams_from_arpa`) to save `.unigrams.txt` alongside every `.bin` and loading it automatically in `BeamCTCDecoder` dropped Stage 1 TO WER by **−6.03 pts** (`39.29% → 33.26%`), Stage 1 CS by **−2.22 pts**, and Stage 2 Mixer CS by **−3.21 pts** (`38.94% → 35.73%`).

8. **Why does Stage 2 Mixer beat Stage 1 — and how does it compare to ArTST v3?**
   Stage 2 freezes our Stage 1 Tunisian encoder alongside dedicated French (`wav2vec2-large-xlsr-53-french`) and English (`wav2vec2-base-960h`) encoders, training only a lightweight 2-layer BiLSTM mixer on CS speech. With proper unigrams it reaches **35.73% WER / 13.58% CER**, beating Stage 1 on both metrics (cutting deletions `10.4% → 7.6%`) and edging past Phase 1 Paper 2's adapted multilingual **ArTST v3 (`36.66%` WER)** — without 14–21 days of 4×A100 pre-training.

9. **Why is Stage 1's TO WER (33.26%) higher than the released checkpoint (26.32%)?**
   The released checkpoint was trained on ~175 hours of labeled data (TunSwitch + IWSLT 2022 + TARIC + STAC) plus 153 h of pseudo-labeled TV audio. Our Stage 1 trained strictly on **10.83 h** (TunSwitch train only) on a single free T4 — yet on **code-switched speech**, our 77-char model beats the released 40-char checkpoint by **−23 pts** (`36.03%` vs. `59.12%`).

10. **Why is automatic SER so high (81–96%)?**
    SER counts an entire utterance as wrong if even *one* character differs. In dialectal Arabic with no standard orthography, harmless spelling variants (like hamza forms or vowel letters) inflate automatic SER dramatically. In the paper's human evaluation, Tunisian raters judged `65.5%` of TO sentences acceptable (`34.5%` human SER vs. `76.45%` automatic).

11. **Did you run the self-training step on 153 h of unlabelled TV audio?**
    No — intentionally left out of scope because pseudo-labeling and retraining on 153+ hours exceeds free Kaggle weekly GPU quotas (and in the paper's Table 4, self-training only added ~1.1 pts WER compared to ~15 pts from KenLM).

12. **What are the biggest fairness and bias gaps remaining?**
    Two key gaps: (a) **Script/code-switching gap** — Stage 1 scores `28.03%` WER on Arabic-script words vs. `44.83%` on embedded Latin FR/EN words (+16.8 pts). (b) **Missing demographics** — TunSwitch reports no speaker gender, age, or regional dialect metadata (beyond 89 TO volunteers), so we cannot audit gender/age disparities directly; we also recommend testing cross-dialect bias (e.g., Egyptian speech) in future work.
