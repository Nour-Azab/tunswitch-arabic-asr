#!/usr/bin/env python3
"""Build the 19-slide TunSwitch Phase 2 PowerPoint deck matching the exact
editorial design system of ``Arabic Dialect ASR - Phase 2 presentation.pptx``.

Pure Python stdlib + headless Chrome/Edge for crisp 1920x1080 PNG rendering,
including properly shaped Arabic RTL text and inline SVG diagrams/charts.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
REF_PPTX = ROOT / "Arabic Dialect ASR - Phase 2 presentation.pptx"
OUT_PPTX = ROOT / "TunSwitch ASR - Phase 2 presentation.pptx"
PREVIEW_HTML = ROOT / "docs" / "presentation_slides.html"
SLIDE_PNG_DIR = ROOT / "build" / "slides_png"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def find_browser() -> str:
    for cand in CHROME_CANDIDATES:
        if Path(cand).exists():
            return cand
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found.")


# ---------------------------------------------------------------------------
# SVG Helpers (exact verified numbers from Notebooks 01-05 / README.md)
# ---------------------------------------------------------------------------

def svg_architecture() -> str:
    return """
<svg viewBox="0 0 1728 455" width="100%" height="455" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arr-o" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#C86A28"/>
    </marker>
    <marker id="arr-n" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#5D7289"/>
    </marker>
  </defs>

  <!-- Stage 1 container -->
  <rect x="4" y="6" width="1720" height="205" rx="18" fill="#FFFFFF" stroke="#DFDED7" stroke-width="1.5"/>
  <text x="34" y="40" font-size="15" font-weight="700" letter-spacing="1.8" fill="#B05519">STAGE 1 (CORE MODEL) · END-TO-END PURE PYTORCH</text>

  <!-- Stage 1 Boxes -->
  <rect x="34" y="72" width="232" height="106" rx="14" fill="#F6F5F0" stroke="#CFD0CA" stroke-width="1.5"/>
  <text x="150" y="114" text-anchor="middle" font-size="22" font-weight="700" fill="#13263C">16 kHz Waveform</text>
  <text x="150" y="146" text-anchor="middle" font-size="17" fill="#546577">Mono, zero-mean norm</text>

  <line x1="266" y1="125" x2="316" y2="125" stroke="#C86A28" stroke-width="3" marker-end="url(#arr-o)"/>

  <rect x="322" y="72" width="300" height="106" rx="14" fill="#13263C"/>
  <text x="472" y="114" text-anchor="middle" font-size="22" font-weight="700" fill="#F4F3EE">WavLM-Large</text>
  <text x="472" y="146" text-anchor="middle" font-size="17" fill="#E5924C">Frozen CNN · 317M · fp16</text>

  <line x1="622" y1="125" x2="672" y2="125" stroke="#C86A28" stroke-width="3" marker-end="url(#arr-o)"/>

  <rect x="678" y="72" width="320" height="106" rx="14" fill="#F6F5F0" stroke="#CFD0CA" stroke-width="1.5"/>
  <text x="838" y="112" text-anchor="middle" font-size="22" font-weight="700" fill="#13263C">3 × 1024 Dense Head</text>
  <text x="838" y="144" text-anchor="middle" font-size="16" fill="#546577">BN · LeakyReLU · Drop 0.15 (fp32)</text>

  <line x1="998" y1="125" x2="1048" y2="125" stroke="#C86A28" stroke-width="3" marker-end="url(#arr-o)"/>

  <rect x="1054" y="72" width="276" height="106" rx="14" fill="#13263C"/>
  <text x="1192" y="114" text-anchor="middle" font-size="22" font-weight="700" fill="#F4F3EE">CTC Projection</text>
  <text x="1192" y="146" text-anchor="middle" font-size="17" fill="#E5924C">77 chars (AR + ڨ + Latin)</text>

  <line x1="1330" y1="125" x2="1380" y2="125" stroke="#C86A28" stroke-width="3" marker-end="url(#arr-o)"/>

  <rect x="1386" y="72" width="308" height="106" rx="14" fill="#FBEADB" stroke="#C86A28" stroke-width="1.8"/>
  <text x="1540" y="114" text-anchor="middle" font-size="22" font-weight="700" fill="#13263C">Beam + 4-gram KenLM</text>
  <text x="1540" y="146" text-anchor="middle" font-size="17" fill="#8C4111">pyctcdecode + unigrams</text>

  <!-- Connector from WavLM Stage 1 to Stage 2 -->
  <path d="M 472 178 L 472 228 L 240 228 L 240 264" fill="none" stroke="#5D7289" stroke-width="2.2" stroke-dasharray="7 6" marker-end="url(#arr-n)"/>
  <rect x="292" y="213" width="166" height="28" rx="14" fill="#F6F5F0" stroke="#CFD0CA"/>
  <text x="375" y="232" text-anchor="middle" font-size="13" font-weight="700" fill="#46596C">FROZEN &amp; REUSED</text>

  <!-- Stage 2 container -->
  <rect x="4" y="246" width="1720" height="202" rx="18" fill="#FFFFFF" stroke="#B7C2CC" stroke-width="1.6" stroke-dasharray="9 7"/>
  <text x="34" y="280" font-size="15" font-weight="700" letter-spacing="1.8" fill="#46596C">STAGE 2 (TRILINGUAL MIXER) · FEW-SHOT CODE-SWITCHING FUSION</text>

  <!-- Three frozen encoders -->
  <rect x="34" y="298" width="414" height="39" rx="10" fill="#13263C"/>
  <text x="241" y="324" text-anchor="middle" font-size="16" font-weight="600" fill="#F4F3EE">Stage 1 Tunisian WavLM-CTC (frozen)</text>

  <rect x="34" y="346" width="414" height="39" rx="10" fill="#EEF1F4" stroke="#B7C2CC"/>
  <text x="241" y="372" text-anchor="middle" font-size="16" font-weight="600" fill="#13263C">French XLSR-53 CTC (frozen)</text>

  <rect x="34" y="394" width="414" height="39" rx="10" fill="#EEF1F4" stroke="#B7C2CC"/>
  <text x="241" y="420" text-anchor="middle" font-size="16" font-weight="600" fill="#13263C">English Wav2Vec2-960h CTC (frozen)</text>

  <!-- Arrows merging into Concat -->
  <path d="M 448 318 L 502 318 L 502 365 L 542 365" fill="none" stroke="#5D7289" stroke-width="2.2" marker-end="url(#arr-n)"/>
  <line x1="448" y1="365" x2="542" y2="365" stroke="#5D7289" stroke-width="2.2" marker-end="url(#arr-n)"/>
  <path d="M 448 414 L 502 414 L 502 365" fill="none" stroke="#5D7289" stroke-width="2.2"/>

  <rect x="548" y="308" width="330" height="114" rx="14" fill="#F6F5F0" stroke="#CFD0CA" stroke-width="1.5"/>
  <text x="713" y="356" text-anchor="middle" font-size="22" font-weight="700" fill="#13263C">Align &amp; Concat</text>
  <text x="713" y="388" text-anchor="middle" font-size="17" fill="#546577">Hidden features + posteriors</text>

  <line x1="878" y1="365" x2="932" y2="365" stroke="#C86A28" stroke-width="3" marker-end="url(#arr-o)"/>

  <rect x="938" y="308" width="392" height="114" rx="14" fill="#13263C"/>
  <text x="1134" y="356" text-anchor="middle" font-size="22" font-weight="700" fill="#F4F3EE">2-Layer BiLSTM Mixer</text>
  <text x="1134" y="388" text-anchor="middle" font-size="17" fill="#E5924C">Only trainable part · CS train set</text>

  <line x1="1330" y1="365" x2="1380" y2="365" stroke="#C86A28" stroke-width="3" marker-end="url(#arr-o)"/>

  <rect x="1386" y="308" width="308" height="114" rx="14" fill="#FBEADB" stroke="#C86A28" stroke-width="1.8"/>
  <text x="1540" y="356" text-anchor="middle" font-size="22" font-weight="700" fill="#13263C">Linear CTC + CS LM</text>
  <text x="1540" y="388" text-anchor="middle" font-size="17" fill="#8C4111">35.73% WER · 13.58% CER</text>
</svg>
"""


def svg_training_flow() -> str:
    steps = [
        ("16 kHz Audio + Speed Perturb", "95 / 100 / 105% polyphase · /tmp SSD", "#F6F5F0", "#13263C", "#546577", "#CFD0CA"),
        ("WavLM-Large Encoder (fp16)", "Frozen CNN · gradient checkpointing", "#13263C", "#F4F3EE", "#E5924C", "#13263C"),
        ("Dense Head + CTCLoss (fp32)", "NaN grad-norm guard · auto-rollback", "#FFFFFF", "#13263C", "#546577", "#C86A28"),
        ("Dual Optimizer + NewBob LR", "Adam 1e-4 (500 warm-up) · Adadelta 1.0", "#F6F5F0", "#13263C", "#546577", "#CFD0CA"),
        ("Best Dev WER Checkpoint", "Epoch 10: 45.08% WER · 15.98% CER", "#FBEADB", "#13263C", "#8C4111", "#C86A28"),
    ]
    parts = [
        '<svg viewBox="0 0 540 620" width="100%" height="620" xmlns="http://www.w3.org/2000/svg">',
        '<defs><marker id="tf-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#C86A28"/></marker></defs>',
    ]
    y = 14
    for i, (title, sub, bg, fg, sfg, border) in enumerate(steps):
        parts.append(f'<rect x="20" y="{y}" width="500" height="88" rx="14" fill="{bg}" stroke="{border}" stroke-width="1.8"/>')
        parts.append(f'<text x="270" y="{y + 39}" text-anchor="middle" font-size="22" font-weight="700" fill="{fg}">{html.escape(title)}</text>')
        parts.append(f'<text x="270" y="{y + 68}" text-anchor="middle" font-size="16" fill="{sfg}">{html.escape(sub)}</text>')
        if i < len(steps) - 1:
            parts.append(f'<line x1="270" y1="{y + 88}" x2="270" y2="{y + 122}" stroke="#C86A28" stroke-width="3" marker-end="url(#tf-arr)"/>')
        y += 126
    parts.append("</svg>")
    return "\n".join(parts)


def svg_augmentation() -> str:
    # Build clean waveform polyline
    import math
    def wave_path(freq: float, amp: float, y0: float, x_start: float, x_end: float, n: int = 160) -> str:
        pts = []
        for i in range(n + 1):
            t = i / n
            x = x_start + t * (x_end - x_start)
            env = math.sin(math.pi * t) ** 0.7 * (0.45 + 0.55 * abs(math.sin(t * 9.5)))
            y = y0 - env * amp * math.sin(t * freq * math.pi * 2)
            pts.append(f"{x:.1f},{y:.1f}")
        return "M " + " L ".join(pts)

    # Build 50 Hz frame bars for SpecAugment visualization
    bars = []
    masked = set(range(12, 20)) | set(range(41, 47))
    for i in range(58):
        x = 62 + i * 16.5
        h = 26 + int(56 * abs(math.sin(i * 0.42 + 0.8)) * (0.55 + 0.45 * math.cos(i * 0.17)))
        y = 148 - h
        if i in masked:
            bars.append(f'<rect x="{x:.1f}" y="52" width="12" height="96" rx="2" fill="#E5924C" opacity="0.28"/>')
            bars.append(f'<rect x="{x:.1f}" y="{y}" width="12" height="{h}" rx="2" fill="#C86A28" opacity="0.65"/>')
        else:
            bars.append(f'<rect x="{x:.1f}" y="{y}" width="12" height="{h}" rx="2" fill="#13263C" opacity="0.88"/>')
    bars_svg = "\n".join(bars)

    return f"""
<svg viewBox="0 0 1040 590" width="100%" style="max-height:700px; display:block;" xmlns="http://www.w3.org/2000/svg">
  <!-- Panel 1: Polyphase Speed Perturbation -->
  <rect x="0" y="0" width="1040" height="278" rx="16" fill="#FAF9F5" stroke="#E4E3DC" stroke-width="1.4"/>
  <text x="34" y="38" font-size="16" font-weight="700" letter-spacing="1.4" fill="#B05519">1 · POLYPHASE SPEED PERTURBATION (TRAINING ONLY)</text>

  <!-- 95% -->
  <rect x="34" y="64" width="126" height="44" rx="10" fill="#FBEADB" stroke="#C86A28"/>
  <text x="97" y="92" text-anchor="middle" font-size="18" font-weight="700" fill="#8C4111">95% slower</text>
  <path d="{wave_path(13.5, 22, 86, 184, 790)}" fill="none" stroke="#C86A28" stroke-width="2.4"/>
  <text x="818" y="92" font-size="17" font-weight="600" fill="#13263C">Ratio 19 → 20 (20 phases)</text>

  <!-- 100% -->
  <rect x="34" y="132" width="126" height="44" rx="10" fill="#13263C"/>
  <text x="97" y="160" text-anchor="middle" font-size="18" font-weight="700" fill="#F4F3EE">100% orig</text>
  <path d="{wave_path(15.0, 22, 154, 184, 750)}" fill="none" stroke="#13263C" stroke-width="2.4"/>
  <text x="818" y="160" font-size="17" font-weight="600" fill="#13263C">16 kHz mono waveform</text>

  <!-- 105% -->
  <rect x="34" y="200" width="126" height="44" rx="10" fill="#FBEADB" stroke="#C86A28"/>
  <text x="97" y="228" text-anchor="middle" font-size="18" font-weight="700" fill="#8C4111">105% faster</text>
  <path d="{wave_path(16.8, 22, 222, 184, 710)}" fill="none" stroke="#C86A28" stroke-width="2.4"/>
  <text x="818" y="228" font-size="17" font-weight="600" fill="#13263C">Ratio 21 → 20 (20 phases)</text>

  <!-- Panel 2: SpecAugment Time Masking -->
  <rect x="0" y="302" width="1040" height="282" rx="16" fill="#FAF9F5" stroke="#E4E3DC" stroke-width="1.4"/>
  <text x="34" y="340" font-size="16" font-weight="700" letter-spacing="1.4" fill="#B05519">2 · SPECAUGMENT TIME MASKING ON ENCODER FRAMES (50 Hz)</text>

  <g transform="translate(0, 326)">
    <line x1="56" y1="148" x2="1018" y2="148" stroke="#CFD0CA" stroke-width="1.6"/>
    {bars_svg}
    <text x="328" y="182" text-anchor="middle" font-size="16" font-weight="700" fill="#B05519">Mask 1 (≤15 frames)</text>
    <text x="790" y="182" text-anchor="middle" font-size="16" font-weight="700" fill="#B05519">Mask 2 (≤15 frames)</text>
    <text x="536" y="222" text-anchor="middle" font-size="17" fill="#546577">WavLM built-in apply_spec_augment = False  ·  clean outer mask prevents crash on short clips</text>
  </g>
</svg>
"""


def svg_training_curve() -> str:
    dev_wer = [81.28, 68.22, 59.72, 57.15, 54.61, 50.91, 50.02, 46.49, 47.21, 45.08, 45.56, 45.83]
    dev_cer = [32.17, 26.45, 21.97, 20.36, 19.45, 18.10, 18.14, 16.66, 16.83, 15.98, 16.04, 15.92]

    x0, x1 = 78, 760
    y0, y1 = 44, 344
    y_min, y_max = 0, 90

    def px(ep: int) -> float:
        return x0 + (ep - 1) / 11 * (x1 - x0)

    def py(val: float) -> float:
        return y1 - (val - y_min) / (y_max - y_min) * (y1 - y0)

    wer_pts = " ".join(f"{px(i+1):.1f},{py(v):.1f}" for i, v in enumerate(dev_wer))
    cer_pts = " ".join(f"{px(i+1):.1f},{py(v):.1f}" for i, v in enumerate(dev_cer))

    grid = []
    for tick in [0, 20, 40, 60, 80]:
        yy = py(tick)
        grid.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#E6E5DE" stroke-width="1.2"/>')
        grid.append(f'<text x="{x0-12}" y="{yy+5:.1f}" text-anchor="end" font-size="14" fill="#637383">{tick}%</text>')
    xticks = [
        f'<text x="{px(ep):.1f}" y="{y1+26}" text-anchor="middle" font-size="14" fill="#637383">{ep}</text>'
        for ep in range(1, 13)
    ]

    split_x = (px(7) + px(8)) / 2
    best_x, best_y = px(10), py(45.08)
    best_cy = py(15.98)

    wer_dots = "\n".join(
        f'<circle cx="{px(i+1):.1f}" cy="{py(v):.1f}" r="4.5" fill="#13263C"/>'
        for i, v in enumerate(dev_wer)
    )
    cer_dots = "\n".join(
        f'<circle cx="{px(i+1):.1f}" cy="{py(v):.1f}" r="4" fill="#C86A28"/>'
        for i, v in enumerate(dev_cer)
    )

    return f"""
<svg viewBox="0 0 800 415" width="100%" style="flex:1; min-height:460px; display:block;" xmlns="http://www.w3.org/2000/svg">
  {''.join(grid)}
  <line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#B8B9B2" stroke-width="1.5"/>
  {''.join(xticks)}
  <text x="{(x0+x1)/2}" y="400" text-anchor="middle" font-size="15" font-weight="600" fill="#546577">Epoch</text>

  <!-- Polish split marker -->
  <line x1="{split_x:.1f}" y1="{y0}" x2="{split_x:.1f}" y2="{y1}" stroke="#B05519" stroke-width="2" stroke-dasharray="6 5"/>
  <rect x="{split_x-78:.1f}" y="{y0+2}" width="156" height="26" rx="13" fill="#FBEADB" stroke="#C86A28"/>
  <text x="{split_x:.1f}" y="{y0+20}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#8C4111">fp32 head + polish</text>

  <!-- Lines -->
  <polyline fill="none" stroke="#13263C" stroke-width="3.2" points="{wer_pts}"/>
  <polyline fill="none" stroke="#C86A28" stroke-width="3.2" points="{cer_pts}"/>
  {wer_dots}
  {cer_dots}

  <!-- Highlight Epoch 10 -->
  <circle cx="{best_x:.1f}" cy="{best_y:.1f}" r="9" fill="#E5924C" stroke="#FFFFFF" stroke-width="2.5"/>
  <rect x="{best_x-74:.1f}" y="{best_y-48:.1f}" width="148" height="32" rx="8" fill="#13263C"/>
  <text x="{best_x:.1f}" y="{best_y-27:.1f}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#F4F3EE">Best: 45.08% WER</text>
  <circle cx="{best_x:.1f}" cy="{best_cy:.1f}" r="7.5" fill="#C86A28" stroke="#FFFFFF" stroke-width="2"/>
  <text x="{best_x:.1f}" y="{best_cy+28:.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="#8C4111">15.98% CER</text>

  <!-- Start labels -->
  <text x="{px(1)+8:.1f}" y="{py(81.28)-10:.1f}" font-size="13" font-weight="700" fill="#13263C">81.3%</text>
  <text x="{px(1)+8:.1f}" y="{py(32.17)-10:.1f}" font-size="13" font-weight="700" fill="#C86A28">32.2%</text>

  <!-- Legend -->
  <line x1="560" y1="22" x2="588" y2="22" stroke="#13263C" stroke-width="3.2"/>
  <text x="596" y="27" font-size="14" font-weight="600" fill="#13263C">Dev WER (%)</text>
  <line x1="690" y1="22" x2="718" y2="22" stroke="#C86A28" stroke-width="3.2"/>
  <text x="726" y="27" font-size="14" font-weight="600" fill="#C86A28">Dev CER</text>
</svg>
"""


def svg_decoding_bars() -> str:
    # (label, to_wer, cs_wer, cs_highlight)
    groups = [
        ("Greedy", 54.82, 45.83, False),
        ("Beam\nno LM", 53.76, 45.07, False),
        ("In-dom\nLM", 44.96, 36.88, False),
        ("Out-dom\nLM", 33.33, 51.03, True),
        ("CS-Enr.\nLM", 33.26, 36.03, False),
        ("Stage 2\nMixer", None, 35.73, False),
    ]
    x0, x1 = 68, 772
    y0, y1 = 56, 336
    y_max = 62

    def py(v: float) -> float:
        return y1 - (v / y_max) * (y1 - y0)

    parts = ['<svg viewBox="0 0 800 415" width="100%" style="flex:1; min-height:460px; display:block;" xmlns="http://www.w3.org/2000/svg">']
    for tick in [0, 15, 30, 45, 60]:
        yy = py(tick)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#E6E5DE" stroke-width="1.2"/>')
        parts.append(f'<text x="{x0-10}" y="{yy+5:.1f}" text-anchor="end" font-size="14" fill="#637383">{tick}%</text>')
    parts.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#B8B9B2" stroke-width="1.5"/>')

    gw = (x1 - x0) / len(groups)
    bw = 36
    for i, (label, to_v, cs_v, hl) in enumerate(groups):
        cx = x0 + (i + 0.5) * gw
        if to_v is not None:
            bx_to = cx - bw - 3
            bx_cs = cx + 3
            top_to = py(to_v)
            parts.append(f'<rect x="{bx_to:.1f}" y="{top_to:.1f}" width="{bw}" height="{y1-top_to:.1f}" rx="5" fill="#13263C"/>')
            parts.append(f'<text x="{bx_to+bw/2:.1f}" y="{top_to-7:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#13263C">{to_v:.1f}</text>')
        else:
            bx_cs = cx - bw / 2
        top_cs = py(cs_v)
        cs_color = "#C84B28" if hl else "#E5924C"
        parts.append(f'<rect x="{bx_cs:.1f}" y="{top_cs:.1f}" width="{bw}" height="{y1-top_cs:.1f}" rx="5" fill="{cs_color}"/>')
        parts.append(f'<text x="{bx_cs+bw/2:.1f}" y="{top_cs-7:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{"#9E2F14" if hl else "#8C4111"}">{cs_v:.1f}</text>')
        if hl:
            parts.append(f'<text x="{bx_cs+bw/2:.1f}" y="{top_cs-24:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#9E2F14">bias ▲</text>')

        lines = label.split("\n")
        for li, line in enumerate(lines):
            parts.append(f'<text x="{cx:.1f}" y="{y1+23+li*17}" text-anchor="middle" font-size="13.5" font-weight="600" fill="#415263">{html.escape(line)}</text>')

    # Legend
    parts.append('<rect x="470" y="12" width="16" height="16" rx="4" fill="#13263C"/>')
    parts.append('<text x="494" y="25" font-size="14" font-weight="600" fill="#13263C">TunSwitch TO</text>')
    parts.append('<rect x="612" y="12" width="16" height="16" rx="4" fill="#E5924C"/>')
    parts.append('<text x="636" y="25" font-size="14" font-weight="600" fill="#8C4111">TunSwitch CS</text>')
    parts.append('<text x="420" y="400" text-anchor="middle" font-size="13.5" fill="#637383">Lower is better · Out-domain Tunisian LM hurts CS by +6.0 pts vs. beam no LM</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_script_breakdown() -> str:
    return """
<svg viewBox="0 0 640 232" width="100%" style="display:block;" xmlns="http://www.w3.org/2000/svg">
  <!-- Arabic bar -->
  <text x="0" y="34" font-size="20" font-weight="700" fill="#13263C">Arabic-script words</text>
  <text x="640" y="34" text-anchor="end" font-size="16" fill="#637383">2,915 ref words</text>
  <rect x="0" y="48" width="530" height="42" rx="8" fill="#ECEBE4"/>
  <rect x="0" y="48" width="248" height="42" rx="8" fill="#13263C"/>
  <text x="546" y="77" font-size="23" font-weight="800" fill="#13263C">28.03%</text>

  <!-- Latin bar -->
  <text x="0" y="132" font-size="20" font-weight="700" fill="#13263C">Latin FR / EN words</text>
  <text x="640" y="132" text-anchor="end" font-size="16" fill="#637383">1,412 ref words</text>
  <rect x="0" y="146" width="530" height="42" rx="8" fill="#ECEBE4"/>
  <rect x="0" y="146" width="396" height="42" rx="8" fill="#C86A28"/>
  <text x="546" y="175" font-size="23" font-weight="800" fill="#B05519">44.83%</text>

  <!-- Gap marker cleanly below bar -->
  <line x1="248" y1="204" x2="396" y2="204" stroke="#B05519" stroke-width="2.2"/>
  <line x1="248" y1="196" x2="248" y2="212" stroke="#B05519" stroke-width="2.2"/>
  <line x1="396" y1="196" x2="396" y2="212" stroke="#B05519" stroke-width="2.2"/>
  <text x="322" y="227" text-anchor="middle" font-size="14.5" font-weight="700" fill="#B05519">+16.8 pt gap</text>
</svg>
"""


# ---------------------------------------------------------------------------
# Slide HTML & Notes Definition (19 slides, exact timing = 10 min + backup)
# ---------------------------------------------------------------------------

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 1920px; height: 1080px; overflow: hidden;
  font-family: "Segoe UI", "Inter", Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.slide {
  width: 1920px; height: 1080px; padding: 74px 96px 68px 96px;
  display: flex; flex-direction: column; position: relative;
}
.light { background: #F6F5F0; color: #13263C; }
.dark { background: #13263C; color: #F4F3EE; }
.terra { background: #E68345; color: #16181A; }

.kicker {
  font-size: 17px; font-weight: 700; letter-spacing: 0.14em;
  text-transform: uppercase; margin-bottom: 14px;
}
.light .kicker { color: #B05519; }
.dark .kicker { color: #E5924C; }
.terra .kicker { color: #1D2228; opacity: 0.85; }

h1 {
  font-size: 74px; font-weight: 700; line-height: 1.07; letter-spacing: -0.025em;
}
h2 {
  font-size: 50px; font-weight: 700; line-height: 1.12; letter-spacing: -0.02em;
  margin-bottom: 34px; max-width: 1620px;
}
h3 { font-size: 26px; font-weight: 700; margin-bottom: 10px; line-height: 1.25; }

.body-text { font-size: 21px; line-height: 1.48; color: #405264; }
.dark .body-text { color: #C2D0DE; }
.muted { font-size: 18px; line-height: 1.45; color: #5B6B7B; }
.dark .muted { color: #9FB0C2; }

.card {
  background: #FFFFFF; border: 1.4px solid #DFDED7; border-radius: 18px;
  padding: 28px 32px;
}
.dark-card {
  background: #1B334E; border: 1.4px solid #2D4A6A; border-radius: 18px;
  padding: 32px 36px;
}
.callout-navy {
  background: #13263C; color: #F4F3EE; border-radius: 18px;
  padding: 38px 38px; display: flex; flex-direction: column; justify-content: center;
}
.big-stat {
  font-size: 78px; font-weight: 800; line-height: 1.0; letter-spacing: -0.03em;
  color: #E5924C; margin: 12px 0 18px 0;
}
.light .big-stat-terra {
  font-size: 62px; font-weight: 800; line-height: 1.0; letter-spacing: -0.03em;
  color: #B05519; margin-bottom: 12px;
}

table {
  width: 100%; border-collapse: separate; border-spacing: 0;
  border: 1.4px solid #DFDED7; border-radius: 16px; overflow: hidden;
  background: #FFFFFF; font-size: 20px;
}
th {
  background: #ECEBE4; color: #4B5B6B; font-weight: 700;
  text-align: left; padding: 17px 22px; border-bottom: 1.4px solid #DFDED7;
  font-size: 18px;
}
th.th-navy { background: #13263C; color: #F4F3EE; }
td {
  padding: 17px 22px; border-bottom: 1px solid #E9E8E1;
  color: #25384B; vertical-align: top; line-height: 1.38;
}
tr:last-child td { border-bottom: none; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
td.hl { background: #F7D7C0; color: #13263C; font-weight: 700; }
tr.row-hl td { background: #FCF0E6; }
tr.row-hl td.tag { color: #B05519; font-weight: 700; }

.rtl { direction: rtl; unicode-bidi: isolate; font-family: "Segoe UI", Tahoma, Arial, sans-serif; }
.mono { font-family: "Cascadia Code", Consolas, monospace; font-size: 0.92em; }
.row { display: flex; gap: 28px; }
.col { display: flex; flex-direction: column; gap: 24px; }
.grow { flex: 1; }
.footer-line { margin-top: auto; padding-top: 22px; font-size: 18px; color: #5B6B7B; line-height: 1.4; }
.dark .footer-line { color: #9FB0C2; }

.step-item { display: flex; gap: 22px; align-items: flex-start; margin-bottom: 24px; }
.step-num {
  font-size: 26px; font-weight: 800; color: #B05519; min-width: 28px; line-height: 1.2;
}
.step-body { font-size: 21px; line-height: 1.45; color: #2B3E52; }

.card-num {
  font-size: 22px; font-weight: 800; color: #E5924C; margin-bottom: 10px;
  font-variant-numeric: tabular-nums;
}
.pill {
  display: inline-block; padding: 6px 14px; border-radius: 999px;
  font-size: 14px; font-weight: 700; letter-spacing: 0.04em;
}
.pill-amber { background: #FBEADB; color: #8C4111; border: 1px solid #E5924C; }
.pill-dark { background: #1E3A58; color: #F2A154; border: 1px solid #3B5B7E; }
.slide-no {
  position: absolute; bottom: 26px; right: 44px; font-size: 15px;
  font-weight: 600; opacity: 0.48;
}
"""


def build_slides() -> List[Tuple[str, str, str]]:
    """Return list of (slide_html_body, alt_descr, speaker_notes)."""
    slides: List[Tuple[str, str, str]] = []

    # 1. Title (Dark)
    slides.append((
        """
<div class="slide dark" style="justify-content:center;">
  <div style="margin-top:auto; margin-bottom:auto; max-width:1420px;">
    <div class="kicker" style="margin-bottom:24px;">Speech Recognition Systems · Phase 2</div>
    <h1 style="margin-bottom:30px;">Code-switched Tunisian Arabic<br>speech recognition</h1>
    <p style="font-size:29px; line-height:1.42; color:#C4D2E0; max-width:1180px;">
      Reproducing TunSwitch (<span style="color:#F4F3EE;">Ben Abdallah et al., IEEE ICASSP 2024</span>) —<br>
      WavLM-CTC, 4-gram KenLM &amp; Trilingual BiLSTM Mixer
    </p>
  </div>
  <div style="border-top:1px solid #2A435F; padding-top:26px; display:flex; justify-content:space-between; align-items:center;">
    <div style="font-size:22px; color:#E8EEF4; font-weight:600; letter-spacing:0.01em;">
      Nadine Mohamed &nbsp;·&nbsp; Shams Nabih &nbsp;·&nbsp; Samaa Osama &nbsp;·&nbsp; Noureldin Ahmed
    </div>
    <div style="font-size:19px; color:#9FB0C2;">Alexandria University · Faculty of Engineering</div>
  </div>
</div>
""",
        "Speech Recognition Systems Phase 2: Code-switched Tunisian Arabic speech recognition (TunSwitch, ICASSP 2024). Nadine Mohamed, Shams Nabih, Samaa Osama, Noureldin Ahmed.",
        """Speaker: Nadine (Slides 1-3, ~2 min total).

Suggested 10-minute team split (everyone speaks):
- Nadine: Slides 1-3 (Paper selection, 2 min) + Slides 11-12 (Core results, 1 min)
- Samaa: Slide 4 (Phase 1 findings, 1 min) + Slides 7-8 (Dataset & preprocessing, 1 min)
- Noureldin: Slides 5-6 (Architecture & training, 2 min)
- Shams: Slides 9-10 (Live demo, 3 min)
- All: Slides 13-17 highlights + 5-min Q&A (Slides 18-19 are backup).

Opening line: "Tunisian speakers naturally mix Arabic, French, and English inside a single sentence — and off-the-shelf multilingual ASR models collapse on it. Today we present our pure-PyTorch reproduction and extension of TunSwitch, ICASSP 2024." """
    ))

    # 2. Paper Selection - Why this problem (Light)
    slides.append((
        """
<div class="slide light">
  <div class="kicker">Paper Selection · Why This Problem</div>
  <h2>Multilingual ASR fails on code-switched Tunisian</h2>
  <div class="row grow" style="align-items:stretch; margin-top:6px;">
    <div class="col" style="flex:1.15; justify-content:space-between;">
      <div class="card grow" style="display:flex; flex-direction:column; justify-content:center;">
        <h3>1 · Severe data scarcity</h3>
        <p class="body-text">Very few public annotated Maghrebi Arabic corpora exist. Most benchmarks focus on read MSA or Egyptian/Levantine speech.</p>
      </div>
      <div class="card grow" style="display:flex; flex-direction:column; justify-content:center;">
        <h3>2 · Real trilingual code-switching</h3>
        <p class="body-text">Spontaneous Tunisian mixes <strong>13.9% French</strong> and <strong>13.3% English</strong> words inline — roughly <strong>5×</strong> more code-switching than STAC.</p>
      </div>
      <div class="card grow" style="display:flex; flex-direction:column; justify-content:center;">
        <h3>3 · No spelling standard</h3>
        <p class="body-text">The same Tunisian word has multiple valid spellings, inflating automatic WER. In the paper, human SER is <strong>34.5%</strong> vs. <strong>76.5%</strong> automatic on TO.</p>
      </div>
    </div>
    <div class="callout-navy" style="flex:0.85;">
      <div class="kicker" style="color:#E5924C; margin-bottom:8px;">whisper-small zero-shot · TunSwitch CS</div>
      <div class="big-stat" style="font-size:96px;">127.3%</div>
      <p style="font-size:23px; line-height:1.46; color:#D4DFEB; margin-bottom:28px;">
        Zero-shot WER exceeds 100% due to hallucinations and script mismatches on code-switched speech.
      </p>
      <div style="border-top:1px solid #2D4A6A; padding-top:22px; display:flex; gap:36px;">
        <div>
          <div style="font-size:32px; font-weight:800; color:#F4F3EE;">99.2%</div>
          <div style="font-size:16px; color:#9FB0C2; margin-top:4px;">whisper-small · TO</div>
        </div>
        <div>
          <div style="font-size:32px; font-weight:800; color:#F4F3EE;">105.8%</div>
          <div style="font-size:16px; color:#9FB0C2; margin-top:4px;">Whisper Large v2 · CS (paper)</div>
        </div>
      </div>
    </div>
  </div>
</div>
""",
        "Multilingual ASR fails on code-switched Tunisian: 127.3% zero-shot WER for whisper-small on CS, 99.2% on TO, and 105.8% for Whisper Large v2.",
        """Speaker: Nadine (~0:45).
Highlight the three core problems TunSwitch tackles together: data scarcity, true trilingual Arabic-French-English code-switching (5x denser than STAC), and lack of spelling standardization. Point to the 127.3% zero-shot WER — off-the-shelf Whisper hallucinates rather than transcribing."""
    ))

    # 3. Paper Selection - Three papers comparison (Light)
    slides.append((
        """
<div class="slide light">
  <div class="kicker">Paper Selection · Three Papers, One Implementation</div>
  <h2>Why TunSwitch complemented our Phase 1 papers</h2>
  <table style="margin-bottom:28px;">
    <thead>
      <tr>
        <th style="width:20%;">Dimension</th>
        <th style="width:26%;">Paper 1: Whisper<br><span style="font-weight:400;font-size:15px;">Interspeech 2025</span></th>
        <th style="width:26%;">Paper 2: ArTST<br><span style="font-weight:400;font-size:15px;">ACL 2025</span></th>
        <th class="th-navy" style="width:28%;">TunSwitch (Implemented)<br><span style="font-weight:400;font-size:15px;color:#E5924C;">IEEE ICASSP 2024</span></th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Architecture</strong></td>
        <td>Whisper-small enc-dec, 244M</td>
        <td>ArTST (SpeechT5), ~155M</td>
        <td class="hl">WavLM-large + CTC head, 317M</td>
      </tr>
      <tr>
        <td><strong>Input</strong></td>
        <td>80-bin log-Mel spectrogram</td>
        <td>Raw waveform</td>
        <td>Raw waveform (16 kHz)</td>
      </tr>
      <tr>
        <td><strong>Decoding</strong></td>
        <td>Autoregressive, no external LM</td>
        <td>Decoder (+ char LM)</td>
        <td class="hl">CTC beam + 4-gram KenLM</td>
      </tr>
      <tr>
        <td><strong>Code-switching</strong></td>
        <td>Not studied</td>
        <td>Evaluated on 3 sets incl. TunSwitch</td>
        <td class="hl">Core focus + trilingual mixer</td>
      </tr>
      <tr>
        <td><strong>Pre-training cost</strong></td>
        <td>None (OpenAI weights)</td>
        <td>14–21 days on 4 × A100</td>
        <td>None (Microsoft WavLM weights)</td>
      </tr>
      <tr>
        <td><strong>Open artifacts</strong></td>
        <td>Code, models, processed data</td>
        <td>Models &amp; fairseq scripts</td>
        <td class="hl">Code, models, configs, LMs, data</td>
      </tr>
    </tbody>
  </table>
  <div class="row">
    <div class="card grow">
      <h3>Fully open benchmark</h3>
      <p class="body-text" style="font-size:19px;">The only Arabic CS candidate with public CC BY 4.0 data, LMs, configs, and checkpoints.</p>
    </div>
    <div class="card grow">
      <h3>Fits one free Kaggle T4</h3>
      <p class="body-text" style="font-size:19px;">Fine-tuning WavLM-Large needs no pre-training from scratch — realistic under free GPU quotas.</p>
    </div>
    <div class="card grow">
      <h3>Distinct CTC + LM paradigm</h3>
      <p class="body-text" style="font-size:19px;">Directly contrasts single-pass CTC + KenLM against our Phase 1 encoder-decoder models.</p>
    </div>
  </div>
</div>
""",
        "Comparison table of Paper 1 Whisper, Paper 2 ArTST, and TunSwitch ICASSP 2024.",
        """Speaker: Nadine (~0:50).
Explain why we screened ~12 candidates and chose TunSwitch: unlike Hamed et al. (no code) or ACL 2024 distillation (404 repo), TunSwitch releases everything openly under CC BY 4.0. It also gives us an encoder-only CTC + KenLM architecture to compare directly against encoder-decoder Whisper and ArTST."""
    ))

    # 4. Phase 1 Key Findings (Dark)
    slides.append((
        """
<div class="slide dark">
  <div class="kicker">Phase 1 · Key Findings</div>
  <h2>What our Phase 1 analysis pointed to</h2>
  <div style="display:grid; grid-template-columns:1fr 1fr; gap:26px; margin-top:8px;">
    <div class="dark-card">
      <div class="card-num">01</div>
      <h3 style="color:#F4F3EE;">Off-the-shelf models collapse</h3>
      <p class="body-text">Whisper Large v2 (<strong>105.8%</strong> CS) and MMS-1B (<strong>102.0%</strong> CS) fail zero-shot on Tunisian; dialect-specific adaptation is mandatory.</p>
    </div>
    <div class="dark-card">
      <div class="card-num">02</div>
      <h3 style="color:#F4F3EE;">CTC needs an external LM</h3>
      <p class="body-text">Single-pass CTC decoding is fast, but an external 4-gram KenLM drives the largest WER gain (<strong>−15 to −21 pts</strong>).</p>
    </div>
    <div class="dark-card">
      <div class="card-num">03</div>
      <h3 style="color:#F4F3EE;">Monolingual LMs penalize CS</h3>
      <p class="body-text">A Tunisian-only LM improves read TO speech but raises CS WER by <strong>+6–7 pts</strong> by suppressing French and English words.</p>
    </div>
    <div class="dark-card">
      <div class="card-num">04</div>
      <h3 style="color:#F4F3EE;">ArTST v3 set the CS bar</h3>
      <p class="body-text">Phase 1 Paper 2’s multilingual ArTST v3 scored <strong>40.68%</strong> direct and <strong>36.66%</strong> adapted WER on TunSwitch CS.</p>
    </div>
  </div>
  <div style="margin-top:auto; background:#192F47; border-left:5px solid #E5924C; border-radius:10px; padding:22px 28px; font-size:21px; line-height:1.45; color:#DDE6EF;">
    <strong style="color:#E5924C;">Our plan:</strong> Re-implement TunSwitch in pure PyTorch (no SpeechBrain), verify the released checkpoint, evaluate all 4 LM setups, and compare Stage 2’s trilingual mixer directly against Stage 1.
  </div>
</div>
""",
        "Four Phase 1 key findings driving our TunSwitch implementation plan.",
        """Speaker: Samaa (~1:00).
Walk through the four takeaways from Phase 1 that directly shaped our experiments: (1) zero-shot failure, (2) external LM necessity for CTC, (3) monolingual LM bias against code-switching, and (4) the 36.66% ArTST v3 benchmark on TunSwitch CS that we can directly compare against."""
    ))

    # 5. Implementation - Architecture (Light)
    slides.append((
        f"""
<div class="slide light">
  <div class="kicker">Implementation · Architecture</div>
  <h2 style="margin-bottom:24px;">WavLM-Large + 3-layer CTC head, plus a trilingual mixer</h2>
  {svg_architecture()}
  <div class="row" style="margin-top:26px;">
    <div class="card grow" style="padding:24px 30px;">
      <h3>Stage 1 · Core model (pure PyTorch)</h3>
      <p class="body-text" style="font-size:19px;">Replaces SpeechBrain with <span class="mono">microsoft/wavlm-large</span> + a SpeechBrain-compatible 3-layer dense CTC head over <strong>77 characters</strong> (Arabic, Tunisian <span class="rtl">ڨ</span>, Latin FR/EN). Loads released weights directly.</p>
    </div>
    <div class="card grow" style="padding:24px 30px;">
      <h3>Stage 2 · Trilingual BiLSTM mixer</h3>
      <p class="body-text" style="font-size:19px;">Caches representations from frozen Tunisian, French (<span class="mono">xlsr-53-french</span>), and English (<span class="mono">wav2vec2-base-960h</span>) encoders, training only a lightweight 2-layer BiLSTM on TunSwitch CS.</p>
    </div>
  </div>
</div>
""",
        "Two-stage TunSwitch architecture diagram: Stage 1 WavLM-Large CTC with KenLM and Stage 2 trilingual BiLSTM mixer.",
        """Speaker: Noureldin (~1:00).
Explain both stages cleanly. Stage 1 is a raw-waveform WavLM-Large encoder with frozen CNN front-end, a 3-layer dense CTC head running in fp32, and a 4-gram KenLM beam decoder — built in pure PyTorch with zero SpeechBrain dependency. Stage 2 freezes three monolingual encoders (TN, FR, EN) and trains only a 2-layer BiLSTM mixer to fuse them on code-switched speech."""
    ))

    # 6. Implementation - Training (Light)
    slides.append((
        f"""
<div class="slide light">
  <div class="kicker">Implementation · Training</div>
  <h2 style="margin-bottom:22px;">Dual optimizers, fp32 CTC stability, and a 6.5× speedup</h2>
  <div class="row grow" style="align-items:center;">
    <div style="width:540px; flex-shrink:0;">
      {svg_training_flow()}
    </div>
    <div class="grow">
      <table style="font-size:19px;">
        <thead>
          <tr>
            <th style="width:22%;">Setting</th>
            <th style="width:36%;">Paper / Released Config</th>
            <th style="width:42%;">Ours (Kaggle T4)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Loss</strong></td>
            <td>CTC (blank = 0)</td>
            <td>Same</td>
          </tr>
          <tr>
            <td><strong>Optimizers</strong></td>
            <td>Adam 1e-4 (WavLM) + Adadelta 1.0 (head)</td>
            <td>Same + 500-step WavLM warm-up</td>
          </tr>
          <tr>
            <td><strong>Schedule</strong></td>
            <td>NewBob (×0.9 WavLM, ×0.8 head)</td>
            <td>Same + polish Epochs 8–12 from Ep 7</td>
          </tr>
          <tr class="row-hl">
            <td class="tag">Framework</td>
            <td>SpeechBrain (scipy &lt; 1.9)</td>
            <td><strong>Pure PyTorch + HF Transformers</strong></td>
          </tr>
          <tr class="row-hl">
            <td class="tag">Precision</td>
            <td>Not reported</td>
            <td><strong>fp16 encoder + fp32 head + NaN rollback</strong></td>
          </tr>
          <tr class="row-hl">
            <td class="tag">Length filter</td>
            <td>1.2–10 s (cuts train to 8.1 h)</td>
            <td><strong>1.2–20 s (keeps 10.83 h ≥ 10 h)</strong></td>
          </tr>
          <tr class="row-hl">
            <td class="tag">Speed</td>
            <td>GENCI-IDRIS HPC cluster</td>
            <td><strong>Polyphase 19→20/21→20 + /tmp SSD:<br>16.8 min/epoch (0.2% data wait)</strong></td>
          </tr>
        </tbody>
      </table>
      <p class="muted" style="margin-top:16px;">Shaded rows highlight engineering additions that made training reproducible and stable on a single free 16 GB Kaggle T4.</p>
    </div>
  </div>
</div>
""",
        "Training flow diagram and Paper vs Ours hyperparameters table highlighting pure PyTorch, fp32 CTC head, 1.2-20 s filter, and 6.5x speedup.",
        """Speaker: Noureldin (~1:00).
Point to the shaded rows where we deviated from the released config for stability and hardware fit: pure PyTorch instead of broken SpeechBrain pins, fp32 dense head after an Epoch 8 fp16 NaN overflow, 1.2-20 s filtering to stay above the 10-hour rubric, and our cached 20-phase polyphase resampler + /tmp SSD staging that cut epoch time from 110 min to 16.8 min (6.5x faster)."""
    ))

    # 7. Dataset and Preprocessing (Light)
    slides.append((
        """
<div class="slide light">
  <div class="kicker">Dataset and Preprocessing</div>
  <h2>10.83 hours of cleaned speech, official Zenodo splits</h2>
  <div class="row grow" style="margin-top:6px;">
    <div style="flex:0.96;">
      <table style="font-size:19.5px; margin-bottom:26px;">
        <thead>
          <tr>
            <th>Split</th>
            <th>Type</th>
            <th class="num">Clips</th>
            <th class="num">Hours</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Train (CS + TO)</strong></td>
            <td>Radio + read crowd</td>
            <td class="num">7,178</td>
            <td class="num"><strong>10.83 h</strong></td>
          </tr>
          <tr>
            <td><strong>Dev (CS + TO)</strong></td>
            <td>155 CS + 67 TO val</td>
            <td class="num">222</td>
            <td class="num">0.33 h</td>
          </tr>
          <tr>
            <td><strong>Test TO</strong></td>
            <td>Read, Tunisian-only</td>
            <td class="num">344</td>
            <td class="num">0.38 h</td>
          </tr>
          <tr>
            <td><strong>Test CS</strong></td>
            <td>Spontaneous AR–FR–EN</td>
            <td class="num">300</td>
            <td class="num">0.45 h</td>
          </tr>
          <tr class="row-hl">
            <td colspan="2"><strong>Total cleaned (official Zenodo 8370566)</strong></td>
            <td class="num"><strong>8,044</strong></td>
            <td class="num"><strong>11.99 h</strong></td>
          </tr>
        </tbody>
      </table>
      <div class="card" style="background:#FAF9F5; padding:22px 26px;">
        <p class="body-text" style="font-size:19px;">
          Exceeds the <strong>10-hour course minimum</strong>. Character vocabulary has <strong>77 symbols</strong>: Arabic letters, Tunisian <span class="rtl">ڨ</span>, hamza forms, <span class="rtl">ة</span>, and lowercase Latin (FR/EN).
        </p>
      </div>
    </div>
    <div style="flex:1.04; padding-left:20px;">
      <div class="step-item">
        <div class="step-num">1</div>
        <div class="step-body"><strong>Repair audio:</strong> 3,530 WebM files disguised with a <span class="mono">.wav</span> extension converted to 16 kHz mono WAV via <span class="mono">ffmpeg</span> (<strong>0 failures</strong> of 8,371 scanned).</div>
      </div>
      <div class="step-item">
        <div class="step-num">2</div>
        <div class="step-body"><strong>Fix manifests:</strong> Mapped <span class="mono">:</span> → <span class="mono">_</span> in TO filenames, skipped 64 absent CS dev clips, and fixed a <span class="mono">.csv</span> substring routing bug.</div>
      </div>
      <div class="step-item">
        <div class="step-num">3</div>
        <div class="step-body"><strong>Length filter:</strong> Expanded from the paper’s <span class="mono">1.2–10 s</span> to <span class="mono">1.2–20 s</span> so the training set stays at <strong>10.83 h</strong> (vs. 8.10 h).</div>
      </div>
      <div class="step-item">
        <div class="step-num">4</div>
        <div class="step-body"><strong>Normalize &amp; augment:</strong> Per-utterance zero-mean/unit-variance, 95/100/105% speed perturbation, and SpecAugment time masking.</div>
      </div>
      <div class="step-item" style="margin-bottom:0;">
        <div class="step-num">5</div>
        <div class="step-body"><strong>Normalize text:</strong> Stripped diacritics, punctuation, and digit sentences; <strong>kept hamza (<span class="rtl">أ إ آ</span>) and <span class="rtl">ة</span></strong> to match the released KenLM vocabulary.</div>
      </div>
    </div>
  </div>
</div>
""",
        "Dataset table showing 10.83 h train, 222 dev, 344 test TO, and 300 test CS clips with 5 preprocessing steps.",
        """Speaker: Samaa (~0:35).
Highlight that we used the official Zenodo 8370566 splits and uncovered four undocumented data issues right away — most notably 3,530 files saved as WebM inside .wav containers, repaired with zero failures using ffmpeg. Also emphasize keeping hamza and taa marbuta so our tokenizer aligns with the released KenLM vocabulary."""
    ))

    # 8. Preprocessing - Features and Augmentation (Light)
    slides.append((
        f"""
<div class="slide light">
  <div class="kicker">Preprocessing · Features and Augmentation</div>
  <h2 style="margin-bottom:26px;">What the model sees, and how we augment it</h2>
  <div class="row grow" style="align-items:stretch;">
    <div class="card" style="flex:1.18; padding:26px; display:flex; align-items:center;">
      {svg_augmentation()}
    </div>
    <div class="col" style="flex:0.82; justify-content:space-between;">
      <div class="card grow" style="display:flex; flex-direction:column; justify-content:center;">
        <h3>Raw waveform + polyphase speed</h3>
        <p class="body-text">WavLM’s frozen CNN consumes raw normalized 16 kHz waveforms directly. Naive resampling (<span class="mono">16000 → 16842</span>) built an 8,421-phase CPU filter per clip; compact integer ratios (<span class="mono">19→20</span>, <span class="mono">21→20</span>) cut epoch time from <strong>110 min → 16.8 min</strong>.</p>
      </div>
      <div class="card grow" style="display:flex; flex-direction:column; justify-content:center;">
        <h3>SpecAugment &amp; bilingual text</h3>
        <p class="body-text">We apply 2 time masks (≤15 frames) over WavLM’s 50 Hz states during training only, regularizing 10.8 h of speech. Text stays mixed-script so the model emits Arabic (<span class="rtl">من فضلك</span>) and French/English directly in one pass.</p>
      </div>
    </div>
  </div>
</div>
""",
        "Visual diagram of 95/100/105% polyphase speed perturbation and SpecAugment time masking on 50 Hz WavLM frames.",
        """Speaker: Samaa (~0:25).
Briefly explain the two training-time augmentations and why our polyphase resampler mattered: compact ratios (19->20, 21->20) gave us a 6.5x speedup with 0.2% data wait time on Kaggle. Disabling WavLM's built-in SpecAugment prevented crashes on short tensors."""
    ))

    # 9. Live Demo Divider (Terracotta)
    slides.append((
        """
<div class="slide terra" style="justify-content:space-between;">
  <div style="margin-top:96px;">
    <div class="kicker" style="font-size:18px; margin-bottom:20px;">Live Demonstration</div>
    <h1 style="font-size:94px; margin-bottom:24px; color:#15181C;">Let’s try it live</h1>
    <div style="font-size:34px; font-weight:600; color:#1E252D; letter-spacing:-0.01em;">
      huggingface.co/spaces/Nour-Azab/tunswitch-asr
    </div>
    <div style="font-size:21px; color:#2C333A; margin-top:12px;">
      Weights, Mixer &amp; LMs: huggingface.co/Nour-Azab/tunswitch-wavlm-ctc
    </div>
  </div>
  <div class="row" style="margin-bottom:24px;">
    <div class="card grow" style="border:none; box-shadow:0 8px 24px rgba(0,0,0,0.08); padding:34px 36px;">
      <h3 style="color:#13263C; font-size:27px;">1 · TO vs Code-Switched</h3>
      <p class="body-text" style="font-size:20.5px;">Run real Tunisian-only and Arabic–French–English clips from our official test sets.</p>
    </div>
    <div class="card grow" style="border:none; box-shadow:0 8px 24px rgba(0,0,0,0.08); padding:34px 36px;">
      <h3 style="color:#13263C; font-size:27px;">2 · Greedy vs 4-gram KenLM</h3>
      <p class="body-text" style="font-size:20.5px;">Compare raw CTC side-by-side with <span class="mono">CS-Enriched</span>, <span class="mono">Out-domain</span>, and <span class="mono">In-domain</span> LMs.</p>
    </div>
    <div class="card grow" style="border:none; box-shadow:0 8px 24px rgba(0,0,0,0.08); padding:34px 36px;">
      <h3 style="color:#13263C; font-size:27px;">3 · Top-3 beam hypotheses</h3>
      <p class="body-text" style="font-size:20.5px;">Inspect acoustic + LM scores, tune beam width, or record live microphone speech.</p>
    </div>
  </div>
</div>
""",
        "Live Demonstration divider slide linking to huggingface.co/spaces/Nour-Azab/tunswitch-asr with 3 demo steps.",
        """Speaker: Shams (~3:00 live demo).
Switch browser to huggingface.co/spaces/Nour-Azab/tunswitch-asr (or Kaggle Gradio link backup).
1. Click example_to_1.wav with Beam + CS-Enriched LM: compare Greedy vs Beam+LM side by side.
2. Click example_cs_1.wav with Out-domain LM, then switch to CS-Enriched LM to show the Tunisian-only LM deleting French/English words LIVE.
3. Show the Top-3 beam hypotheses table (logit_score + lm_score) and optionally record a short live clip from the microphone."""
    ))

    # 10. Recorded Demo Run (Dark, real Gradio screenshot)
    demo_img_path = ROOT / "docs" / "demo_screenshot.png"
    demo_img_uri = demo_img_path.resolve().as_uri()
    slides.append((
        f"""
<div class="slide dark">
  <div class="kicker">Live Demonstration · Recorded Run</div>
  <h2 style="margin-bottom:22px;">The same demo, running on our Gradio Space</h2>
  <div style="flex:1; background:#0F1E30; border:1.5px solid #2D4A6A; border-radius:18px; padding:18px 20px; display:flex; align-items:center; justify-content:center; overflow:hidden; box-shadow:0 16px 40px rgba(0,0,0,0.35);">
    <img src="{demo_img_uri}" alt="TunSwitch Gradio demo screenshot" style="width:100%; height:100%; object-fit:contain; border-radius:10px; display:block;" />
  </div>
  <div style="margin-top:18px; display:flex; justify-content:center;">
    <div style="background:#1B334E; border:1px solid #2D4A6A; border-radius:999px; padding:10px 26px; font-size:18px; color:#DDE6EF; display:flex; align-items:center; gap:12px;">
      <span style="color:#E5924C; font-weight:700;">Real TunSwitch TO clip (5.82 s · 0.14 s on CUDA)</span>
      <span style="color:#6F879F;">·</span>
      <span style="display:inline-flex; align-items:center; gap:8px; direction:ltr;">4-gram KenLM repairs spelling: <span style="display:inline-flex; gap:6px; direction:ltr; color:#F4F3EE; font-weight:600;"><span class="rtl">واللا</span><span>→</span><span class="rtl">والا</span></span><span style="color:#6F879F;">·</span><span style="display:inline-flex; gap:6px; direction:ltr; color:#F4F3EE; font-weight:600;"><span class="rtl">معدش</span><span>→</span><span class="rtl">معادش</span></span><span style="color:#6F879F;">·</span><span style="display:inline-flex; gap:6px; direction:ltr; color:#F4F3EE; font-weight:600;"><span class="rtl">تفرج</span><span>→</span><span class="rtl">تتفرج</span></span></span>
    </div>
  </div>
</div>
""",
        "Recorded run of the TunSwitch Gradio demo showing a 5.82 s TO clip transcribed in 0.14 s on CUDA with Greedy vs Beam+LM outputs and Top-3 beam hypotheses.",
        """Speaker: Shams (recorded backup visual).
Point out the real Gradio run on a 5.82 s TunSwitch TO clip (0.14 s latency on CUDA): on the right, the 4-gram CS-enriched KenLM repairs three dialectal spelling errors from Greedy output — واللا → والا, معدش → معادش, and تفرج → تتفرج — with the Top-3 acoustic and LM scores shown directly underneath."""
    ))

    # 11. Results - Baselines & Stage 1 (Light)
    slides.append((
        """
<div class="slide light">
  <div class="kicker">Results · Baselines and Stage 1</div>
  <h2>We matched the released checkpoint and beat zero-shot by &gt;65 pts</h2>
  <div class="row grow" style="align-items:center;">
    <div style="flex:1.22; display:flex; flex-direction:column;">
      <table style="font-size:20px;">
        <thead>
          <tr>
            <th>Model / Setup</th>
            <th class="num">TO WER</th>
            <th class="num">TO CER</th>
            <th class="num">CS WER</th>
            <th class="num">CS CER</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>whisper-small (zero-shot)</td>
            <td class="num">99.23%</td>
            <td class="num">50.78%</td>
            <td class="num">127.34%</td>
            <td class="num">98.82%</td>
          </tr>
          <tr>
            <td>Released TunSwitch (greedy, PyTorch)</td>
            <td class="num">39.47%</td>
            <td class="num">12.72%</td>
            <td class="num">60.55%</td>
            <td class="num">41.92%</td>
          </tr>
          <tr>
            <td>Released TunSwitch + outdomain.arpa</td>
            <td class="num hl">26.32%</td>
            <td class="num hl">9.81%</td>
            <td class="num">59.12%</td>
            <td class="num">42.30%</td>
          </tr>
          <tr>
            <td>Our Stage 1 WavLM-CTC (greedy)</td>
            <td class="num">54.82%</td>
            <td class="num">17.23%</td>
            <td class="num">45.83%</td>
            <td class="num">15.66%</td>
          </tr>
          <tr class="row-hl">
            <td><strong>Our Stage 1 + CS-Enriched 4-gram LM</strong></td>
            <td class="num hl">33.26%</td>
            <td class="num hl">12.64%</td>
            <td class="num hl">36.03%</td>
            <td class="num hl">14.02%</td>
          </tr>
        </tbody>
      </table>
      <p class="muted" style="margin-top:20px;">
        Released checkpoint uses a 40-char Tunisian-only vocabulary (cannot emit Latin FR/EN).<br>
        Our Stage 1 trains on <strong>10.83 h</strong> (vs. paper’s ~175 h incl. IWSLT/TARIC/STAC) yet cuts CS error by <strong>−23 pts</strong> vs. released.
      </p>
    </div>
    <div class="callout-navy" style="flex:0.62; min-height:460px;">
      <div class="kicker" style="color:#E5924C; margin-bottom:6px;">Pure-PyTorch Verification</div>
      <div class="big-stat" style="font-size:80px;">76.45%</div>
      <p style="font-size:21px; line-height:1.48; color:#D4DFEB; margin-bottom:20px;">
        Exact match to Paper Table 4 automatic SER on TunSwitch TO (<strong>26.32%</strong> vs. 25.54% WER) — loaded with zero SpeechBrain code.
      </p>
      <div style="border-top:1px solid #2D4A6A; padding-top:16px; font-size:17px; color:#A9BACB;">
        Best Stage 1 checkpoint: Epoch 10<br>
        <span style="color:#F4F3EE; font-weight:700;">dev WER 45.08% · dev CER 15.98%</span>
      </div>
    </div>
  </div>
</div>
""",
        "Baseline and Stage 1 results table with 76.45% exact SER match to Paper Table 4.",
        """Speaker: Nadine (~0:30).
Two key proofs here: first, our SpeechBrain-free loader matches the paper's released checkpoint SER to the exact decimal (76.45%), proving our architecture and CTC decoder are faithful. Second, our Stage 1 model trained on just 10.83 h slashes CS WER from 127.3% (zero-shot) and 59.1% (released 40-char model) down to 36.03%."""
    ))

    # 12. Results - Training curve + Decoding bars (Light)
    slides.append((
        f"""
<div class="slide light">
  <div class="kicker">Results · Training and Decoding Overview</div>
  <h2 style="margin-bottom:24px;">Steady convergence across 12 epochs and every decoding setup</h2>
  <div class="row grow" style="align-items:stretch;">
    <div class="card grow" style="padding:28px 28px 24px 28px; display:flex; flex-direction:column; justify-content:space-between;">
      <h3 style="margin-bottom:14px; font-size:24px;">Stage 1 Validation Curve (Epochs 1–12)</h3>
      {svg_training_curve()}
    </div>
    <div class="card grow" style="padding:28px 28px 24px 28px; display:flex; flex-direction:column; justify-content:space-between;">
      <h3 style="margin-bottom:14px; font-size:24px;">Test WER (%) Across Decoding Setups</h3>
      {svg_decoding_bars()}
    </div>
  </div>
  <p class="footer-line" style="padding-top:16px;">
    Left: Polishing Epochs 8–12 in fp32 after Epoch 7’s best checkpoint dropped dev WER from <strong>50.02% → 45.08%</strong>. Right: All numbers use final unigram-enabled KenLM decoding.
  </p>
</div>
""",
        "Side-by-side charts of 12-epoch validation WER/CER curves and test WER across decoding setups.",
        """Speaker: Nadine (~0:30).
Left chart shows smooth learning across 12 epochs, with a clear jump at Epoch 8 once we resumed from Epoch 7's best checkpoint with the fp32 dense head and lower LR. Right chart visualizes the full decoding sweep — notice the red spike on Out-domain LM for TunSwitch CS!"""
    ))

    # 13. Decoding - LM Impact (Light)
    slides.append((
        """
<div class="slide light">
  <div class="kicker">Decoding · Language Model Impact</div>
  <h2>KenLM cuts WER by 21.5 pts — but the wrong LM hurts CS</h2>
  <table style="font-size:19.5px; margin-bottom:28px;">
    <thead>
      <tr>
        <th style="width:36%;">Decoding Setup (Stage 1, Epoch 10)</th>
        <th class="num">TO WER / CER</th>
        <th class="num">TO Del%</th>
        <th class="num">CS WER / CER</th>
        <th class="num">CS Del%</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Greedy (No LM)</td>
        <td class="num">54.82% / 17.23%</td>
        <td class="num">9.4%</td>
        <td class="num">45.83% / 15.66%</td>
        <td class="num">8.8%</td>
      </tr>
      <tr>
        <td>Beam Search (No LM)</td>
        <td class="num">53.76% / 16.79%</td>
        <td class="num">7.7%</td>
        <td class="num">45.07% / 15.22%</td>
        <td class="num">8.2%</td>
      </tr>
      <tr>
        <td>Beam + In-domain 4-gram LM</td>
        <td class="num">44.96% / 15.11%</td>
        <td class="num">8.8%</td>
        <td class="num">36.88% / 14.22%</td>
        <td class="num">8.4%</td>
      </tr>
      <tr>
        <td>Beam + Out-domain LM (Tunisian-only)</td>
        <td class="num">33.33% / 12.62%</td>
        <td class="num">7.5%</td>
        <td class="num hl">51.03% / 17.23%</td>
        <td class="num hl">23.5%</td>
      </tr>
      <tr class="row-hl">
        <td><strong>Beam + CS-Enriched LM (EN–FR)</strong></td>
        <td class="num hl">33.26% / 12.64%</td>
        <td class="num"><strong>7.4%</strong></td>
        <td class="num hl">36.03% / 14.02%</td>
        <td class="num"><strong>10.4%</strong></td>
      </tr>
    </tbody>
  </table>
  <div class="row">
    <div class="card grow">
      <h3>Code-switching LM bias confirmed</h3>
      <p class="body-text" style="font-size:19.5px;"><span class="mono">outdomain.arpa</span> contains only Tunisian Arabic, forcing deletions on embedded French/English words (<strong>8.2% → 23.5%</strong>, <strong>+6.0 pts WER</strong>) — matching the paper’s +6.8 pt degradation.</p>
    </div>
    <div class="card grow">
      <h3>Unigram extraction was critical</h3>
      <p class="body-text" style="font-size:19.5px;">KenLM <span class="mono">.bin</span> files omit unigram vocab lists for <span class="mono">pyctcdecode</span>. Saving <span class="mono">.unigrams.txt</span> cut TO WER by <strong>−6.03 pts</strong> (39.29% → 33.26%) and Stage 2 CS WER by <strong>−3.21 pts</strong>.</p>
    </div>
  </div>
</div>
""",
        "Stage 1 decoding table showing Tunisian-only outdomain LM hurting CS (+6.0 pts, 23.5% deletions) and CS-Enriched LM cutting TO by -21.5 pts.",
        """Speaker: Quick summary / Q&A anchor (~0:15 or reference during Q&A).
Point out the dramatic code-switching bias proof: outdomain.arpa cuts TO by 21.5 points, yet triples deletions on CS (8.2% to 23.5%). Also mention our engineering catch: passing unigrams extracted from .arpa alongside KenLM .bin gave a massive 2.2 to 6.0 point free WER boost."""
    ))

    # 14. Stage 2 Trilingual BiLSTM Mixer (Light)
    slides.append((
        """
<div class="slide light">
  <div class="kicker">Stage 2 · Trilingual BiLSTM Mixer</div>
  <h2>Our Stage 2 mixer beats Stage 1 — and beats ArTST v3 on CS</h2>
  <div class="row grow" style="align-items:center;">
    <div style="flex:1.22; display:flex; flex-direction:column;">
      <table style="font-size:19.5px;">
        <thead>
          <tr>
            <th style="width:44%;">System on TunSwitch CS (300 clips)</th>
            <th class="num">WER</th>
            <th class="num">CER</th>
            <th class="num">Del%</th>
            <th>Trainable</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Stage 1 WavLM-CTC (Greedy)</td>
            <td class="num">45.83%</td>
            <td class="num">15.66%</td>
            <td class="num">8.8%</td>
            <td>317M params</td>
          </tr>
          <tr>
            <td>Stage 1 WavLM-CTC + CS-Enriched LM</td>
            <td class="num">36.03%</td>
            <td class="num">14.02%</td>
            <td class="num">10.4%</td>
            <td>317M params</td>
          </tr>
          <tr>
            <td>Phase 1 Paper 2 · ArTST v3 (adapted)</td>
            <td class="num">36.66%</td>
            <td class="num">—</td>
            <td class="num">—</td>
            <td>155M (4×A100*)</td>
          </tr>
          <tr class="row-hl">
            <td><strong>Stage 2 AR+FR+EN Mixer + CS LM</strong></td>
            <td class="num hl">35.73%</td>
            <td class="num hl">13.58%</td>
            <td class="num hl">7.6%</td>
            <td><strong>2-layer BiLSTM</strong></td>
          </tr>
        </tbody>
      </table>
      <div class="card" style="background:#FAF9F5; margin-top:26px; padding:24px 28px;">
        <p class="body-text" style="font-size:19.5px;">
          <strong>Why it works:</strong> Freezing dedicated French (<span class="mono">wav2vec2-large-xlsr-53-french</span>) and English (<span class="mono">wav2vec2-base-960h</span>) encoders alongside our Tunisian model supplies acoustic cues for non-Arabic code-switches. On our pre-unigram script breakdown, Stage 2 cut <strong>Latin FR/EN WER by −5.59 pts</strong> (47.73% → 42.14%).
        </p>
      </div>
      <p class="muted" style="margin-top:16px; font-size:16.5px;">*ArTST v3 pre-training took 14–21 days on 4×A100 (different text normalization; gap is indicative).</p>
    </div>
    <div class="callout-navy" style="flex:0.62; min-height:510px;">
      <div class="kicker" style="color:#E5924C; margin-bottom:6px;">Stage 2 Mixer · Best CS Result</div>
      <div class="big-stat" style="font-size:80px;">35.73%</div>
      <p style="font-size:21px; line-height:1.48; color:#D4DFEB; margin-bottom:20px;">
        Beats Stage 1 on both <strong>WER (−0.30 pts)</strong> and <strong>CER (−0.44 pts)</strong>, cuts deletions from <strong>10.4% → 7.6%</strong>, and outperforms adapted ArTST v3 (36.66%).
      </p>
      <div style="border-top:1px solid #2D4A6A; padding-top:16px; font-size:17px; color:#A9BACB;">
        An ablation the original ICASSP paper did not report directly.
      </div>
    </div>
  </div>
</div>
""",
        "Stage 2 trilingual BiLSTM mixer achieves 35.73% WER and 13.58% CER on TunSwitch CS, beating Stage 1 and ArTST v3.",
        """Speaker: Quick highlight (~0:15 or Q&A).
This is our original bonus ablation comparing Stage 1 vs Stage 2 on the exact same TunSwitch CS test set. After proper unigram decoding, the lightweight 2-layer BiLSTM mixer beats Stage 1 on BOTH WER and CER, slashes deletions by nearly 3 points, and beats Phase 1 Paper 2's adapted ArTST v3 (36.66%)."""
    ))

    # 15. Evaluation - Error Analysis (Light)
    slides.append((
        f"""
<div class="slide light">
  <div class="kicker">Evaluation · Error Analysis</div>
  <h2>Substitutions and Latin code-switches dominate remaining errors</h2>
  <div class="row grow" style="align-items:stretch;">
    <div style="flex:1.08;">
      <table style="font-size:19px;">
        <thead>
          <tr>
            <th>Setup &amp; Subset</th>
            <th class="num">WER</th>
            <th class="num">Sub%</th>
            <th class="num">Del%</th>
            <th class="num">Ins%</th>
            <th class="num">SER</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Stage 1 Greedy · TO</td>
            <td class="num">54.8%</td>
            <td class="num">43.3%</td>
            <td class="num">9.4%</td>
            <td class="num">2.1%</td>
            <td class="num">91.6%</td>
          </tr>
          <tr>
            <td>Stage 1 + CS LM · TO</td>
            <td class="num">33.3%</td>
            <td class="num">24.6%</td>
            <td class="num">7.4%</td>
            <td class="num">1.3%</td>
            <td class="num">81.1%</td>
          </tr>
          <tr>
            <td>Stage 1 Greedy · CS</td>
            <td class="num">45.8%</td>
            <td class="num">34.3%</td>
            <td class="num">8.8%</td>
            <td class="num">2.8%</td>
            <td class="num">97.7%</td>
          </tr>
          <tr>
            <td>Stage 1 + CS LM · CS</td>
            <td class="num">36.0%</td>
            <td class="num">23.1%</td>
            <td class="num">10.4%</td>
            <td class="num">2.5%</td>
            <td class="num">95.3%</td>
          </tr>
          <tr class="row-hl">
            <td><strong>Stage 2 Mixer + CS LM · CS</strong></td>
            <td class="num hl">35.7%</td>
            <td class="num">25.2%</td>
            <td class="num hl">7.6%</td>
            <td class="num">2.9%</td>
            <td class="num">96.3%</td>
          </tr>
        </tbody>
      </table>
      <p class="muted" style="margin-top:20px; font-size:18px;">
        Test sets: <strong>344 TO utterances</strong> (0.38 h) and <strong>300 CS utterances</strong> (0.45 h).<br>
        Substitutions account for ~<strong>65–75%</strong> of all errors — largely Tunisian spelling variation (e.g. <span class="rtl">من فضلك</span> vs. hamza/vowel variants).
      </p>
    </div>
    <div class="card" style="flex:0.92; display:flex; flex-direction:column; justify-content:space-between; padding:34px 36px;">
      <div>
        <h3 style="margin-bottom:26px; font-size:26px;">Script breakdown · TunSwitch CS</h3>
        {svg_script_breakdown()}
      </div>
      <div style="border-top:1px solid #E6E5DE; padding-top:24px; margin-top:20px;">
        <p class="body-text" style="font-size:20px;">
          <strong>Why automatic SER looks high (81–96%):</strong> A single spelling difference marks an entire sentence wrong. In the paper’s human study, Tunisian raters accepted far more sentences (<strong>−30 to −42 pts</strong> lower SER).
        </p>
      </div>
    </div>
  </div>
</div>
""",
        "Error analysis table (Sub/Del/Ins/SER) and Arabic-script vs Latin-script WER breakdown bar chart on TunSwitch CS.",
        """Speaker: Quick takeaway (~0:15 or Q&A).
Substitutions dominate (~70% of errors), and the Arabic vs Latin script gap is stark: 28.03% WER on Arabic words vs 44.83% on embedded French/English words (+16.8 points). That directly explains why fusing French and English acoustic models helps so much."""
    ))

    # 16. Evaluation - Four findings (Light)
    slides.append((
        """
<div class="slide light">
  <div class="kicker">Evaluation · What The Numbers Say</div>
  <h2>Four findings from our experiments</h2>
  <div style="display:grid; grid-template-columns:1fr 1fr; gap:28px; margin-top:10px;">
    <div class="card" style="padding:38px 40px;">
      <div class="big-stat-terra">−21.5 pts</div>
      <h3>External LM transforms CTC</h3>
      <p class="body-text">CS-enriched 4-gram KenLM cuts TO WER from <strong>54.8% → 33.3%</strong> and CS WER from <strong>45.8% → 36.0%</strong> with fast beam search.</p>
    </div>
    <div class="card" style="padding:38px 40px;">
      <div class="big-stat-terra">+6.0 pts</div>
      <h3>Monolingual LM bias on CS</h3>
      <p class="body-text">Tunisian-only <span class="mono">outdomain.arpa</span> triples CS deletions (<strong>8.2% → 23.5%</strong>), confirming the paper’s core code-switching bias result.</p>
    </div>
    <div class="card" style="padding:38px 40px;">
      <div class="big-stat-terra">28% vs 45%</div>
      <h3>Script gap in code-switching</h3>
      <p class="body-text">Stage 1 scores <strong>28.0% WER</strong> on Arabic-script words vs. <strong>44.8%</strong> on embedded French and English Latin words.</p>
    </div>
    <div class="card" style="padding:38px 40px;">
      <div class="big-stat-terra">35.73%</div>
      <h3>Mixer beats Stage 1 &amp; ArTST v3</h3>
      <p class="body-text">Lightweight trilingual BiLSTM fusion beats Stage 1 on both WER &amp; CER and edges past adapted ArTST v3 (<strong>36.66%</strong>).</p>
    </div>
  </div>
  <p class="footer-line" style="font-size:19px;">
    <strong>Challenges overcome:</strong> 3,530 WebM-as-WAV files, 110-min/epoch CPU resampling, Epoch 8 fp16 NaN overflow, missing KenLM unigrams. Details on backup slides.
  </p>
</div>
""",
        "Four headline quantitative findings from TunSwitch Phase 2 experiments.",
        """Speaker: Nadine or Shams (~0:15).
Rapid recap of the four numbers to remember before concluding: -21.5 pts from KenLM, +6.0 pt monolingual LM bias penalty on CS, 28% vs 45% script gap, and 35.73% Stage 2 mixer beating both Stage 1 and ArTST v3."""
    ))

    # 17. Conclusion (Dark)
    slides.append((
        """
<div class="slide dark">
  <div class="kicker">Conclusion</div>
  <h2>Pure-PyTorch WavLM-CTC, KenLM, and a trilingual mixer work on free GPUs</h2>
  <div class="row" style="margin-top:24px;">
    <div class="dark-card grow" style="min-height:260px;">
      <h3 style="color:#F4F3EE; font-size:28px; margin-bottom:16px;">Reproduced</h3>
      <p class="body-text">SpeechBrain-free loader matches Paper Table 4 SER (<strong>76.45%</strong>). Full 12-epoch Stage 1 + 4-gram KenLM trained on <strong>10.83 h</strong> on a single Kaggle T4.</p>
    </div>
    <div class="dark-card grow" style="min-height:260px;">
      <h3 style="color:#F4F3EE; font-size:28px; margin-bottom:16px;">Extended</h3>
      <p class="body-text">Repaired 4 undocumented dataset bugs, engineered fp32 CTC stability &amp; a 6.5× speedup, fixed <span class="mono">.bin</span> unigram decoding, and ran the Stage 1 vs. Stage 2 CS ablation.</p>
    </div>
    <div class="dark-card grow" style="min-height:260px;">
      <h3 style="color:#F4F3EE; font-size:28px; margin-bottom:16px;">Still open</h3>
      <p class="body-text">Latin FR/EN WER trails Arabic by ~17 pts. Dataset lacks gender/age metadata for fairness audits; 153 h TV self-training awaits larger compute budgets.</p>
    </div>
  </div>
  <div style="margin-top:auto; padding-top:44px; border-top:1px solid #2A435F;">
    <div style="font-size:40px; font-weight:700; color:#E5924C; margin-bottom:14px;">Thank you — questions?</div>
    <div style="font-size:19px; color:#C2D0DE; line-height:1.6;">
      Demo: <span style="color:#F4F3EE;">huggingface.co/spaces/Nour-Azab/tunswitch-asr</span> &nbsp;·&nbsp;
      Models: <span style="color:#F4F3EE;">huggingface.co/Nour-Azab/tunswitch-wavlm-ctc</span> &nbsp;·&nbsp;
      Code: <span style="color:#F4F3EE;">github.com/Nour-Azab/tunswitch-arabic-asr</span>
    </div>
  </div>
</div>
""",
        "Conclusion slide summarizing reproduced, extended, and open items with links to Demo, Models, and GitHub.",
        """Speaker: Whole team wrap-up (~0:15).
Close concisely with what we reproduced, what we extended, and open limitations, then invite questions. Slides 18-19 are backup slides ready for Q&A."""
    ))

    # 18. Backup - Challenges (Light)
    slides.append((
        """
<div class="slide light">
  <div class="kicker">Backup · Challenges</div>
  <h2>What went wrong, and how we fixed it</h2>
  <table style="font-size:19px;">
    <thead>
      <tr>
        <th style="width:49%;">Challenge</th>
        <th style="width:51%;">Fix</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>3,530 TO audio files were WebM saved with <span class="mono">.wav</span> extension</td>
        <td>Auto-detected magic bytes &amp; converted via <span class="mono">ffmpeg</span> (<strong>0 failures</strong>)</td>
      </tr>
      <tr>
        <td>Zenodo returned <span class="mono">403 Forbidden</span> from Kaggle GCP IPs</td>
        <td>Added <span class="mono">/kaggle/input</span> dataset auto-mount + optional Bearer token</td>
      </tr>
      <tr>
        <td>TO filenames used <span class="mono">:</span> vs <span class="mono">_</span>; <span class="mono">.csv</span> matched substring <span class="mono">"cs"</span></td>
        <td>Normalized paths, matched whole tokens, added unit test</td>
      </tr>
      <tr>
        <td>SpeedPerturb took 110 min/epoch → Kaggle 12 h timeout</td>
        <td>Cached 20-phase polyphase resampler + <span class="mono">/tmp</span> SSD → <strong>16.8 min/ep</strong></td>
      </tr>
      <tr>
        <td>Epoch 8 fp16 overflow produced NaN weights in CTC head</td>
        <td>Forced fp32 dense head + grad-norm guard + auto-rollback</td>
      </tr>
      <tr>
        <td>WavLM built-in SpecAugment crashed on short tensors</td>
        <td>Set <span class="mono">apply_spec_augment=False</span>; applied clean outer time mask</td>
      </tr>
      <tr>
        <td>KenLM <span class="mono">.bin</span> lacked unigrams in <span class="mono">pyctcdecode</span></td>
        <td>Auto-saved/loaded <span class="mono">.unigrams.txt</span> → <strong>−6.0 pts TO / −3.2 pts Mixer</strong></td>
      </tr>
      <tr>
        <td><span class="mono">pyctcdecode</span> downgraded numpy 2.1.3 on Python 3.13</td>
        <td>Rebuilt KenLM Cython + installed <span class="mono">pyctcdecode --no-deps</span></td>
      </tr>
    </tbody>
  </table>
</div>
""",
        "Backup challenges and fixes table documenting 8 real engineering issues solved.",
        """Backup slide for Q&A: every single real engineering blocker we hit on Kaggle Python 3.13 and T4, paired with the concrete fix we shipped."""
    ))

    # 19. Backup - Deliverables & Rubric (Light)
    slides.append((
        """
<div class="slide light">
  <div class="kicker">Backup · Deliverables &amp; Rubric</div>
  <h2>Every Phase 2 requirement verified and published</h2>
  <table style="font-size:20px; margin-bottom:28px;">
    <thead>
      <tr>
        <th style="width:32%;">Course Requirement</th>
        <th style="width:68%;">Verified Artifact</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Real dataset (≥ 10 hours)</strong></td>
        <td>TunSwitch CS + TO: <strong>7,178 train clips (10.83 h)</strong>, official Zenodo dev/test splits</td>
      </tr>
      <tr>
        <td><strong>Pure PyTorch + HF codebase</strong></td>
        <td><span class="mono">github.com/Nour-Azab/tunswitch-arabic-asr</span> — modular <span class="mono">src/tunswitch/</span> + unit tests</td>
      </tr>
      <tr>
        <td><strong>Trained weights &amp; LMs</strong></td>
        <td><span class="mono">huggingface.co/Nour-Azab/tunswitch-wavlm-ctc</span> (Stage 1, Stage 2 mixer, 3 KenLMs)</td>
      </tr>
      <tr>
        <td><strong>Decoding &amp; error analysis</strong></td>
        <td>Greedy, Beam, 3 KenLM models, TO vs. CS, AR vs. Latin script, S/D/I/SER</td>
      </tr>
      <tr>
        <td><strong>Interactive Gradio demo</strong></td>
        <td><span class="mono">huggingface.co/spaces/Nour-Azab/tunswitch-asr</span> (upload, mic, 4 examples, top-3)</td>
      </tr>
      <tr>
        <td><strong>Reproducible notebooks</strong></td>
        <td>5 end-to-end Kaggle T4 notebooks (<span class="mono">01_data</span> → <span class="mono">05_demo_and_hub_upload</span>)</td>
      </tr>
    </tbody>
  </table>
  <div class="card" style="background:#FAF9F5; padding:24px 30px;">
    <p class="body-text" style="font-size:19.5px;">
      <strong>References:</strong> Ben Abdallah et al., <em>IEEE ICASSP</em> 2024 (doi:10.1109/ICASSP48485.2024.10445734) &nbsp;·&nbsp;
      TunSwitch Dataset, Zenodo 8370566 (CC BY 4.0) &nbsp;·&nbsp; Chen et al., <em>WavLM</em>, IEEE JSTSP 2022 &nbsp;·&nbsp; Heafield, <em>KenLM</em>, WMT 2011.
    </p>
  </div>
</div>
""",
        "Backup rubric mapping slide showing all verified Phase 2 deliverables and key references.",
        """Backup slide for Q&A: quick checklist mapping every course requirement from Final Project (1).pdf to our live GitHub, Hugging Face Hub, HF Space, and Kaggle notebooks."""
    ))

    return slides


def write_html_files(slides: List[Tuple[str, str, str]], tmp_dir: Path) -> List[Path]:
    paths: List[Path] = []
    combined_sections: List[str] = []

    for idx, (body, _descr, notes) in enumerate(slides, start=1):
        # Add subtle slide number except Slide 1
        numbered_body = body
        if idx > 1:
            color = "#FFFFFF" if 'class="slide dark"' in body or 'class="slide terra"' in body else "#13263C"
            badge = f'<div class="slide-no" style="color:{color};">{idx} / {len(slides)}</div>'
            numbered_body = re.sub(r"</div>\s*$", f"{badge}\n</div>", body.strip())

        doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>TunSwitch Slide {idx}</title>
<style>{CSS}</style>
</head>
<body>
{numbered_body}
</body>
</html>
"""
        sp = tmp_dir / f"slide_{idx:02d}.html"
        sp.write_text(doc, encoding="utf-8")
        paths.append(sp)

        esc_notes = html.escape(notes).replace("\n", "<br>")
        preview_body = numbered_body.replace(
            (ROOT / "docs" / "demo_screenshot.png").resolve().as_uri(),
            "demo_screenshot.png",
        )
        combined_sections.append(f"""
<section class="wrap">
  <div class="frame">{preview_body}</div>
  <details class="notes"><summary>Slide {idx} Speaker Notes</summary><div>{esc_notes}</div></details>
</section>
""")

    PREVIEW_HTML.parent.mkdir(parents=True, exist_ok=True)
    preview = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>TunSwitch ASR — Phase 2 Presentation Preview (19 Slides)</title>
<style>
{CSS}
html, body {{ width:auto; height:auto; overflow:auto; background:#2B3137; padding:32px; }}
.wrap {{ max-width:960px; margin:0 auto 44px auto; }}
.frame {{ width:960px; height:540px; overflow:hidden; border-radius:10px; box-shadow:0 16px 40px rgba(0,0,0,0.45); }}
.frame .slide {{ transform:scale(0.5); transform-origin:top left; }}
.notes {{ margin-top:10px; background:#1E2429; color:#D0D7DE; padding:10px 16px; border-radius:8px; font-size:14px; line-height:1.5; }}
.notes summary {{ cursor:pointer; font-weight:700; color:#E5924C; }}
.notes div {{ margin-top:8px; }}
</style>
</head>
<body>
<h1 style="color:#F4F3EE; text-align:center; font-size:28px; margin-bottom:28px;">TunSwitch ASR — Phase 2 Presentation Preview (19 Slides)</h1>
{''.join(combined_sections)}
</body>
</html>
"""
    PREVIEW_HTML.write_text(preview, encoding="utf-8")
    return paths


def render_pngs(browser: str, html_paths: List[Path], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_paths: List[Path] = []
    for idx, hp in enumerate(html_paths, start=1):
        png = out_dir / f"slide_{idx:02d}.png"
        if png.exists():
            png.unlink()
        url = hp.resolve().as_uri()
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--disable-extensions",
            "--allow-file-access-from-files",
            "--window-size=1920,1080",
            "--force-device-scale-factor=1",
            "--virtual-time-budget=2000",
            f"--screenshot={png}",
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if not png.exists() or png.stat().st_size == 0:
            raise RuntimeError(f"Failed rendering {hp.name} (rc={res.returncode}): {res.stderr[:500]}")
        png_paths.append(png)
        print(f"  Rendered {png.name} ({png.stat().st_size // 1024} KB)")
    return png_paths


def xml_escape_attr(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def update_slide_xml(raw: bytes, idx: int, descr: str) -> bytes:
    s = raw.decode("utf-8")
    # Update descr attribute cleanly
    s = re.sub(r'descr="[^"]*"', f'descr="{xml_escape_attr(descr)}"', s, count=1)
    # Ensure XML parses cleanly
    ET.fromstring(s.encode("utf-8"))
    return s.encode("utf-8")


def update_slide_rels(raw: bytes, idx: int) -> bytes:
    s = raw.decode("utf-8")
    s = s.replace(f"../media/image-{idx}-1.jpeg", f"../media/image-{idx}-1.png")
    ET.fromstring(s.encode("utf-8"))
    return s.encode("utf-8")


def update_notes_xml(raw: bytes, notes_text: str) -> bytes:
    s = raw.decode("utf-8")
    esc = xml_escape_attr(notes_text)
    s, count = re.subn(
        r"(<a:t>)(.*?)(</a:t>)",
        lambda m: f"{m.group(1)}{esc}{m.group(3)}",
        s,
        count=1,
        flags=re.DOTALL,
    )
    if count != 1:
        raise ValueError("Could not locate notes text element <a:t>...</a:t> in template notesSlide.")
    ET.fromstring(s.encode("utf-8"))
    return s.encode("utf-8")


def pack_pptx(slides: List[Tuple[str, str, str]], png_paths: List[Path]) -> None:
    if not REF_PPTX.exists():
        raise FileNotFoundError(f"Reference PPTX missing: {REF_PPTX}")
    if OUT_PPTX.exists():
        OUT_PPTX.unlink()

    with zipfile.ZipFile(REF_PPTX, "r") as zin, zipfile.ZipFile(
        OUT_PPTX, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for item in zin.infolist():
            name = item.filename
            # Replace .jpeg media with rendered .png
            m_media = re.match(r"^ppt/media/image-(\d+)-1\.jpeg$", name)
            if m_media:
                idx = int(m_media.group(1))
                new_name = f"ppt/media/image-{idx}-1.png"
                zout.writestr(new_name, png_paths[idx - 1].read_bytes())
                continue

            data = zin.read(name)

            m_slide = re.match(r"^ppt/slides/slide(\d+)\.xml$", name)
            if m_slide:
                idx = int(m_slide.group(1))
                data = update_slide_xml(data, idx, slides[idx - 1][1])
            elif (m_srel := re.match(r"^ppt/slides/_rels/slide(\d+)\.xml\.rels$", name)):
                idx = int(m_srel.group(1))
                data = update_slide_rels(data, idx)
            elif (m_note := re.match(r"^ppt/notesSlides/notesSlide(\d+)\.xml$", name)):
                idx = int(m_note.group(1))
                data = update_notes_xml(data, slides[idx - 1][2])
            elif name == "docProps/core.xml":
                s = data.decode("utf-8")
                s = re.sub(
                    r"<dc:title>.*?</dc:title>",
                    "<dc:title>TunSwitch ASR - Phase 2 presentation</dc:title>",
                    s,
                    count=1,
                    flags=re.DOTALL,
                )
                data = s.encode("utf-8")

            zout.writestr(name, data)


def validate_pptx(path: Path) -> None:
    xml_count = 0
    png_count = 0
    with zipfile.ZipFile(path, "r") as z:
        for name in z.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(z.read(name))
                xml_count += 1
            elif name.startswith("ppt/media/") and name.endswith(".png"):
                png_count += 1
    assert png_count == 19, f"Expected 19 PNG slides, got {png_count}"
    print(f"Validated {path.name}: {xml_count} XML/rels files OK, {png_count} PNG slides, {path.stat().st_size / 1024 / 1024:.2f} MB")


def main() -> None:
    browser = find_browser()
    print(f"Using browser: {browser}")
    slides = build_slides()
    assert len(slides) == 19, f"Expected 19 slides, got {len(slides)}"

    with tempfile.TemporaryDirectory(prefix="tunswitch_slides_") as td:
        html_paths = write_html_files(slides, Path(td))
        print(f"Wrote preview HTML: {PREVIEW_HTML}")
        png_paths = render_pngs(browser, html_paths, SLIDE_PNG_DIR)

    pack_pptx(slides, png_paths)
    validate_pptx(OUT_PPTX)


if __name__ == "__main__":
    main()
