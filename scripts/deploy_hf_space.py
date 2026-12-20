#!/usr/bin/env python3
"""Upload the standalone ``hf_space/`` bundle to a permanent Hugging Face Space.

Usage (PowerShell):
    $env:HF_TOKEN="hf_..."
    C:\\Users\\Nour_Azab\\AppData\\Local\\Programs\\Python\\Python311\\python.exe scripts/deploy_hf_space.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    from huggingface_hub import HfApi, login
except ModuleNotFoundError:
    print(
        "Missing dependency: huggingface_hub.\n"
        f"Install it with:\n  {sys.executable} -m pip install huggingface_hub",
        file=sys.stderr,
    )
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "hf_space"
SPACE_REPO_ID = os.environ.get("HF_SPACE_REPO_ID", "Nour-Azab/tunswitch-asr")


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        login(token=token)
    else:
        login()

    api = HfApi()
    if not api.repo_exists(repo_id=SPACE_REPO_ID, repo_type="space"):
        api.create_repo(
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            space_sdk="gradio",
            exist_ok=True,
        )
    api.upload_folder(
        folder_path=str(SPACE_DIR),
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        ignore_patterns=["**/__pycache__/**", "**/*.pyc"],
    )
    print(f"Deployed! Your Space is building at: https://huggingface.co/spaces/{SPACE_REPO_ID}")


if __name__ == "__main__":
    main()
