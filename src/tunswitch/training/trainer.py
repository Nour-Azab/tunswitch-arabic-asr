"""Training engine for TunSwitch WavLM-CTC with dual optimizers, fp16, and resuming."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from tunswitch.decoding.ctc_decode import greedy_decode
from tunswitch.evaluation.metrics import compute_asr_metrics
from tunswitch.model.wavlm_ctc import TunSwitchWavLMCTC
from tunswitch.preprocessing.text import CharTokenizer
from tunswitch.training.scheduler import NewBobScheduler


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TunSwitchTrainer:
    """End-to-end CTC trainer with Adam (WavLM) + Adadelta (head) and NewBob annealing."""

    def __init__(
        self,
        model: TunSwitchWavLMCTC,
        tokenizer: CharTokenizer,
        cfg: Dict[str, Any],
        output_dir: str | Path,
        device: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.tcfg = cfg["training"]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.model = model.to(self.device)
        self.tokenizer = tokenizer

        wavlm_params = [p for p in self.model.wavlm.parameters() if p.requires_grad]
        head_params = [p for p in self.model.head.parameters() if p.requires_grad]

        self.wavlm_optimizer = torch.optim.Adam(
            wavlm_params,
            lr=float(self.tcfg["wavlm_lr"]),
        )
        self.head_optimizer = torch.optim.Adadelta(
            head_params,
            lr=float(self.tcfg["head_lr"]),
            rho=float(self.tcfg.get("head_rho", 0.95)),
            eps=float(self.tcfg.get("head_eps", 1e-8)),
        )

        self.wavlm_scheduler = NewBobScheduler(
            initial_lr=float(self.tcfg["wavlm_lr"]),
            annealing_factor=float(self.tcfg.get("newbob_wavlm_factor", 0.9)),
            improvement_threshold=float(self.tcfg.get("newbob_improvement_threshold", 0.0025)),
            patient=int(self.tcfg.get("newbob_patient", 0)),
        )
        self.head_scheduler = NewBobScheduler(
            initial_lr=float(self.tcfg["head_lr"]),
            annealing_factor=float(self.tcfg.get("newbob_head_factor", 0.8)),
            improvement_threshold=float(self.tcfg.get("newbob_improvement_threshold", 0.0025)),
            patient=int(self.tcfg.get("newbob_patient", 0)),
        )

        self.use_amp = bool(self.tcfg.get("fp16", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.ctc_loss = nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)
        self.warmup_steps = int(self.tcfg.get("warmup_steps", 500))
        self.grad_clip = float(self.tcfg.get("grad_clip", 5.0))
        self.grad_accum_steps = int(self.tcfg.get("grad_accum_steps", 1))

        self.global_step = 0
        self.best_dev_wer = float("inf")
        self.history: List[Dict[str, Any]] = []

    def _save_checkpoint(self, filename: str, epoch: int) -> Path:
        ckpt_path = self.output_dir / filename
        tmp_path = ckpt_path.with_suffix(".tmp")
        payload = {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_dev_wer": self.best_dev_wer,
            "model_state": self.model.state_dict(),
            "wavlm_opt_state": self.wavlm_optimizer.state_dict(),
            "head_opt_state": self.head_optimizer.state_dict(),
            "wavlm_sched_state": self.wavlm_scheduler.state_dict(),
            "head_sched_state": self.head_scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "history": self.history,
        }
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, ckpt_path: str | Path) -> int:
        """Resume training state and return the next epoch index (1-based)."""
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state"])
        self.wavlm_optimizer.load_state_dict(payload["wavlm_opt_state"])
        self.head_optimizer.load_state_dict(payload["head_opt_state"])
        self.wavlm_scheduler.load_state_dict(payload["wavlm_sched_state"])
        self.head_scheduler.load_state_dict(payload["head_sched_state"])
        self.scaler.load_state_dict(payload["scaler_state"])
        self.global_step = int(payload["global_step"])
        self.best_dev_wer = float(payload["best_dev_wer"])
        self.history = list(payload.get("history", []))
        return int(payload["epoch"]) + 1

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[float, float, float]:
        self.model.train()
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        total_loss = 0.0
        steps_counted = 0
        self.wavlm_optimizer.zero_grad(set_to_none=True)
        self.head_optimizer.zero_grad(set_to_none=True)

        epoch_start = time.time()
        data_wait_s = 0.0
        wait_start = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=True)
        for step_idx, batch in enumerate(pbar, start=1):
            data_wait_s += time.time() - wait_start
            waveforms = batch["waveforms"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            waveform_lengths = batch["waveform_lengths"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=torch.float16):
                logits, output_lengths = self.model(
                    waveforms=waveforms,
                    waveform_lengths=waveform_lengths,
                    attention_mask=attention_mask,
                )

            # Mandatory fp32 log_softmax + CTCLoss to prevent fp16 NaNs.
            log_probs = F.log_softmax(logits.float(), dim=-1)
            loss = self.ctc_loss(
                log_probs.transpose(0, 1),
                targets,
                output_lengths.cpu(),
                target_lengths.cpu(),
            )

            if not torch.isfinite(loss):
                self.wavlm_optimizer.zero_grad(set_to_none=True)
                self.head_optimizer.zero_grad(set_to_none=True)
                wait_start = time.time()
                continue

            scaled_loss = loss / self.grad_accum_steps
            self.scaler.scale(scaled_loss).backward()

            total_loss += float(loss.item())
            steps_counted += 1

            should_step = (step_idx % self.grad_accum_steps == 0) or (step_idx == len(train_loader))
            if should_step:
                self.scaler.unscale_(self.head_optimizer)
                if self.global_step >= self.warmup_steps:
                    self.scaler.unscale_(self.wavlm_optimizer)
                    total_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    if not torch.isfinite(total_norm):
                        self.scaler.update()
                        self.wavlm_optimizer.zero_grad(set_to_none=True)
                        self.head_optimizer.zero_grad(set_to_none=True)
                        wait_start = time.time()
                        continue
                    self.scaler.step(self.wavlm_optimizer)
                else:
                    self.wavlm_optimizer.zero_grad(set_to_none=True)
                    total_norm = nn.utils.clip_grad_norm_(self.model.head.parameters(), self.grad_clip)
                    if not torch.isfinite(total_norm):
                        self.scaler.update()
                        self.head_optimizer.zero_grad(set_to_none=True)
                        wait_start = time.time()
                        continue

                self.scaler.step(self.head_optimizer)
                self.scaler.update()

                self.wavlm_optimizer.zero_grad(set_to_none=True)
                self.head_optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            pbar.set_postfix(
                loss=f"{total_loss / max(1, steps_counted):.3f}",
                step=self.global_step,
            )
            wait_start = time.time()

        epoch_s = max(1e-6, time.time() - epoch_start)
        data_pct = 100.0 * data_wait_s / epoch_s
        return total_loss / max(1, steps_counted), epoch_s, data_pct

    @torch.no_grad()
    def evaluate(self, dev_loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        batches = 0
        refs: List[str] = []
        hyps: List[str] = []

        for batch in dev_loader:
            waveforms = batch["waveforms"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            waveform_lengths = batch["waveform_lengths"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=torch.float16):
                logits, output_lengths = self.model(
                    waveforms=waveforms,
                    waveform_lengths=waveform_lengths,
                    attention_mask=attention_mask,
                )

            log_probs = F.log_softmax(logits.float(), dim=-1)
            loss = self.ctc_loss(
                log_probs.transpose(0, 1),
                targets,
                output_lengths.cpu(),
                target_lengths.cpu(),
            )
            if torch.isfinite(loss):
                total_loss += float(loss.item())
                batches += 1

            hyps.extend(greedy_decode(log_probs, output_lengths, self.tokenizer))
            refs.extend(batch["texts"])

        metrics = compute_asr_metrics(refs, hyps)
        metrics["val_loss"] = total_loss / max(1, batches)
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        dev_loader: DataLoader,
        resume_from: Optional[str | Path] = None,
        start_epoch_offset: int = 0,
        initial_history: Optional[List[Dict[str, Any]]] = None,
        init_best_dev_wer: Optional[float] = None,
    ) -> pd.DataFrame:
        epochs = int(self.tcfg["epochs"])
        total_display_epochs = start_epoch_offset + epochs
        max_hours_raw = self.tcfg.get("max_hours", None)
        max_hours = float(max_hours_raw) if max_hours_raw is not None else None
        fit_start = time.time()
        epoch_durations: List[float] = []

        if initial_history:
            self.history = list(initial_history)
            if self.history and "global_step" in self.history[-1]:
                self.global_step = max(self.global_step, int(self.history[-1]["global_step"]))
        if init_best_dev_wer is not None:
            self.best_dev_wer = float(init_best_dev_wer)
            self.wavlm_scheduler.best_metric = float(init_best_dev_wer)
            self.head_scheduler.best_metric = float(init_best_dev_wer)

        start_epoch = 1
        if resume_from is not None and Path(resume_from).exists():
            print(f"Resuming training from {resume_from}...")
            start_epoch = self.load_checkpoint(resume_from)

        for local_epoch in range(start_epoch, epochs + 1):
            epoch = start_epoch_offset + local_epoch
            train_loss, epoch_s, data_pct = self.train_epoch(train_loader, epoch)
            epoch_durations.append(epoch_s)
            dev_metrics = self.evaluate(dev_loader)
            dev_wer = dev_metrics["wer"]

            if (train_loss == 0.0) or (dev_metrics["val_loss"] == 0.0 and dev_wer >= 0.99):
                best_weights = self.output_dir / "best_model" / "model.pt"
                if best_weights.exists():
                    print(
                        f"[Epoch {epoch}/{total_display_epochs}] Detected NaN collapse "
                        f"(train_loss={train_loss:.4f}, val_loss={dev_metrics['val_loss']:.4f}); "
                        "reloading best_model and halving learning rates."
                    )
                    state = torch.load(best_weights, map_location=self.device, weights_only=True)
                    self.model.load_state_dict(state, strict=True)
                    self.wavlm_scheduler.lr *= 0.5
                    self.head_scheduler.lr *= 0.5
                    self.wavlm_scheduler.apply_to(self.wavlm_optimizer)
                    self.head_scheduler.apply_to(self.head_optimizer)
                    continue

            self.wavlm_scheduler.step(dev_wer)
            self.head_scheduler.step(dev_wer)
            self.wavlm_scheduler.apply_to(self.wavlm_optimizer)
            self.head_scheduler.apply_to(self.head_optimizer)

            row = {
                "epoch": epoch,
                "global_step": self.global_step,
                "train_loss": round(train_loss, 4),
                "val_loss": round(dev_metrics["val_loss"], 4),
                "dev_wer": round(dev_wer, 4),
                "dev_cer": round(dev_metrics["cer"], 4),
                "wavlm_lr": self.wavlm_scheduler.lr,
                "head_lr": self.head_scheduler.lr,
                "epoch_min": round(epoch_s / 60.0, 2),
                "data_pct": round(data_pct, 1),
            }
            self.history.append(row)
            pd.DataFrame(self.history).to_csv(self.output_dir / "history.csv", index=False)

            self._save_checkpoint("latest.pt", local_epoch)
            if dev_wer < self.best_dev_wer:
                self.best_dev_wer = dev_wer
                self.model.save_pretrained(self.output_dir / "best_model", tokenizer=self.tokenizer)

            print(
                f"[Epoch {epoch}/{total_display_epochs}] train_loss={train_loss:.4f} "
                f"val_loss={dev_metrics['val_loss']:.4f} "
                f"dev_wer={dev_wer * 100:.2f}% dev_cer={dev_metrics['cer'] * 100:.2f}% "
                f"(best={self.best_dev_wer * 100:.2f}%) | "
                f"time={epoch_s / 60.0:.1f}m (data_wait={data_pct:.1f}%)"
            )

            if max_hours is not None and local_epoch < epochs:
                elapsed_h = (time.time() - fit_start) / 3600.0
                est_next_h = (sum(epoch_durations) / len(epoch_durations)) / 3600.0
                if elapsed_h + est_next_h > max_hours:
                    print(
                        f"Clean-stop guard: elapsed={elapsed_h:.2f}h + est_next={est_next_h:.2f}h "
                        f"> max_hours={max_hours:.2f}h. Saved latest.pt at epoch {epoch}; "
                        f"attach this notebook's output to resume from epoch {epoch + 1}."
                    )
                    break

        return pd.DataFrame(self.history)

    def push_to_hub(self, repo_id: str, token: Optional[str] = None, private: bool = False) -> str:
        """Upload ``best_model/`` and ``history.csv`` to the Hugging Face Hub."""
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, exist_ok=True, private=private)
        best_dir = self.output_dir / "best_model"
        if not best_dir.exists():
            best_dir = self.model.save_pretrained(best_dir, tokenizer=self.tokenizer)
        api.upload_folder(folder_path=str(best_dir), repo_id=repo_id, token=token)
        hist_path = self.output_dir / "history.csv"
        if hist_path.exists():
            api.upload_file(
                path_or_fileobj=str(hist_path),
                path_in_repo="history.csv",
                repo_id=repo_id,
                token=token,
            )
        return f"https://huggingface.co/{repo_id}"
