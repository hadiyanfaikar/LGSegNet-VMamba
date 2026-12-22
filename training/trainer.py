import math
import os
import time
from typing import Dict, Any, Optional, Callable
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.device import get_device, get_amp_dtype, get_memory_stats, clear_cuda_cache, is_cuda_oom
from utils.logger import get_logger, MetricTracker
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler
from training.checkpoint import save_checkpoint, load_checkpoint
from evaluation.metrics import evaluate_batch_predictions


class Trainer:
    """Memory-aware PyTorch segmentation trainer with AMP, grad accumulation, and OOM fallback."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        cfg: Dict[str, Any],
        device: Optional[torch.device] = None,
        trial_callback: Optional[Callable[[int, float], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.tcfg = cfg.get("training", {})
        self.exp_cfg = cfg.get("experiment", {})
        self.device = device or get_device(prefer_gpu=True)
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.trial_callback = trial_callback

        out_dir = self.exp_cfg.get("output_dir", "outputs")
        exp_name = self.exp_cfg.get("name", "experiment")
        self.ckpt_dir = os.path.join(out_dir, "checkpoints", exp_name)
        self.log_dir = os.path.join(out_dir, "logs", exp_name)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        self.logger = get_logger(f"Trainer.{exp_name}", log_file=os.path.join(self.log_dir, "train.log"))
        self.tracker = MetricTracker(self.log_dir)

        self.use_amp = bool(self.tcfg.get("amp", True)) and self.device.type == "cuda"
        self.amp_dtype = get_amp_dtype(self.tcfg.get("amp_dtype", "float16"))
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.amp_dtype == torch.float16))
        self.grad_accum = max(1, int(self.tcfg.get("gradient_accumulation", 1)))
        self.grad_clip = float(self.tcfg.get("grad_clip", 1.0))
        self.early_stopping = int(self.tcfg.get("early_stopping", 15))
        self.multi_label = bool(cfg.get("data", {}).get("multi_label", True))

        self.optimizer = build_optimizer(self.model, cfg)
        self.scheduler = None
        self._pending_scheduler_state = None
        self.best_val_dice = -1.0
        self.start_epoch = 0

    def resume(self, checkpoint_path: str) -> None:
        ckpt = load_checkpoint(
            checkpoint_path, self.model, optimizer=self.optimizer, scheduler=None, map_location=self.device
        )
        self._pending_scheduler_state = ckpt.get("scheduler_state_dict")
        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        self.best_val_dice = float(ckpt.get("best_score", -1.0))
        self.logger.info(f"Resumed from {checkpoint_path} at epoch {self.start_epoch}")

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                logits = self.model(images)
                loss = self.criterion(logits, masks) / self.grad_accum

            self.scaler.scale(loss).backward()

            if (step + 1) % self.grad_accum == 0 or (step + 1) == len(loader):
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if isinstance(self.scheduler, torch.optim.lr_scheduler.OneCycleLR):
                    self.scheduler.step()

            total_loss += float(loss.item()) * self.grad_accum
            num_batches += 1

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def _validate_epoch(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        dice_sum = 0.0
        iou_sum = 0.0
        total_samples = 0

        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)
            bsz = images.shape[0]

            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

            total_loss += float(loss.item()) * bsz
            metrics = evaluate_batch_predictions(
                logits, masks, multi_label=self.multi_label, compute_surface=False
            )
            dice_sum += metrics["mean"]["dice"] * bsz
            iou_sum += metrics["mean"]["iou"] * bsz
            total_samples += bsz

        denom = max(1, total_samples)
        return {
            "val_loss": total_loss / denom,
            "val_dice": float(dice_sum / denom),
            "val_iou": float(iou_sum / denom),
        }

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: Optional[int] = None) -> Dict[str, Any]:
        total_epochs = epochs or int(self.tcfg.get("epochs", 100))
        self.scheduler = build_scheduler(
            self.optimizer, self.cfg, steps_per_epoch=max(1, math.ceil(len(train_loader) / self.grad_accum))
        )
        if self._pending_scheduler_state is not None and self.scheduler is not None:
            self.scheduler.load_state_dict(self._pending_scheduler_state)
            self._pending_scheduler_state = None

        epochs_no_improve = 0
        history = []

        for epoch in range(self.start_epoch, total_epochs):
            t0 = time.perf_counter()
            try:
                train_loss = self._train_epoch(train_loader)
                val_metrics = self._validate_epoch(val_loader)
            except RuntimeError as exc:
                if is_cuda_oom(exc) and self.tcfg.get("oom_fallback", True):
                    clear_cuda_cache()
                    self.logger.error(
                        f"CUDA OutOfMemoryError at epoch {epoch}: {exc}. "
                        "Clearing cache and raising controlled OOM report (reduce batch_size or image_size, or enable gradient_checkpointing)."
                    )
                    raise
                raise

            if self.scheduler is not None and not isinstance(self.scheduler, torch.optim.lr_scheduler.OneCycleLR):
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["val_dice"])
                else:
                    self.scheduler.step()

            elapsed = time.perf_counter() - t0
            mem = get_memory_stats()
            lr = self.optimizer.param_groups[0]["lr"]

            row = {
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_metrics["val_loss"], 5),
                "val_dice": round(val_metrics["val_dice"], 5),
                "val_iou": round(val_metrics["val_iou"], 5),
                "lr": lr,
                "epoch_time_s": round(elapsed, 2),
                "gpu_max_mb": mem.get("gpu_max_allocated_mb", 0.0),
            }
            self.tracker.log(epoch + 1, row)
            history.append({"epoch": epoch + 1, **row})
            self.logger.info(
                f"Epoch {epoch + 1}/{total_epochs} | train_loss={row['train_loss']:.4f} | "
                f"val_dice={row['val_dice']:.4f} | val_iou={row['val_iou']:.4f} | "
                f"lr={lr:.2e} | time={row['epoch_time_s']}s | gpu_max={row['gpu_max_mb']}MB"
            )

            save_checkpoint(
                os.path.join(self.ckpt_dir, "last_model.pth"),
                self.model,
                self.optimizer,
                self.scheduler,
                epoch=epoch,
                best_score=self.best_val_dice,
                config=self.cfg,
            )

            if val_metrics["val_dice"] > self.best_val_dice:
                self.best_val_dice = val_metrics["val_dice"]
                epochs_no_improve = 0
                save_checkpoint(
                    os.path.join(self.ckpt_dir, "best_model.pth"),
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch=epoch,
                    best_score=self.best_val_dice,
                    config=self.cfg,
                )
            else:
                epochs_no_improve += 1

            if self.trial_callback is not None:
                self.trial_callback(epoch, val_metrics["val_dice"])

            if self.early_stopping > 0 and epochs_no_improve >= self.early_stopping:
                self.logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break

        self.tracker.close()
        return {
            "best_val_dice": self.best_val_dice,
            "best_checkpoint": os.path.join(self.ckpt_dir, "best_model.pth"),
            "last_checkpoint": os.path.join(self.ckpt_dir, "last_model.pth"),
            "history": history,
        }
