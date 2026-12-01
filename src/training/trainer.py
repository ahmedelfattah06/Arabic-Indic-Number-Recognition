"""Reusable training loop with validation, early stopping, and checkpointing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from ..models.model_factory import save_checkpoint
from .callbacks import EarlyStopping, TrainingHistory


class Trainer:
    """Train one PyTorch model on canonical digit tensors."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        *,
        scheduler: LRScheduler | None = None,
        amp: bool = True,
        grad_clip: float = 1.0,
        model_name: str = "",
        model_config: dict[str, Any] | None = None,
        training_config: dict[str, Any] | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.amp = bool(amp and device.type == "cuda")
        self.grad_clip = grad_clip
        self.model_name = model_name
        self.model_config = model_config or {}
        self.training_config = training_config or {}
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.history = TrainingHistory()
        self.best_val_accuracy = -1.0
        self.best_epoch: int | None = None
        self.best_metrics: dict[str, Any] = {}

    def set_optimizer(
        self, optimizer: Optimizer, scheduler: LRScheduler | None = None
    ) -> None:
        """Replace the optimizer between fine-tuning stages."""
        self.optimizer = optimizer
        self.scheduler = scheduler

    def _run_epoch(self) -> tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, labels)
            self.scaler.scale(loss).backward()
            if self.grad_clip and self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch = labels.numel()
            running_loss += float(loss.detach().item()) * batch
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += batch
        return running_loss / max(total, 1), correct / max(total, 1)

    @torch.no_grad()
    def validate(self) -> tuple[float, float]:
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, labels)
            batch = labels.numel()
            running_loss += float(loss.item()) * batch
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += batch
        return running_loss / max(total, 1), correct / max(total, 1)

    def fit(
        self,
        epochs: int,
        *,
        stage: str = "",
        early_stopping_patience: int = 4,
        reset_early_stopping: bool = True,
    ) -> TrainingHistory:
        """Run up to ``epochs`` epochs and return all recorded metrics.

        Model selection uses validation accuracy only. The locked test set is
        never passed to this method.
        """
        if epochs < 1:
            raise ValueError("epochs must be positive")
        stopper = EarlyStopping(patience=early_stopping_patience, mode="max")
        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            train_loss, train_accuracy = self._run_epoch()
            val_loss, val_accuracy = self.validate()
            elapsed = time.perf_counter() - started
            if self.scheduler is not None:
                self.scheduler.step()
            learning_rate = float(self.optimizer.param_groups[0]["lr"])
            record = {
                "stage": stage,
                "stage_epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "learning_rate": learning_rate,
                "epoch_seconds": elapsed,
            }
            self.history.append(record)

            improved = val_accuracy > self.best_val_accuracy + 1e-4
            if improved:
                self.best_val_accuracy = val_accuracy
                self.best_epoch = epoch
                self.best_metrics = {
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "stage": stage,
                    "stage_epoch": epoch,
                }
                if self.checkpoint_path and self.model_name:
                    save_checkpoint(
                        self.checkpoint_path,
                        self.model,
                        model_name=self.model_name,
                        model_config=self.model_config,
                        training_config=self.training_config,
                        metrics=self.best_metrics,
                        epoch=epoch,
                        history=self.history.to_dict(),
                    )

            print(
                f"[{stage or 'train'}] epoch {epoch:02d}/{epochs:02d} "
                f"train_loss={train_loss:.4f} train_acc={train_accuracy * 100:.2f}% "
                f"val_loss={val_loss:.4f} val_acc={val_accuracy * 100:.2f}% "
                f"lr={learning_rate:.2e} {elapsed:.1f}s"
                + ("  *best*" if improved else "")
            )
            if stopper.step(val_accuracy):
                print(
                    f"[{stage or 'train'}] early stopping after {epoch} epochs "
                    f"without validation improvement."
                )
                break
        return self.history

    def load_best_checkpoint(self) -> None:
        """Restore the best validation checkpoint into the model."""
        if not self.checkpoint_path or not self.checkpoint_path.is_file():
            raise FileNotFoundError("No checkpoint is available to restore.")
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(self.device)
        self.model.eval()
