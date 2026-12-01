"""Train the custom CNN from scratch on MADBase."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .. import NUM_CLASSES
from ..config import load_training_config, resolve_path
from ..data.data_loader import build_loaders_from_config, load_processed_splits
from ..models.custom_cnn import CustomCNN
from ..utils import device_description, get_device, save_json, seed_everything
from .trainer import Trainer


def train_custom_cnn(
    config: dict[str, Any],
    *,
    epochs_override: int | None = None,
    device_override: str | None = None,
    checkpoint_override: str | None = None,
) -> dict[str, Any]:
    """Train, checkpoint, and return experiment metadata."""
    seed = int(config.get("project", {}).get("seed", 42))
    seed_everything(seed, deterministic=bool(config.get("runtime", {}).get("deterministic", True)))
    runtime = config.get("runtime", {})
    torch.set_num_threads(max(1, int(runtime.get("cpu_threads", 1))))
    device = get_device(device_override or runtime.get("device", "auto"))
    model_cfg = config["custom_cnn"]
    epochs = int(epochs_override or model_cfg["epochs"])

    processed_dir = resolve_path(config["data"]["processed_dir"])
    splits = load_processed_splits(processed_dir)
    train_loader, val_loader, _ = build_loaders_from_config(splits, config, "custom_cnn", device)
    print(
        f"Device: {device_description(device)} | train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)}"
    )

    model = CustomCNN(
        num_classes=NUM_CLASSES, dropout=float(model_cfg.get("dropout", 0.30))
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=float(model_cfg.get("label_smoothing", 0.0)))
    optimizer = AdamW(
        model.parameters(),
        lr=float(model_cfg["learning_rate"]),
        weight_decay=float(model_cfg.get("weight_decay", 0.0)),
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=float(model_cfg["learning_rate"]) * 0.01
    )

    checkpoint_path = resolve_path(
        checkpoint_override or model_cfg["checkpoint"]
    )
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        scheduler=scheduler,
        amp=bool(runtime.get("amp", True)),
        model_name="custom_cnn",
        model_config=model.model_config(),
        training_config={"custom_cnn": model_cfg, "runtime": runtime, "seed": seed},
        checkpoint_path=checkpoint_path,
    )

    started = time.perf_counter()
    history = trainer.fit(
        epochs,
        stage="custom_cnn",
        early_stopping_patience=int(model_cfg.get("early_stopping_patience", 4)),
    )
    training_seconds = time.perf_counter() - started

    history_path = resolve_path(model_cfg["history"])
    history.save(history_path)
    trainer.load_best_checkpoint()

    summary = {
        "model": "custom_cnn",
        "device": device_description(device),
        "epochs_requested": epochs,
        "epochs_completed": len(history.records),
        "training_seconds": training_seconds,
        "best_val_accuracy": trainer.best_val_accuracy,
        "best_epoch": trainer.best_epoch,
        "best_val_metrics": trainer.best_metrics,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "parameters": model.count_parameters(),
    }
    save_json(resolve_path("reports/tables/custom_cnn_training_summary.json"), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    config = load_training_config(args.config)
    summary = train_custom_cnn(
        config,
        epochs_override=args.epochs,
        device_override=args.device,
        checkpoint_override=args.checkpoint,
    )
    print(summary)


if __name__ == "__main__":
    main()
