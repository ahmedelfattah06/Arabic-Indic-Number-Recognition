"""Two-stage ResNet18 transfer learning on MADBase."""

from __future__ import annotations

import argparse
import time
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .. import NUM_CLASSES
from ..config import load_training_config, resolve_path
from ..data.data_loader import build_loaders_from_config, load_processed_splits
from ..models.resnet_wrapper import ResNet18DigitClassifier
from ..utils import device_description, get_device, save_json, seed_everything
from .trainer import Trainer


def train_resnet18(
    config: dict[str, Any],
    *,
    stage1_epochs: int | None = None,
    stage2_epochs: int | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run head-only training, then fine-tune layer4 and the head."""
    seed = int(config.get("project", {}).get("seed", 42))
    seed_everything(seed, deterministic=bool(config.get("runtime", {}).get("deterministic", True)))
    runtime = config.get("runtime", {})
    torch.set_num_threads(max(1, int(runtime.get("cpu_threads", 1))))
    device = get_device(device_override or runtime.get("device", "auto"))
    model_cfg = config["resnet18"]
    input_size = int(model_cfg.get("input_size", 112))
    stage1_epochs = int(stage1_epochs or model_cfg["epochs_stage1"])
    stage2_epochs = int(stage2_epochs or model_cfg["epochs_stage2"])

    splits = load_processed_splits(resolve_path(config["data"]["processed_dir"]))
    train_loader, val_loader, _ = build_loaders_from_config(splits, config, "resnet18", device)
    print(
        f"Device: {device_description(device)} | train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} | input={input_size}x{input_size}"
    )

    try:
        model = ResNet18DigitClassifier(
            num_classes=NUM_CLASSES,
            pretrained=True,
            input_size=input_size,
            freeze_backbone=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not create the ImageNet-pretrained ResNet18. The first run "
            "downloads the official torchvision weights and needs network access. "
            f"Original error: {exc}"
        ) from exc

    criterion = nn.CrossEntropyLoss(label_smoothing=float(model_cfg.get("label_smoothing", 0.0)))
    checkpoint_path = resolve_path(model_cfg["checkpoint"])

    stage1_optimizer = AdamW(
        model.trainable_parameters(),
        lr=float(model_cfg["stage1_learning_rate"]),
        weight_decay=float(model_cfg.get("weight_decay", 0.0)),
    )
    stage1_scheduler = CosineAnnealingLR(
        stage1_optimizer, T_max=max(1, stage1_epochs), eta_min=1e-5
    )
    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        criterion,
        stage1_optimizer,
        device,
        scheduler=stage1_scheduler,
        amp=bool(runtime.get("amp", True)),
        model_name="resnet18",
        model_config=model.model_config(),
        training_config={"resnet18": model_cfg, "runtime": runtime, "seed": seed},
        checkpoint_path=checkpoint_path,
    )

    total_started = time.perf_counter()
    stage1_started = time.perf_counter()
    trainer.fit(
        stage1_epochs,
        stage="stage1_head",
        early_stopping_patience=int(model_cfg.get("early_stopping_patience", 4)),
    )
    stage1_seconds = time.perf_counter() - stage1_started
    trainer.load_best_checkpoint()

    # Stage 2: unfreeze the final residual block and fine-tune at a low LR.
    model.unfreeze_layer4()
    stage2_optimizer = AdamW(
        model.trainable_parameters(),
        lr=float(model_cfg["stage2_learning_rate"]),
        weight_decay=float(model_cfg.get("weight_decay", 0.0)),
    )
    stage2_scheduler = CosineAnnealingLR(
        stage2_optimizer, T_max=max(1, stage2_epochs), eta_min=1e-6
    )
    trainer.set_optimizer(stage2_optimizer, stage2_scheduler)
    stage2_started = time.perf_counter()
    trainer.fit(
        stage2_epochs,
        stage="stage2_layer4",
        early_stopping_patience=int(model_cfg.get("early_stopping_patience", 4)),
        reset_early_stopping=True,
    )
    stage2_seconds = time.perf_counter() - stage2_started
    total_seconds = time.perf_counter() - total_started

    history_path = resolve_path(model_cfg["history"])
    trainer.history.save(history_path)
    trainer.load_best_checkpoint()

    summary = {
        "model": "resnet18",
        "device": device_description(device),
        "input_size": input_size,
        "stage1_epochs_requested": stage1_epochs,
        "stage2_epochs_requested": stage2_epochs,
        "stage1_seconds": stage1_seconds,
        "stage2_seconds": stage2_seconds,
        "training_seconds": total_seconds,
        "epochs_completed": len(trainer.history.records),
        "best_val_accuracy": trainer.best_val_accuracy,
        "best_epoch": trainer.best_epoch,
        "best_val_metrics": trainer.best_metrics,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "parameters_total": sum(parameter.numel() for parameter in model.parameters()),
        "parameters_trainable_stage1": sum(
            parameter.numel() for parameter in model.backbone.fc.parameters()
        ),
    }
    save_json(resolve_path("reports/tables/resnet18_training_summary.json"), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    args = parser.parse_args()
    config = load_training_config(args.config)
    summary = train_resnet18(
        config,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        device_override=args.device,
    )
    print(summary)


if __name__ == "__main__":
    main()
