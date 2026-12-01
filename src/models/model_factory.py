"""Model construction and checkpoint I/O shared by training, evaluation, and app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .. import ARABIC_DIGITS
from .custom_cnn import CustomCNN
from .resnet_wrapper import ResNet18DigitClassifier

MODEL_NAMES = ("custom_cnn", "resnet18")


def build_model(name: str, model_config: dict[str, Any] | None = None, **overrides) -> torch.nn.Module:
    """Build one of the supported models.

    ``pretrained`` defaults to False for reproducibility when loading a saved
    checkpoint; training scripts explicitly request ImageNet weights.
    """
    name = name.lower()
    config = dict(model_config or {})
    config.update(overrides)
    if name == "custom_cnn":
        return CustomCNN(
            num_classes=int(config.get("num_classes", 10)),
            dropout=float(config.get("dropout", 0.30)),
            in_channels=int(config.get("in_channels", 1)),
        )
    if name == "resnet18":
        return ResNet18DigitClassifier(
            num_classes=int(config.get("num_classes", 10)),
            pretrained=bool(config.get("pretrained", False)),
            input_size=int(config.get("input_size", 112)),
            freeze_backbone=bool(config.get("freeze_backbone", False)),
        )
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}.")


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    model_name: str,
    model_config: dict[str, Any],
    training_config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    epoch: int | None = None,
    history: dict[str, Any] | None = None,
) -> None:
    """Save a self-describing checkpoint (weights plus enough metadata to reload)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_name": model_name,
        "model_config": model_config,
        "class_names": list(ARABIC_DIGITS),
        "state_dict": model.state_dict(),
        "training_config": training_config or {},
        "metrics": metrics or {},
        "epoch": epoch,
        "history": history or {},
    }
    torch.save(payload, path)


def load_model_from_checkpoint(
    path: str | Path,
    model_name: str | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a checkpoint and return an eval-mode model plus checkpoint metadata."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    device = torch.device(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Unrecognized checkpoint format: expected a dictionary.")
    resolved_name = (model_name or checkpoint.get("model_name", "")).lower()
    if resolved_name not in MODEL_NAMES:
        raise ValueError(
            f"Checkpoint does not identify a supported model (got {resolved_name!r})."
        )
    model_config = dict(checkpoint.get("model_config", {}))
    model_config["pretrained"] = False
    model = build_model(resolved_name, model_config)
    state = checkpoint.get("state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"Checkpoint is missing parameters: {missing[:5]}")
    if unexpected:
        print(f"[warning] Ignoring unexpected checkpoint keys: {unexpected[:5]}")
    model.to(device)
    model.eval()
    metadata = {
        "model_name": resolved_name,
        "model_config": model_config,
        "class_names": checkpoint.get("class_names", list(ARABIC_DIGITS)),
        "metrics": checkpoint.get("metrics", {}),
        "epoch": checkpoint.get("epoch"),
        "training_config": checkpoint.get("training_config", {}),
        "path": str(path),
    }
    return model, metadata
