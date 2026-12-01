"""Reproducible DataLoaders for the canonical digit dataset.

Public helpers
--------------
``load_processed_splits``
    Load the three prepared ``.npy`` pairs.
``build_dataloader``
    Build one loader (deterministic shuffling, optional training augmentation).
``build_dataloaders``
    Config-driven convenience API returning ``{"train", "validation", "test"}``.
``build_loaders_from_config``
    Backwards-compatible API used by the training scripts.

The shared loaders always emit ``float32 [B, 1, 28, 28]`` in ``[0, 1]`` and
``int64 [B]`` labels. ResNet-specific channel repetition/resizing/normalization
happen inside its model wrapper, never here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import load_data_config, resolve_path
from ..utils import seed_everything
from .augmentation import (
    build_eval_transform,
    build_train_transform,
    build_train_transform_from_config,
)
from .dataset import ArabicDigitDataset, load_processed_split

__all__ = [
    "load_processed_splits",
    "build_dataloader",
    "build_dataloaders",
    "build_loaders_from_config",
    "describe_loaders",
    "seed_for_run",
]


def load_processed_splits(processed_dir: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load train, validation, and test arrays produced by prepare-data."""
    return {
        split: load_processed_split(processed_dir, split)
        for split in ("train", "validation", "test")
    }


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed((seed + worker_id) % (2**32))


def build_dataloader(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    train: bool,
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool | None = None,
    seed: int = 42,
    shuffle: bool | None = None,
    augment: bool | None = None,
    drop_last: bool = False,
    persistent_workers: bool = False,
    split: str | None = None,
    transform=None,
) -> DataLoader:
    """Create a deterministic DataLoader for canonical digit arrays.

    ``augment`` defaults to ``train``. Pass ``False`` for deterministic
    evaluation-style batches in tests or when measuring clean accuracy.
    A ready-made ``transform`` (e.g. from
    :func:`build_train_transform_from_config`) takes precedence.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if transform is None:
        if augment is None:
            augment = train
        transform = build_train_transform() if augment else build_eval_transform()
    dataset = ArabicDigitDataset(images, labels, transform=transform, split=split)
    if shuffle is None:
        shuffle = train
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    workers = max(0, int(num_workers))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=workers,
        pin_memory=bool(pin_memory),
        drop_last=bool(drop_last),
        generator=generator if shuffle else None,
        worker_init_fn=_worker_init if workers > 0 else None,
        persistent_workers=bool(persistent_workers and workers > 0),
    )


def _resolve_pin_memory(value: Any, device: torch.device | str | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or str(value).lower() == "auto":
        if device is not None and torch.device(device).type == "cuda":
            return True
        return torch.cuda.is_available()
    return str(value).lower() in {"1", "true", "yes"}


def build_dataloaders(
    config: dict[str, Any] | None = None,
    *,
    splits: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    device: torch.device | str | None = None,
    num_workers: int | None = None,
    include_test: bool = True,
) -> dict[str, DataLoader]:
    """Build train/validation/test loaders from ``configs/data_config.yaml``.

    The validation and test loaders never shuffle and never augment. The test
    loader is built from the locked official split and must only be used for the
    final evaluation.
    """
    config = config or load_data_config()
    loader_cfg = config.get("dataloader", {})
    seed = int(config.get("project", {}).get("seed", 42))
    if splits is None:
        processed_dir = resolve_path(config["paths"]["processed_dir"])
        splits = load_processed_splits(processed_dir)

    workers = int(loader_cfg.get("num_workers", 2) if num_workers is None else num_workers)
    pin = _resolve_pin_memory(loader_cfg.get("pin_memory", "auto"), device)
    persistent = bool(loader_cfg.get("persistent_workers", False))
    train_transform = build_train_transform_from_config(config)

    loaders = {
        "train": build_dataloader(
            *splits["train"],
            train=True,
            batch_size=int(loader_cfg.get("batch_size", 128)),
            num_workers=workers,
            pin_memory=pin,
            seed=seed,
            drop_last=bool(loader_cfg.get("drop_last", False)),
            persistent_workers=persistent,
            split="train",
            transform=train_transform,
            augment=False if train_transform is None else None,
        ),
        "validation": build_dataloader(
            *splits["validation"],
            train=False,
            batch_size=int(
                loader_cfg.get(
                    "validation_batch_size", loader_cfg.get("batch_size", 128)
                )
            ),
            num_workers=workers,
            pin_memory=pin,
            seed=seed,
            shuffle=False,
            augment=False,
            split="validation",
        ),
    }
    if include_test:
        loaders["test"] = build_dataloader(
            *splits["test"],
            train=False,
            batch_size=int(loader_cfg.get("test_batch_size", 256)),
            num_workers=workers,
            pin_memory=pin,
            seed=seed,
            shuffle=False,
            augment=False,
            split="test",
        )
    return loaders


def build_loaders_from_config(
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    config: dict[str, Any],
    model_key: str,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/validation/test loaders for a model section of the config.

    Kept as the training scripts' entry point. Model-specific batch sizes are
    read from ``config[model_key]`` and fall back to ``config["data"]``.
    """
    runtime = config.get("runtime", {})
    model_config = config[model_key]
    data_config = config.get("data", {})
    batch_size = int(model_config.get("batch_size", data_config.get("batch_size", 128)))
    val_batch = int(
        model_config.get("val_batch_size", data_config.get("val_batch_size", 256))
    )
    num_workers = int(runtime.get("num_workers", 2))
    seed = int(config.get("project", {}).get("seed", 42))
    pin = device.type == "cuda"

    train_loader = build_dataloader(
        *splits["train"],
        train=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin,
        seed=seed,
        split="train",
    )
    val_loader = build_dataloader(
        *splits["validation"],
        train=False,
        batch_size=val_batch,
        num_workers=num_workers,
        pin_memory=pin,
        seed=seed,
        shuffle=False,
        augment=False,
        split="validation",
    )
    test_loader = build_dataloader(
        *splits["test"],
        train=False,
        batch_size=val_batch,
        num_workers=num_workers,
        pin_memory=pin,
        seed=seed,
        shuffle=False,
        augment=False,
        split="test",
    )
    return train_loader, val_loader, test_loader


def describe_loaders(loaders: dict[str, DataLoader]) -> dict[str, dict[str, Any]]:
    """Compact summary useful for logs and the data report."""
    summary: dict[str, dict[str, Any]] = {}
    for name, loader in loaders.items():
        dataset = loader.dataset
        summary[name] = {
            "samples": len(dataset),  # type: ignore[arg-type]
            "batch_size": loader.batch_size,
            "batches": len(loader),
            "shuffle": bool(loader.sampler.__class__.__name__ != "SequentialSampler"),
            "augmentation": dataset.transform is not None,  # type: ignore[attr-defined]
            "num_workers": loader.num_workers,
            "pin_memory": bool(loader.pin_memory),
        }
    return summary


def seed_for_run(seed: int = 42) -> None:
    """Small helper used by scripts/tests."""
    seed_everything(seed)
