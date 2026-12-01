"""Cross-cutting utilities: reproducibility, device selection, and logging."""

from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np

if TYPE_CHECKING:
    import torch


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch and optionally request deterministic CUDA.

    Deterministic algorithms can be slower and a few operations may be
    unavailable. Training still records the seed and environment so results are
    reproducible in practice.
    """
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def get_device(preference: str = "auto") -> torch.device:
    """Return the requested device, falling back to CPU when CUDA is absent."""
    import torch

    preference = preference.lower().strip()
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        print("[warning] CUDA requested but unavailable; using CPU.")
        return torch.device("cpu")
    if preference not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    return torch.device(preference)


def device_description(device: torch.device) -> str:
    """Human-readable hardware description for reports."""
    import torch

    if device.type == "cuda":
        index = device.index or 0
        props = torch.cuda.get_device_properties(index)
        return f"CUDA:{index} {props.name} ({props.total_memory / 1024**3:.1f} GiB)"
    return "CPU"


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Measure wall-clock duration in milliseconds."""
    record: dict[str, float] = {}
    started = time.perf_counter()
    try:
        yield record
    finally:
        record["seconds"] = time.perf_counter() - started
        record["milliseconds"] = record["seconds"] * 1000.0


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically enough for experiment artifacts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON mapping."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data
