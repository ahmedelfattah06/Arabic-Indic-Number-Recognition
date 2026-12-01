"""Small, dependency-free training callbacks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EarlyStopping:
    """Stop when a monitored metric stops improving."""

    patience: int = 4
    min_delta: float = 1e-4
    mode: str = "max"
    best: float | None = None
    counter: int = 0
    stopped_epoch: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        if self.patience < 1:
            raise ValueError("patience must be positive")

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def step(self, value: float) -> bool:
        """Update state and return True when training should stop."""
        if self._improved(value):
            self.best = float(value)
            self.counter = 0
            return False
        self.counter += 1
        if self.counter >= self.patience:
            self.stopped_epoch = self.counter
            return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best": self.best,
            "counter": self.counter,
            "stopped_epoch": self.stopped_epoch,
        }


@dataclass
class TrainingHistory:
    """Epoch records for loss/accuracy curves and reports."""

    records: list[dict[str, Any]] = field(default_factory=list)

    def append(self, record: dict[str, Any]) -> None:
        self.records.append(record)

    def to_dict(self) -> dict[str, Any]:
        return {"epochs": self.records}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)

    @property
    def best_val_accuracy(self) -> float:
        values = [float(record["val_accuracy"]) for record in self.records]
        return max(values) if values else 0.0
