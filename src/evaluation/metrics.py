"""Digit-level and full-number metrics.

Digit accuracy and full-number accuracy are deliberately separate. A sequence
is only correct when every digit AND the order are correct.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .. import ARABIC_DIGITS, NUM_CLASSES


def compute_digit_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    probabilities: np.ndarray | None = None,
) -> dict:
    """Compute accuracy, macro/weighted F1, per-class accuracy, and confusion."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    labels = list(range(NUM_CLASSES))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    row_totals = matrix.sum(axis=1)
    per_class_accuracy = np.divide(
        np.diag(matrix),
        row_totals,
        out=np.zeros(NUM_CLASSES, dtype=np.float64),
        where=row_totals > 0,
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    result = {
        "n_samples": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "per_class": {
            ARABIC_DIGITS[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "accuracy": float(per_class_accuracy[i]),
                "support": int(support[i]),
            }
            for i in range(NUM_CLASSES)
        },
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=list(ARABIC_DIGITS),
            zero_division=0,
            output_dict=True,
        ),
    }
    if probabilities is not None:
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if probabilities.shape != (y_true.size, NUM_CLASSES):
            raise ValueError("probabilities must have shape (N, 10)")
        chosen = probabilities[np.arange(y_true.size), y_true]
        result["loss"] = float(-np.log(np.clip(chosen, 1e-12, 1.0)).mean())
        top3 = np.argsort(probabilities, axis=1)[:, -3:]
        result["top3_accuracy"] = float(np.mean([y in row for y, row in zip(y_true, top3)]))
        result["mean_confidence"] = float(probabilities.max(axis=1).mean())
    return result


def full_number_accuracy(
    targets: Iterable[Sequence[int]], predictions: Iterable[Sequence[int]]
) -> dict:
    """Exact sequence accuracy, length accuracy, and confusion details."""
    targets = [list(map(int, target)) for target in targets]
    predictions = [list(map(int, prediction)) for prediction in predictions]
    if len(targets) != len(predictions):
        raise ValueError("targets and predictions must have the same length")
    total = len(targets)
    exact = sum(target == prediction for target, prediction in zip(targets, predictions))
    length_correct = sum(len(target) == len(prediction) for target, prediction in zip(targets, predictions))
    digit_total = sum(len(target) for target in targets)
    digit_correct = sum(
        sum(1 for expected, actual in zip(target, prediction) if expected == actual)
        for target, prediction in zip(targets, predictions)
    )
    failures = [
        {
            "target": "".join(str(x) for x in target),
            "prediction": "".join(str(x) for x in prediction),
            "length_ok": len(target) == len(prediction),
        }
        for target, prediction in zip(targets, predictions)
        if target != prediction
    ][:100]
    return {
        "n_numbers": total,
        "exact_accuracy": exact / total if total else 0.0,
        "length_accuracy": length_correct / total if total else 0.0,
        "positional_digit_accuracy": digit_correct / digit_total if digit_total else 0.0,
        "failures_examples": failures,
    }


def format_number(labels: Sequence[int]) -> str:
    """ASCII representation used in tables and CSV files."""
    return "".join(str(int(label)) for label in labels)


def format_arabic_number(labels: Sequence[int]) -> str:
    return "".join(ARABIC_DIGITS[int(label)] for label in labels)
