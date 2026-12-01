"""Build the fair model-comparison table, charts, and Markdown summary."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from ..config import resolve_path
from ..utils import load_json

MODEL_LABELS = {"custom_cnn": "Custom CNN", "resnet18": "ResNet18"}


def _fmt(value: float | None, suffix: str = "", digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}{suffix}"


def build_rows(results: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    specs = [
        ("Digit accuracy", lambda r: r["test"]["accuracy"] * 100, "%"),
        ("Macro F1", lambda r: r["test"]["macro_f1"] * 100, "%"),
        ("Full-number accuracy (pipeline)", lambda r: r["number_level"]["pipeline"]["exact_accuracy"] * 100, "%"),
        ("Full-number accuracy (oracle grouping)", lambda r: r["number_level"]["oracle"]["exact_accuracy"] * 100, "%"),
        ("Number length accuracy", lambda r: r["number_level"]["pipeline"]["length_accuracy"] * 100, "%"),
        ("Locked-test loss", lambda r: r["test"].get("loss"), "loss"),
        ("Training time", lambda r: r.get("training_seconds"), "s"),
        ("Checkpoint size", lambda r: r["checkpoint_size_bytes"] / 1024**2, " MB"),
        ("Single-digit inference", lambda r: r["single_digit_latency"]["mean_ms"], " ms"),
        ("Full-number inference", lambda r: r["number_level"]["pipeline"]["mean_inference_ms"], " ms"),
        ("Parameters", lambda r: r["parameters"], ""),
        ("Model input size", lambda r: r.get("input_size"), " px"),
        ("Real-image digit accuracy (direct)", lambda r: r.get("_real_direct", {}).get("accuracy", 0) * 100, "%"),
        ("Real-image digit accuracy (pipeline)", lambda r: r.get("_real_pipeline", {}).get("accuracy", 0) * 100, "%"),
    ]
    for label, getter, suffix in specs:
        row = {"Metric": label}
        for model, result in results.items():
            value = getter(result)
            if label == "Parameters" and value is not None:
                row[MODEL_LABELS[model]] = f"{int(value):,}"
            elif label == "Training time" and value is not None:
                row[MODEL_LABELS[model]] = f"{value / 60:.1f} min"
            elif suffix == " ms":
                row[MODEL_LABELS[model]] = _fmt(value, " ms", 2)
            elif suffix == "loss":
                row[MODEL_LABELS[model]] = _fmt(value, "", 4)
            elif suffix == " px":
                row[MODEL_LABELS[model]] = f"{int(value)} px" if value is not None else "—"
            else:
                row[MODEL_LABELS[model]] = _fmt(value, suffix)
        rows.append(row)
    return rows


def _markdown(rows: list[dict[str, str]]) -> str:
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row.get(header, "") for header in headers) + " |")
    return "\n".join(lines)


def _plot(results: dict[str, dict[str, Any]], path: Path) -> None:
    models = list(results)
    labels = [MODEL_LABELS[model] for model in models]
    digit = [results[model]["test"]["accuracy"] * 100 for model in models]
    full = [
        results[model]["number_level"]["pipeline"]["exact_accuracy"] * 100
        for model in models
    ]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    width = 0.35
    x = range(len(models))
    axes[0].bar([i - width / 2 for i in x], digit, width, label="Digit", color="#0f766e")
    axes[0].bar([i + width / 2 for i in x], full, width, label="Full number", color="#f59e0b")
    axes[0].set_xticks(list(x), labels)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    latencies = [results[model]["single_digit_latency"]["mean_ms"] for model in models]
    axes[1].bar(labels, latencies, color=["#0f766e", "#f59e0b"][: len(models)])
    axes[1].set_ylabel("Milliseconds / digit")
    axes[1].set_title("Single-digit latency")
    axes[1].grid(axis="y", alpha=0.25)

    sizes = [results[model]["checkpoint_size_bytes"] / 1024**2 for model in models]
    axes[2].bar(labels, sizes, color=["#0f766e", "#f59e0b"][: len(models)])
    axes[2].set_ylabel("MiB")
    axes[2].set_title("Checkpoint size")
    axes[2].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def compare_models(
    custom: str | Path = "reports/tables/custom_cnn_evaluation.json",
    resnet: str | Path = "reports/tables/resnet18_evaluation.json",
    output_dir: str | Path = "reports",
) -> dict[str, Any]:
    results = {
        "custom_cnn": load_json(resolve_path(custom)),
        "resnet18": load_json(resolve_path(resnet)),
    }
    tables_dir = resolve_path(output_dir) / "tables"
    for model, result in results.items():
        direct = tables_dir / f"{model}_real_eval.json"
        pipeline_file = tables_dir / f"{model}_real_pipeline_eval.json"
        result["_real_direct"] = load_json(direct) if direct.is_file() else {}
        result["_real_pipeline"] = load_json(pipeline_file) if pipeline_file.is_file() else {}
    rows = build_rows(results)
    output_dir = resolve_path(output_dir)
    tables = output_dir / "tables"
    figures = output_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(tables / "model_comparison.csv", index=False, encoding="utf-8")
    markdown = _markdown(rows)
    (tables / "model_comparison.md").write_text(markdown + "\n", encoding="utf-8")
    _plot(results, figures / "model_comparison.png")

    best_digit = max(results, key=lambda name: results[name]["test"]["accuracy"])
    best_full = max(
        results, key=lambda name: results[name]["number_level"]["pipeline"]["exact_accuracy"]
    )
    summary = {
        "table_markdown": markdown,
        "best_digit_accuracy": best_digit,
        "best_full_number_accuracy": best_full,
        "rows": rows,
        "note": (
            "Real-image accuracy comes from an independent 9,350-image handwritten "
            "Arabic-Indic collection (not MADBase, never used for training). The "
            "number-level benchmark is assembled from locked test digits and is "
            "therefore a derived sequence test, not a second handwriting dataset."
        ),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()
    print(compare_models(output_dir=args.output_dir)["table_markdown"])


if __name__ == "__main__":
    main()
