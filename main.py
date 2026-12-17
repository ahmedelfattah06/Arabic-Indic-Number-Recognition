"""Single entry point for the Arabic-Indic recognition project.

Examples
--------
python main.py prepare-data
python main.py train --model custom_cnn
python main.py train --model resnet18
python main.py evaluate --model custom_cnn
python main.py compare
python main.py app
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def prepare_data(force: bool = False, offline: bool = False) -> None:
    """Run the complete preparation workflow (download + verify + split)."""
    from scripts.prepare_data import (
        command_download,
        command_prepare,
        command_verify,
    )
    from src.config import load_data_config

    config = load_data_config()
    if not offline:
        command_download(config, force=force)
        command_verify(config)
    metadata = command_prepare(config)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


def train(model: str, epochs: int | None, device: str | None) -> None:
    from src.config import load_training_config

    config = load_training_config()
    if model == "custom_cnn":
        from src.training.train_cnn import train_custom_cnn

        summary = train_custom_cnn(config, epochs_override=epochs, device_override=device)
    else:
        from src.training.train_resnet import train_resnet18

        summary = train_resnet18(
            config,
            stage1_epochs=None,
            stage2_epochs=epochs,
            device_override=device,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def evaluate(model: str, number_pages: int, device: str | None) -> None:
    from src.evaluation.evaluate import evaluate_model

    result = evaluate_model(model, device_override=device, number_pages=number_pages)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def compare() -> None:
    from src.evaluation.comparison import compare_models

    summary = compare_models()
    print(summary["table_markdown"])


def app() -> None:
    command = [sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "app" / "app.py")]
    raise SystemExit(subprocess.call(command))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare-data",
        help="Download/verify pinned MADBase, canonicalize, clean, and create splits.",
    )
    prepare_parser.add_argument(
        "--force", action="store_true", help="Force a fresh Hugging Face download."
    )
    prepare_parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip download/verify and rebuild from already materialized raw arrays.",
    )

    train_parser = subparsers.add_parser("train", help="Train a model.")
    train_parser.add_argument("--model", choices=["custom_cnn", "resnet18"], required=True)
    train_parser.add_argument("--epochs", type=int, default=None)
    train_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate on the locked test set.")
    evaluate_parser.add_argument("--model", choices=["custom_cnn", "resnet18"], required=True)
    evaluate_parser.add_argument("--number-pages", type=int, default=500)
    evaluate_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)

    subparsers.add_parser("compare", help="Build comparison tables and charts.")
    subparsers.add_parser("app", help="Launch the Streamlit application.")

    args = parser.parse_args()
    if args.command == "prepare-data":
        prepare_data(force=args.force, offline=args.offline)
    elif args.command == "train":
        train(args.model, args.epochs, args.device)
    elif args.command == "evaluate":
        evaluate(args.model, args.number_pages, args.device)
    elif args.command == "compare":
        compare()
    elif args.command == "app":
        app()


if __name__ == "__main__":
    main()
