"""Prepare the MADBase data pipeline from the official Hugging Face release.

Usage
-----
    python scripts/prepare_data.py download   # HF -> data/raw/hf_madbase
    python scripts/prepare_data.py verify     # HF vs legacy CSV provenance check
    python scripts/prepare_data.py prepare    # clean, dedupe, split, write arrays
    python scripts/prepare_data.py all        # download + verify + prepare
    python scripts/prepare_data.py status     # show materialized/processed state

The download step is the only network-dependent command. Cleaning, splitting,
training, and tests run offline from the materialized ``.npy`` arrays.

Nothing here trains a model, segments an image, or touches the Streamlit app.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_data_config, resolve_path  # noqa: E402
from src.data.hf_source import (  # noqa: E402
    HfSourceError,
    load_materialized_dataset,
    materialize_hf_dataset,
)
from src.data.madbase import verify_hf_against_csv  # noqa: E402
from src.data.split_dataset import prepare_madbase  # noqa: E402
from src.utils import save_json  # noqa: E402


def _paths(config: dict) -> tuple[Path, Path, Path, Path]:
    source = config["source"]
    return (
        resolve_path(source["raw_dir"]),
        resolve_path(source.get("download_dir", source["raw_dir"])),
        resolve_path(source["csv_mirror_dir"]),
        resolve_path(config["paths"]["reports_dir"]),
    )


def command_download(config: dict, force: bool = False) -> dict:
    raw_dir, download_dir, _, _ = _paths(config)
    dataset_cfg = config["dataset"]
    provenance = materialize_hf_dataset(
        raw_dir,
        hf_id=dataset_cfg["hf_id"],
        revision=dataset_cfg.get("hf_revision"),
        download_dir=download_dir,
        num_classes=int(dataset_cfg.get("num_classes", 10)),
        expected_counts={
            split: int(count)
            for split, count in dataset_cfg.get("expected_counts", {}).items()
        },
        force=force,
    )
    counts = {
        split: provenance["splits"][split]["statistics"]["num_samples"]
        for split in ("train", "test")
    }
    print(f"[download] materialized {counts} from {dataset_cfg['hf_id']} @ {dataset_cfg['hf_revision']}")
    return provenance


def command_verify(config: dict) -> dict:
    raw_dir, _, csv_dir, reports_dir = _paths(config)
    if not (raw_dir / "provenance.json").is_file():
        raise HfSourceError(
            f"No materialized dataset at {raw_dir}. Run `download` first."
        )
    if not csv_dir.is_dir():
        print(f"[verify] skipped: legacy CSV mirror not found at {csv_dir}")
        return {}
    report = verify_hf_against_csv(raw_dir, csv_dir)
    save_json(reports_dir / "tables" / "hf_source_verification.json", report)
    for split, item in report["splits"].items():
        print(
            f"[verify] {split}: HF={item['hf_rows']} CSV={item['csv_rows']} "
            f"pixel_matches={item['hf_pixel_matches_transposed_csv']} "
            f"label_agreements={item['label_agreement']} passed={item['passed']}"
        )
    print(f"[verify] passed={report['passed']}; report -> reports/tables/hf_source_verification.json")
    return report


def command_prepare(config: dict) -> dict:
    metadata = prepare_madbase(config)
    counts = metadata["audit"]["final_counts"]
    print(
        f"[prepare] train={counts['train']} validation={counts['validation']} "
        f"test={counts['test']} (total={counts['total']})"
    )
    print("[prepare] wrote data/processed/{train,validation,test}/{images,labels}.npy")
    print("[prepare] wrote data/processed/split_manifest.csv and dataset_metadata.json")
    return metadata


def command_status(config: dict) -> None:
    raw_dir, _, _, _ = _paths(config)
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    if (raw_dir / "provenance.json").is_file():
        dataset = load_materialized_dataset(raw_dir)
        for split, key in (("train", "official_train"), ("test", "official_test")):
            images, labels = dataset[key]
            print(f"[status] raw {split}: {len(images)} images {images.shape} labels {labels.shape}")
        print(f"[status] HF revision: {dataset['provenance']['dataset'].get('revision')}")
    else:
        print(f"[status] raw dataset missing: {raw_dir}")
    if (processed_dir / "dataset_metadata.json").is_file():
        metadata = json.loads(
            (processed_dir / "dataset_metadata.json").read_text(encoding="utf-8")
        )
        print(f"[status] processed counts: {metadata['audit']['final_counts']}")
    else:
        print(f"[status] processed dataset missing: {processed_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["download", "verify", "prepare", "all", "status"],
        help="pipeline step to run",
    )
    parser.add_argument(
        "--force", action="store_true", help="re-download/re-extract the HF dataset"
    )
    parser.add_argument("--config", default=None, help="path to data_config.yaml")
    args = parser.parse_args()

    config = load_data_config(args.config)
    if args.command == "download":
        command_download(config, force=args.force)
    elif args.command == "verify":
        report = command_verify(config)
        if report and not report.get("passed", False):
            return 1
    elif args.command == "prepare":
        command_prepare(config)
    elif args.command == "status":
        command_status(config)
    elif args.command == "all":
        command_download(config, force=args.force)
        command_verify(config)
        command_prepare(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
