"""Parallel, resumable HTTP range downloader for large wheel files.

PyTorch's CDN throttles single connections heavily. This utility splits a wheel
into ranges and downloads them concurrently, then verifies the assembled size
and ZIP integrity before it is handed to pip.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

CHUNK_SIZE = 32 * 1024 * 1024


def _download_chunk(url: str, start: int, end: int, destination: Path, attempts: int = 8) -> int:
    expected = end - start + 1
    if destination.is_file() and destination.stat().st_size == expected:
        return expected
    for attempt in range(1, attempts + 1):
        try:
            headers = {"Range": f"bytes={start}-{end}"}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 180)) as response:
                if response.status_code != 206:
                    raise RuntimeError(f"Expected HTTP 206, got {response.status_code}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + ".tmp")
                written = 0
                with temporary.open("wb") as handle:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if block:
                            handle.write(block)
                            written += len(block)
                if written != expected:
                    raise RuntimeError(f"Short chunk: {written}/{expected} bytes")
                temporary.replace(destination)
                return written
        except Exception as exc:  # noqa: BLE001 - retry network failures
            if attempt == attempts:
                raise
            wait = min(2**attempt, 20)
            print(f"  chunk {start}-{end} attempt {attempt} failed ({exc}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def download(url: str, output: Path, workers: int = 12) -> Path:
    head = requests.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    output.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = output.parent / (output.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(start, min(start + CHUNK_SIZE - 1, total - 1)) for start in range(0, total, CHUNK_SIZE)]
    print(f"Downloading {total / 1024**3:.2f} GiB in {len(ranges)} chunks with {workers} workers")

    started = time.perf_counter()
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_download_chunk, url, start, end, parts_dir / f"{index:04d}.part"): (start, end, index)
            for index, (start, end) in enumerate(ranges)
        }
        for future in as_completed(futures):
            start, end, index = futures[future]
            completed += future.result()
            elapsed = max(time.perf_counter() - started, 1e-6)
            print(
                f"  chunk {index + 1:02d}/{len(ranges)} "
                f"({completed / 1024**2:.0f} MiB, {completed / elapsed / 1024**2:.2f} MiB/s)"
            )

    temporary = output.with_suffix(output.suffix + ".assembling")
    with temporary.open("wb") as destination:
        for index in range(len(ranges)):
            part = parts_dir / f"{index:04d}.part"
            with part.open("rb") as source:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
    temporary.replace(output)
    size = output.stat().st_size
    if size != total:
        raise RuntimeError(f"Assembled wheel has {size} bytes, expected {total}")
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"Corrupt ZIP member: {bad}")
    shutil.rmtree(parts_dir, ignore_errors=True)
    print(f"Verified {output} ({size / 1024**3:.2f} GiB)")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("output")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    download(args.url, Path(args.output), workers=args.workers)


if __name__ == "__main__":
    main()
