"""Download original BananaLSD images into labeled folders."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

DATASET_ID = "9tb7k297ff"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
# Original-image folder IDs in the published BananaLSD dataset.
ORIGINAL_FOLDERS = {
    "2f782abe-4cce-463b-80b1-e0ef359488ab": "sigatoka",
    "87d14638-ce4a-4b25-be8e-c6d993c09238": "pestalotiopsis",
    "74dcf511-d0dc-47a3-8b06-59734003843c": "cordana",
    "336f946e-178e-4d37-8051-c368486849d3": "healthy",
}


def download_one(record: dict, out_dir: Path) -> tuple[str, bool]:
    label = ORIGINAL_FOLDERS[record["folder_id"]]
    target = out_dir / label / record["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = record["content_details"]["sha256_hash"]
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return label, False
    for attempt in range(4):
        try:
            response = requests.get(record["content_details"]["download_url"], timeout=90)
            response.raise_for_status()
            data = response.content
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {target.name}")
            target.write_bytes(data)
            return label, True
        except Exception:
            if attempt == 3:
                raise
    return label, False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/banana"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    response = requests.get(API, timeout=90)
    response.raise_for_status()
    metadata = response.json()
    records = [item for item in metadata["files"] if item["folder_id"] in ORIGINAL_FOLDERS]
    if len(records) != 937:
        raise SystemExit(f"Expected 937 original BananaLSD images, received {len(records)}")
    counts = {name: 0 for name in ORIGINAL_FOLDERS.values()}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(download_one, item, args.output) for item in records]
        for completed, future in enumerate(as_completed(futures), 1):
            label, _ = future.result()
            counts[label] += 1
            if completed % 50 == 0 or completed == len(futures):
                print(f"Downloaded/verified {completed}/{len(futures)}", flush=True)
    (args.output / "dataset_info.json").write_text(json.dumps({
        "dataset": metadata["name"],
        "doi": metadata["doi"]["id"],
        "license": metadata["data_licence"]["short_name"],
        "source": f"https://data.mendeley.com/datasets/{DATASET_ID}/1",
        "used_images": counts,
        "notes": "Original images only; augmented copies excluded from all partitions.",
    }, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
