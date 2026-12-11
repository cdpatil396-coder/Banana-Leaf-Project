"""Resume official Keras ImageNet weights in checksum-verified byte ranges."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time

import requests

WEIGHTS = {
    "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5": (
        "https://storage.googleapis.com/tensorflow/keras-applications/resnet/"
        "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5",
        "4d473c1dd8becc155b73f8504c6f6626",
    ),
    "efficientnetb0_notop.h5": (
        "https://storage.googleapis.com/keras-applications/efficientnetb0_notop.h5",
        "50bc09e76180e00e4465e1a485ddc09d",
    ),
}
CHUNK_SIZE = 512 * 1024


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str, url: str, expected_md5: str, target_dir: Path) -> None:
    target = target_dir / name
    partial = target.with_suffix(target.suffix + ".part")
    if target.exists() and md5(target) == expected_md5:
        print(f"Already verified: {name}", flush=True)
        return

    with requests.Session() as session:
        head = session.head(url, timeout=45)
        head.raise_for_status()
        total = int(head.headers["Content-Length"])
        target_dir.mkdir(parents=True, exist_ok=True)
        if partial.exists() and partial.stat().st_size > total:
            partial.unlink()
        downloaded = partial.stat().st_size if partial.exists() else 0
        started = time.monotonic()
        while downloaded < total:
            end = min(downloaded + CHUNK_SIZE - 1, total - 1)
            try:
                response = session.get(url, headers={"Range": f"bytes={downloaded}-{end}"},
                                       timeout=(30, 180))
                response.raise_for_status()
                content = response.content
                expected_len = end - downloaded + 1
                if response.status_code != 206:
                    if downloaded == 0 and response.status_code == 200 and len(content) == total:
                        partial.write_bytes(content)
                        downloaded = total
                        continue
                    raise RuntimeError(f"Range request returned HTTP {response.status_code}")
                expected_range = f"bytes {downloaded}-{end}/"
                if not response.headers.get("Content-Range", "").startswith(expected_range):
                    raise RuntimeError(f"Unexpected Content-Range: {response.headers.get('Content-Range')}")
                if len(content) != expected_len:
                    raise RuntimeError(f"Short chunk: received {len(content)} of {expected_len} bytes")
                with partial.open("ab") as file:
                    file.write(content)
                downloaded += len(content)
                if downloaded == total or downloaded % (5 * 1024 * 1024) < CHUNK_SIZE:
                    elapsed = max(time.monotonic() - started, 0.1)
                    print(f"{name}: {downloaded}/{total} bytes ({downloaded / elapsed / 1024:.1f} KiB/s)",
                          flush=True)
            except Exception as exc:
                print(f"Retrying {name} at {downloaded}/{total}: {exc}", flush=True)
                time.sleep(2)
        actual = md5(partial)
        if actual != expected_md5:
            raise RuntimeError(f"MD5 mismatch for {name}: {actual}")
        partial.replace(target)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    cache = Path.home() / ".keras" / "models"
    for filename, (source, checksum) in WEIGHTS.items():
        fetch(filename, source, checksum, cache)
