#!/usr/bin/env python3
"""Fetch pinned enriched metadata and the official MovieLens-32M archive."""
import hashlib
import json
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw/MovieLens32MEnriched"
REVISION = "406eb855e6dfc7ffa822f0195be43e34aa533671"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, path):
    if path.exists():
        print(f"Already present: {path.name} ({path.stat().st_size} bytes)", flush=True)
        return
    partial = path.with_suffix(path.suffix + ".partial")
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        expected = response.headers.get("Content-Length")
        size = 0
        reported = 0
        with partial.open("wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                handle.write(chunk)
                size += len(chunk)
                if size - reported >= 32 * 1024 * 1024:
                    print(f"{path.name}: {size / 2**20:.1f} MiB", flush=True)
                    reported = size
        if expected and not response.headers.get("Content-Encoding"):
            assert size == int(expected), (size, expected)
    partial.replace(path)
    print(f"Downloaded {path.name}: {size} bytes", flush=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    hf = f"https://huggingface.co/datasets/krishnakamath/movielens-32m-movies-enriched/resolve/{REVISION}"
    sources = [
        (f"{hf}/data/train-00000-of-00001.parquet", "movies_enriched.parquet"),
        (f"{hf}/README.md", "enriched_README.md"),
        ("https://files.grouplens.org/datasets/movielens/ml-32m.zip", "ml-32m.zip"),
    ]
    entries = []
    for url, name in sources:
        path = DEST / name
        fetch(url, path)
        entries.append({"path": str(path.relative_to(ROOT)), "url": url,
                        "bytes": path.stat().st_size, "sha256": digest(path)})
    with zipfile.ZipFile(DEST / "ml-32m.zip") as archive:
        bad = archive.testzip()
        assert bad is None, bad
        for member in archive.infolist():
            target = (DEST / member.filename).resolve()
            assert target.is_relative_to(DEST.resolve()), member.filename
        archive.extractall(DEST)
    expected = {
        "ratings.csv": "cf12b74f9ad4b94a011f079e26d4270a",
        "movies.csv": "0df90835c19151f9d819d0822e190797",
        "links.csv": "8f033867bcb4e6be8792b21468b4fa6e",
        "tags.csv": "963bf4fa4de6b8901868fddd3eb54567",
    }
    for name, md5 in expected.items():
        path = DEST / "ml-32m" / name
        actual = digest(path, "md5")
        assert actual == md5, (name, actual, md5)
        entries.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                        "sha256": digest(path), "md5": actual, "official_md5_match": True})
        print(f"Verified official checksum: {name}", flush=True)
    manifest = {"created_unix": time.time(), "enriched_revision": REVISION,
                "sources": entries, "complete": True}
    (DEST / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (DEST / "COMPLETE").write_text("complete\n")
    print("SOURCE DOWNLOAD COMPLETE", flush=True)


if __name__ == "__main__":
    main()
