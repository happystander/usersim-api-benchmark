#!/usr/bin/env python3
"""Restore and validate the pinned WMG handoff dataset and official models."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from tempfile import NamedTemporaryFile


DEFAULT_REPO = "happystander/wmg-qwen3-8b-handoff-20261207"
MANIFEST_NAME = "ASSET_MANIFEST.json"
MANIFEST_SCHEMA = "wmg8b_handoff_assets_v1"
DEFAULT_MANIFEST_SHA = "e523a886c030d5366b290ebefa0b05dc45697a9410f2c1706a2db2434a8883ef"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(root, name, *, follow_links=False):
    path = PurePosixPath(name)
    require(path.parts and not path.is_absolute() and ".." not in path.parts, f"Invalid asset path: {name}")
    full = root.joinpath(*path.parts)
    if not follow_links:
        require(full.resolve().is_relative_to(root), f"Asset target leaves its directory: {name}")
    return full


def file_sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def check_file(path, pin, size=None):
    require(path.is_file(), f"Missing artifact: {path}")
    require(size is None or path.stat().st_size == size, f"Wrong byte length: {path}")
    require(file_sha256(path) == pin, f"SHA256 mismatch: {path}")


def restore_file(archives, out, spec):
    source = safe_path(archives, spec["path"], follow_links=True)
    target = safe_path(out, spec["target"])
    check_file(source, spec["sha256"], spec["bytes"])
    if target.exists():
        check_file(target, spec["target_sha256"], spec["target_bytes"])
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    compression = spec["compression"]
    require(compression in ("none", "zstd"), f"Unknown compression: {compression}")
    with NamedTemporaryFile(prefix=f".{target.name}.", dir=target.parent, delete=False) as handle:
        draft = Path(handle.name)
        try:
            with source.open("rb") as stream:
                if compression == "zstd":
                    require(shutil.which("zstd"), "Install the zstd command to extract handoff files")
                    # HF snapshot entries are symlinks. Pass the verified bytes on stdin.
                    subprocess.run(["zstd", "-q", "-d", "-c"], stdin=stream, stdout=handle, check=True)
                else:
                    shutil.copyfileobj(stream, handle)
            handle.flush()
            check_file(draft, spec["target_sha256"], spec["target_bytes"])
            try:
                target.hardlink_to(draft)
            except FileExistsError:
                check_file(target, spec["target_sha256"], spec["target_bytes"])
        finally:
            draft.unlink(missing_ok=True)


def fetch_model(model, out):
    from huggingface_hub import snapshot_download

    destination = safe_path(out, model["target"])
    model_files = model["files_sha256"]
    files = {name: safe_path(destination, name) for name in model_files}
    missing = [name for name, path in files.items() if not path.is_file()]
    for name, path in files.items():
        if path.is_file():
            check_file(path, model_files[name])
    if missing:
        snapshot_download(repo_id=model["repo_id"], revision=model["revision"],
                          allow_patterns=missing, local_dir=destination)
        for name in missing:
            check_file(files[name], model_files[name])
    print(f"Model verified: {model['repo_id']} at {model['revision']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--revision", help="Immutable 40-character private HF dataset commit")
    source.add_argument("--archive-dir", type=Path, help="Use an already downloaded snapshot directory")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--manifest-sha", default=DEFAULT_MANIFEST_SHA,
                        help="Expected SHA256 of the pinned ASSET_MANIFEST.json")
    parser.add_argument("--out", type=Path, required=True, help="Root for verified extracted artifacts")
    parser.add_argument("--models", nargs="+", choices=("qwen3_8b", "decider_v8"), default=[],
                        help="Optionally download and verify the locked public model files")
    parser.add_argument("--skip-eval-labels", action="store_true", help="Exclude scorer-only labels on a training node")
    args = parser.parse_args()
    if args.archive_dir:
        manifest_path = args.archive_dir.resolve() / MANIFEST_NAME
    else:
        from huggingface_hub import hf_hub_download, snapshot_download

        require(re.fullmatch(r"[0-9a-f]{40}", args.revision), "Supply the full immutable HF dataset commit SHA")
        manifest_path = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", revision=args.revision,
                                             filename=MANIFEST_NAME))
    check_file(manifest_path, args.manifest_sha)
    manifest = json.loads(manifest_path.read_text())
    require(manifest["schema"] == MANIFEST_SCHEMA and manifest["private"] is True, "Unexpected handoff manifest")
    files = [item for item in manifest["files"]
             if not (args.skip_eval_labels and item["role"] == "eval_labels")]
    require(files and len({item["target"] for item in files}) == len(files), "Missing or duplicate asset targets")
    if args.archive_dir:
        archives = args.archive_dir.resolve()
    else:
        archives = Path(snapshot_download(repo_id=args.repo, repo_type="dataset", revision=args.revision,
                                          allow_patterns=[MANIFEST_NAME, *[item["path"] for item in files]])).resolve()
    out = args.out.resolve()
    require(archives != out, "Use separate directories for the immutable snapshot and restored files")
    for item in files:
        restore_file(archives, out, item)
        print(f"Verified: {item['target']}", flush=True)
    manifest_size = manifest_path.stat().st_size
    restore_file(archives, out, {"path": MANIFEST_NAME, "target": MANIFEST_NAME, "compression": "none",
                                 "sha256": args.manifest_sha, "target_sha256": args.manifest_sha,
                                 "bytes": manifest_size, "target_bytes": manifest_size})
    if args.models:
        for model_name in args.models:
            fetch_model(manifest["public_models"][model_name], out)
    print(json.dumps({"status": "PASS", "asset_files": len(files), "out": str(out),
                      "manifest_sha256": args.manifest_sha}, sort_keys=True))


if __name__ == "__main__":
    main()
