#!/usr/bin/env python3
"""Download the pinned private handoff assets; never start training or an API run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def member_target(root: Path, member: str) -> Path:
    name = PurePosixPath(member)
    require(bool(member) and not name.is_absolute() and ".." not in name.parts,
            "Archive member escapes its destination")
    require("\\" not in member and name.parts[0] == "legacy-layout",
            "Only the declared legacy-layout tree may be extracted")
    target = root.joinpath(*name.parts)
    require(target != root and target.resolve().is_relative_to(root),
            "Archive destination escapes output directory")
    current = root
    for part in name.parts:
        current = current / part
        require(not current.is_symlink(), "Existing symlink in extraction destination")
    return target


def verify_files(bundle: dict, output_dir: Path) -> int:
    root = output_dir.resolve()
    for row in bundle["files"]:
        target = member_target(root, row["member"])
        require(target.is_file() and target.stat().st_size == row["size_bytes"],
                "Missing/wrong-size extracted asset: " + row["member"])
        require(sha256(target) == row["sha256"], "Extracted asset hash differs: " + row["member"])
    return len(bundle["files"])


def extract_archive(archive: Path, bundle: dict, output_dir: Path) -> int:
    """Hash first, allowlisted regular files only, no overwrites or script execution."""
    require(archive.stat().st_size == bundle["size_bytes"], "Archive size differs")
    require(sha256(archive) == bundle["sha256"], "Archive SHA-256 differs")
    root = output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    expected = {row["member"]: row for row in bundle["files"]}
    require(len(expected) == len(bundle["files"]) and bool(expected), "Empty/duplicate asset list")
    seen = set()
    with tarfile.open(archive, mode="r|gz") as stream:
        for info in stream:
            require(info.name in expected and info.name not in seen,
                    "Unknown/duplicate archive member")
            require(info.isfile(), "Links, devices and directory members are not accepted")
            row = expected[info.name]
            require(info.size == row["size_bytes"], "Member size differs")
            target = member_target(root, info.name)
            seen.add(info.name)
            if target.exists():
                require(target.is_file() and target.stat().st_size == row["size_bytes"]
                        and sha256(target) == row["sha256"],
                        "Refusing to overwrite a different existing asset: " + info.name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Recheck after mkdir; do not follow an existing user-created alias.
            member_target(root, info.name)
            descriptor, temporary = tempfile.mkstemp(prefix=".handoff-", dir=target.parent)
            temporary_path = Path(temporary)
            try:
                source = stream.extractfile(info)
                require(source is not None, "Missing regular-file payload")
                with os.fdopen(descriptor, "wb") as destination, source:
                    shutil.copyfileobj(source, destination, length=4 * 1024 * 1024)
                    destination.flush()
                    os.fsync(destination.fileno())
                require(temporary_path.stat().st_size == row["size_bytes"]
                        and sha256(temporary_path) == row["sha256"], "Member SHA-256 differs")
                os.chmod(temporary_path, 0o644)
                # Unlike replace(), this cannot overwrite a concurrently created file.
                os.link(temporary_path, target)
            finally:
                temporary_path.unlink(missing_ok=True)
    require(seen == set(expected), "Archive does not contain the complete declared asset set")
    return verify_files(bundle, root)


def selected_bundles(manifest: dict, include_checkpoints: bool) -> list[dict]:
    require(manifest.get("schema") == "usersim_private_handoff_assets_v1", "Unknown asset manifest")
    bundles = [b for b in manifest["bundles"]
               if include_checkpoints or b["repo_type"] != "model"]
    require(bool(bundles), "No assets selected")
    for bundle in bundles:
        require(bundle["repo_type"] in ("dataset", "model"), "Unknown HF repository type")
        require(re.fullmatch(r"[0-9a-f]{40}", bundle["revision"]) is not None,
                "Assets must be pinned to a committed HF revision")
        require(re.fullmatch(r"[0-9a-f]{64}", bundle["sha256"]) is not None, "Invalid archive hash")
    return bundles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("training/ASSET_MANIFEST.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-checkpoints", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Check extracted files without network access")
    parser.add_argument("--download-only", action="store_true", help="Verify archives in the HF cache; do not extract")
    args = parser.parse_args()
    require(not (args.verify_only and args.download_only), "Choose one verification mode")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    bundles = selected_bundles(manifest, args.include_checkpoints)
    for bundle in bundles:
        if args.verify_only:
            count = verify_files(bundle, args.output_dir)
        else:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as error:
                raise SystemExit("Install huggingface_hub, then authenticate as an authorized HF user.") from error
            # Uses HF_TOKEN or the user's saved HF authentication; never prints it.
            archive = Path(hf_hub_download(repo_id=bundle["repo_id"], repo_type=bundle["repo_type"],
                                           filename=bundle["filename"], revision=bundle["revision"]))
            if args.download_only:
                require(archive.stat().st_size == bundle["size_bytes"]
                        and sha256(archive) == bundle["sha256"], "Downloaded archive differs")
                count = len(bundle["files"])
            else:
                count = extract_archive(archive, bundle, args.output_dir)
        print(json.dumps({"bundle": bundle["id"], "verified_files": count,
                          "revision": bundle["revision"], "status": "verified"}))
    print("No original server paths were modified. No training, GPU job, or paid API call was started.")


if __name__ == "__main__":
    main()
