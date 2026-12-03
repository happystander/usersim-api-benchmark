#!/usr/bin/env python3
"""Restore pinned legacy paths without rewriting any sealed configuration.

Dry-run is the default.  Applying a plan requires both --apply and explicit
--allow-prefix values.  This tool neither downloads assets nor starts a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tempfile


class RestoreError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise RestoreError(code, message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> tuple[dict, dict]:
    payload = path.read_bytes()
    return json.loads(payload), {"path": str(path.absolute()), "sha256": hashlib.sha256(payload).hexdigest()}


def absolute_path(value: str) -> Path:
    require(isinstance(value, str) and "\\" not in value,
            "BLOCKED_INVALID_MANIFEST", "Invalid legacy path")
    path = PurePosixPath(value)
    require(path.is_absolute() and ".." not in path.parts and str(path) == value
            and len(path.parts) > 2, "BLOCKED_INVALID_MANIFEST",
            "Legacy paths must be normalized absolute file paths: " + value)
    return Path(value)


def no_symlink_ancestors(path: Path, *, include_file: bool = False) -> None:
    for current in ([path] if include_file else []) + list(path.parents):
        require(not current.is_symlink(), "BLOCKED_PATH_ALIAS_CONTAINMENT",
                "A regular legacy path cannot traverse a symlink: " + str(current))


def verify_file(path: Path, row: dict, code: str) -> None:
    require(path.is_file() and path.stat().st_size == row["size_bytes"],
            code, "Missing or wrong-size pinned file: " + str(path))
    require(sha256(path) == row["sha256"], code,
            "Pinned file SHA-256 differs: " + str(path))


def extracted_file(roots: list[Path], row: dict) -> Path:
    member = PurePosixPath(row["member"])
    require(not member.is_absolute() and ".." not in member.parts
            and "\\" not in str(member) and member.parts[0] == "legacy-layout",
            "BLOCKED_INVALID_MANIFEST", "Invalid extracted member")
    expected_member = "legacy-layout/" + row["source_absolute_path"].lstrip("/")
    require(str(member) == expected_member, "BLOCKED_INVALID_MANIFEST",
            "Member and original path disagree: " + str(member))
    candidates = []
    for root in roots:
        path = root.joinpath(*member.parts)
        if path.exists() or path.is_symlink():
            no_symlink_ancestors(path, include_file=True)
            verify_file(path, row, "BLOCKED_ASSET_HASH")
            candidates.append(path)
    require(bool(candidates), "BLOCKED_MISSING_ASSET",
            "Extract the declared member before restoring paths: " + str(member))
    return candidates[0]


def collect_entries(manifests: list[dict], roots: list[Path],
                    bundles: set[str] | None = None, base_model_dir: Path | None = None) -> list[dict]:
    entries: dict[Path, dict] = {}

    def add(row: dict, source: Path, kind: str = "asset") -> None:
        target = absolute_path(row["source_absolute_path"])
        require(type(row.get("size_bytes")) is int and row["size_bytes"] >= 0
                and re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", ""))) is not None,
                "BLOCKED_INVALID_MANIFEST", "Invalid file size/hash: " + str(target))
        verify_file(source, row, "BLOCKED_ASSET_HASH")
        entry = {**row, "target": target, "source": source, "kind": kind}
        if target in entries:
            previous = entries[target]
            require((row["size_bytes"], row["sha256"]) ==
                    (previous["size_bytes"], previous["sha256"]),
                    "BLOCKED_INVALID_MANIFEST", "Conflicting original path: " + str(target))
        else:
            entries[target] = entry

    seen_bundles = set()
    for manifest in manifests:
        require(isinstance(manifest.get("bundles"), list),
                "BLOCKED_INVALID_MANIFEST", "Manifest has no bundles file list")
        for bundle in manifest["bundles"]:
            if bundles is not None and bundle["id"] not in bundles:
                continue
            seen_bundles.add(bundle["id"])
            for row in bundle["files"]:
                # Validate metadata before trying an input file.
                absolute_path(row["source_absolute_path"])
                require(type(row.get("size_bytes")) is int and row["size_bytes"] >= 0
                        and re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", ""))) is not None,
                        "BLOCKED_INVALID_MANIFEST", "Invalid pinned asset metadata")
                add(row, extracted_file(roots, row))
        if base_model_dir is not None and manifest.get("base_model"):
            base = manifest["base_model"]
            destination = absolute_path(base["legacy_directory"])
            base_root = base_model_dir.absolute()
            no_symlink_ancestors(base_root, include_file=True)
            by_name = {}
            for item in base["files"]:
                name = PurePosixPath(item["path"])
                require(not name.is_absolute() and ".." not in name.parts and "\\" not in str(name),
                        "BLOCKED_INVALID_MANIFEST", "Invalid base-model relative file")
                row = {**item, "source_absolute_path": str(destination.joinpath(*name.parts))}
                source = base_root.joinpath(*name.parts)
                no_symlink_ancestors(source, include_file=True)
                add(row, source, "base_model")
                by_name[str(name)] = row
            alias = base.get("legacy_config_alias")
            if alias:
                require(alias.get("config_only") is True and alias["source_model_file"] == "config.json",
                        "BLOCKED_INVALID_MANIFEST", "Only the declared config-only alias is supported")
                row = {**by_name[alias["source_model_file"]],
                       "source_absolute_path": alias["path"]}
                require(row["sha256"] == alias["sha256"], "BLOCKED_INVALID_MANIFEST",
                        "Base-model config alias pin differs")
                add(row, base_root / alias["source_model_file"], "config_copy")
    require(bundles is None or bundles <= seen_bundles, "BLOCKED_INVALID_MANIFEST",
            "Unknown selected bundle: " + ", ".join(sorted((bundles or set()) - seen_bundles)))
    require(bool(entries), "BLOCKED_INVALID_MANIFEST", "No pinned files selected")
    return sorted(entries.values(), key=lambda row: str(row["target"]))


def collect_static_entries(manifest: dict, repo_root: Path) -> list[dict]:
    """Read only declared small Git configuration files, with their own pins."""
    require(manifest.get("schema") == "usersim_legacy_static_files_v1"
            and isinstance(manifest.get("files"), list) and bool(manifest["files"]),
            "BLOCKED_INVALID_MANIFEST", "Unknown or empty static-file manifest")
    root = repo_root.absolute()
    no_symlink_ancestors(root, include_file=True)
    entries = []
    for row in manifest["files"]:
        relative = PurePosixPath(row["repo_relative_path"])
        require(not relative.is_absolute() and ".." not in relative.parts
                and "\\" not in str(relative) and str(relative) not in ("", "."),
                "BLOCKED_INVALID_MANIFEST", "Static source escapes the Git repository")
        source = root.joinpath(*relative.parts)
        no_symlink_ancestors(source, include_file=True)
        target = absolute_path(row["source_absolute_path"])
        require(type(row.get("size_bytes")) is int and row["size_bytes"] >= 0
                and re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", ""))) is not None,
                "BLOCKED_INVALID_MANIFEST", "Invalid static-file metadata")
        verify_file(source, row, "BLOCKED_STATIC_FILE_HASH")
        entries.append({**row, "target": target, "source": source, "kind": "static_copy"})
    return entries


def merge_entries(*groups: list[dict]) -> list[dict]:
    by_target = {}
    for group in groups:
        for row in group:
            previous = by_target.get(row["target"])
            require(previous is None or (previous["size_bytes"], previous["sha256"]) ==
                    (row["size_bytes"], row["sha256"]),
                    "BLOCKED_INVALID_MANIFEST", "Conflicting pins across manifests: " + str(row["target"]))
            if previous is None:
                by_target[row["target"]] = row
    return sorted(by_target.values(), key=lambda row: str(row["target"]))


def strict_source_directories(entries: list[dict]) -> set[Path]:
    """The original _verify_source compares resolved files to a *literal* root.

    Therefore source_caches directories and all their ancestors must remain
    ordinary directories at their original absolute names, not symlink aliases.
    """
    roots: set[Path] = set()

    def walk(value):
        if isinstance(value, dict):
            caches = value.get("source_caches")
            if isinstance(caches, dict):
                for identity in caches.values():
                    if isinstance(identity, dict) and isinstance(identity.get("directory"), str):
                        roots.add(absolute_path(identity["directory"]))
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    for row in entries:
        if row["target"].name == "manifest.json":
            walk(json.loads(row["source"].read_text(encoding="utf-8")))
    return roots


def fully_declared_directory(directory: Path, source: Path, entries: list[dict]) -> bool:
    """Do not alias a partial cache or expose undeclared extraction contents."""
    expected = {row["target"].relative_to(directory): row for row in entries
                if row["target"].is_relative_to(directory)}
    if not expected or not source.is_dir() or source.is_symlink():
        return False
    found = set()
    for walk_root, dirs, files in os.walk(source, followlinks=False):
        current = Path(walk_root)
        if any((current / name).is_symlink() for name in dirs):
            return False
        for name in files:
            file = current / name
            rel = file.relative_to(source)
            if file.is_symlink() or not stat.S_ISREG(file.stat().st_mode) or rel not in expected:
                return False
            if file != expected[rel]["source"]:
                return False
            found.add(rel)
    if found != set(expected):
        return False
    # A declared seal may refer to members intentionally absent from a minimal
    # packet.  Such a directory is copied file by file, never called complete.
    for rel in found:
        if rel.name != "COMPLETE":
            continue
        try:
            seal = json.loads((source / rel).read_text(encoding="utf-8"))
        except (ValueError, UnicodeError):
            return False
        for member, expected_sha in seal.get("files_sha256", {}).items():
            name = PurePosixPath(member)
            if name.is_absolute() or ".." in name.parts:
                return False
            payload = rel.parent.joinpath(*name.parts)
            if payload not in expected or expected[payload]["sha256"] != expected_sha:
                return False
    return True


def allowed(path: Path, prefixes: list[Path]) -> bool:
    return any(path.is_relative_to(prefix) for prefix in prefixes)


def make_plan(entries: list[dict], prefixes: list[Path] | None = None,
              *, method: str = "auto") -> dict:
    prefixes = [absolute_path(str(path.absolute())) for path in (prefixes or [])]
    strict = strict_source_directories(entries)
    existing, missing = [], []
    for row in entries:
        path = row["target"]
        if any(path.is_relative_to(root) for root in strict):
            no_symlink_ancestors(path, include_file=True)
        if path.exists() or path.is_symlink():
            verify_file(path, row, "BLOCKED_EXISTING_PATH_CONFLICT")
            existing.append(row)
        else:
            no_symlink_ancestors(path)
            missing.append(row)
    # Only semantic cache/seal roots qualify as aliases.  Never alias broad
    # namespaces such as /data3/lyq or a partially shipped campaign directory.
    candidates: dict[Path, Path] = {}
    if method == "auto":
        for row in missing:
            target = row["target"]
            if target.name == "COMPLETE":
                candidates[target.parent] = row["source"].parent
            if row["kind"] == "base_model":
                # All model files share a pinned legacy_directory; find the
                # common directory from its declared config.json sibling.
                for config in entries:
                    if config["kind"] == "base_model" and config["target"].name == "config.json":
                        candidates[config["target"].parent] = config["source"].parent
        for target in list(candidates):
            if (target.exists() or target.is_symlink()
                    or any(target.is_relative_to(root) or root.is_relative_to(target) for root in strict)
                    or (prefixes and not allowed(target, prefixes))
                    or not fully_declared_directory(target, candidates[target], entries)):
                del candidates[target]
    actions = []
    covered = set()
    for target, source in sorted(candidates.items(), key=lambda pair: (len(pair[0].parts), str(pair[0]))):
        if any(target.is_relative_to(parent) for parent in covered):
            continue
        actions.append({"action": "directory_symlink", "target": str(target), "source": str(source)})
        covered.add(target)
    for row in missing:
        if not any(row["target"].is_relative_to(parent) for parent in covered):
            actions.append({"action": "regular_copy", "target": str(row["target"]),
                            "source": str(row["source"])})
    if prefixes:
        outside = [action["target"] for action in actions if not allowed(Path(action["target"]), prefixes)]
        require(not outside, "BLOCKED_PATH_SCOPE_REQUIRED",
                "Add explicit --allow-prefix for these missing paths: " + ", ".join(outside[:8]))
    return {"schema": "usersim_legacy_path_restore_plan_v1", "mode": "dry_run",
            "verified_input_files": len(entries), "existing_matching_files": len(existing),
            "missing_files": len(missing), "actions": actions,
            "strict_regular_directory_roots": [str(path) for path in sorted(strict)],
            "allow_prefixes": [str(path) for path in prefixes],
            "sealed_configuration_rewritten": False,
            "scientific_validator_run": False,
            "base_model_downloaded": False,
            "_entries": entries}


def ensure_parent(path: Path) -> None:
    no_symlink_ancestors(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    no_symlink_ancestors(path)


def copy_exclusive(source: Path, target: Path, row: dict) -> None:
    ensure_parent(target)
    if target.exists() or target.is_symlink():
        require(not target.is_symlink(), "BLOCKED_EXISTING_PATH_CONFLICT",
                "Refusing a concurrent target symlink: " + str(target))
        verify_file(target, row, "BLOCKED_EXISTING_PATH_CONFLICT")
        return
    descriptor, name = tempfile.mkstemp(prefix=".legacy-restore-", dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output, source.open("rb") as incoming:
            shutil.copyfileobj(incoming, output, length=4 * 1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        verify_file(temporary, row, "BLOCKED_ASSET_HASH")
        os.chmod(temporary, 0o644)
        # link publishes this newly copied inode without replacing any target.
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def apply_plan(plan: dict, *, require_no_actions: bool = False) -> dict:
    require(bool(plan["allow_prefixes"]), "BLOCKED_PATH_SCOPE_REQUIRED",
            "--apply also requires explicit --allow-prefix values")
    entries = plan["_entries"]
    for row in entries:
        no_symlink_ancestors(row["source"], include_file=True)
        verify_file(row["source"], row, "BLOCKED_ASSET_HASH")
    # Re-plan immediately before writes; do not apply a stale conflict check.
    refreshed = make_plan(entries, [Path(path) for path in plan["allow_prefixes"]],
                          method="copy" if all(a["action"] == "regular_copy" for a in plan["actions"]) else "auto")
    if require_no_actions:
        require(not plan["actions"] and not refreshed["actions"], "BLOCKED_MISSING_LEGACY_PATH",
                "Existing-path verification requires zero planned writes; restore paths separately first")
    rows = {str(row["target"]): row for row in entries}
    try:
        for action in refreshed["actions"]:
            target, source = Path(action["target"]), Path(action["source"])
            if action["action"] == "directory_symlink":
                require(fully_declared_directory(target, source, entries),
                        "BLOCKED_ASSET_HASH", "Directory source changed after planning")
                ensure_parent(target)
                # symlink() is exclusive: it does not overwrite a path.
                target.symlink_to(source, target_is_directory=True)
            else:
                row = rows[str(target)]
                verify_file(source, row, "BLOCKED_ASSET_HASH")
                copy_exclusive(source, target, row)
        for row in entries:
            verify_file(row["target"], row, "BLOCKED_RESTORED_PATH_HASH")
        result = {key: value for key, value in refreshed.items() if not key.startswith("_")}
        for key in ("manifest_inputs", "static_manifest_inputs", "bundle_ids", "source_roots", "repo_root"):
            if key in plan:
                result[key] = plan[key]
        result.update(mode="applied", status="PATHS_VERIFIED", verified_legacy_files=len(entries))
        return result
    except PermissionError as error:
        raise RestoreError("BLOCKED_PATH_RESTORE_PERMISSION",
                           "Cannot create the authorized legacy prefix; use an owner-writable original "
                           "path or ask its administrator to provide it. No sudo/bind mount was attempted. "
                           "Already completed exact copies may remain: " + str(error)) from error
    except FileExistsError as error:
        raise RestoreError("BLOCKED_EXISTING_PATH_CONFLICT",
                           "A target appeared while applying; no existing path was replaced: " + str(error)) from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="append", type=Path,
                        help="Repeat to add a controlled evaluation-transfer manifest")
    parser.add_argument("--assets-dir", action="append", type=Path, required=True,
                        help="Extracted root containing legacy-layout; may be repeated")
    parser.add_argument("--bundle", action="append", help="Select bundle IDs; default: every declared bundle")
    parser.add_argument("--base-model-dir", type=Path,
                        help="Already downloaded pinned v8 directory; never downloads model weights")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Git checkout containing the pinned small configuration files")
    static = parser.add_mutually_exclusive_group()
    static.add_argument("--static-manifest", action="append", type=Path,
                        help="Default: <repo-root>/training/LEGACY_STATIC_FILES.json; repeat if needed")
    static.add_argument("--no-static-files", action="store_true",
                        help="Restore only selected asset bundles, without the Git configuration closure")
    parser.add_argument("--allow-prefix", action="append", type=Path,
                        help="Original absolute directory authorized for creation; repeat as needed")
    parser.add_argument("--method", choices=("auto", "copy"), default="auto")
    parser.add_argument("--apply", action="store_true", help="Create the reviewed legacy aliases/copies")
    parser.add_argument("--require-no-actions", action="store_true",
                        help="With --apply, verify existing paths only; fail if any restoration write is needed")
    parser.add_argument("--report", type=Path,
                        help="Save the JSON report to a new file; refuses replacing an existing report")
    args = parser.parse_args()
    try:
        require(not args.require_no_actions or args.apply, "BLOCKED_INVALID_INPUT",
                "--require-no-actions requires --apply")
        paths = args.manifest or [Path("training/ASSET_MANIFEST.json")]
        loaded = [read_manifest(path) for path in paths]
        manifests = [item[0] for item in loaded]
        manifest_inputs = [item[1] for item in loaded]
        roots = [path.absolute() for path in args.assets_dir]
        for root in roots:
            no_symlink_ancestors(root, include_file=True)
        entries = collect_entries(manifests, roots, set(args.bundle) if args.bundle else None,
                                  args.base_model_dir)
        static_manifest_inputs = []
        if not args.no_static_files:
            static_paths = args.static_manifest or [args.repo_root / "training/LEGACY_STATIC_FILES.json"]
            for path in static_paths:
                static_manifest, identity = read_manifest(path)
                static_manifest_inputs.append(identity)
                entries = merge_entries(entries, collect_static_entries(static_manifest, args.repo_root))
        plan = make_plan(entries, args.allow_prefix, method=args.method)
        plan.update(manifest_inputs=manifest_inputs, static_manifest_inputs=static_manifest_inputs,
                    bundle_ids=sorted({bundle["id"] for manifest in manifests for bundle in manifest["bundles"]
                                       if not args.bundle or bundle["id"] in args.bundle}),
                    source_roots=[str(path) for path in roots], repo_root=str(args.repo_root.absolute()))
        require(args.report is None or not (args.report.exists() or args.report.is_symlink()),
                "BLOCKED_EXISTING_PATH_CONFLICT", "Refusing to replace an existing path report")
        result = apply_plan(plan, require_no_actions=args.require_no_actions) if args.apply else {
            key: value for key, value in plan.items() if not key.startswith("_")}
        if not args.apply:
            result["status"] = "DRY_RUN_NO_CHANGES"
        report_text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(report_text)
        print(report_text, end="")
        return 0
    except RestoreError as error:
        print(json.dumps({"status": error.code, "error": str(error),
                          "sealed_configuration_rewritten": False}, ensure_ascii=False), file=sys.stderr)
        return 2
    except PermissionError as error:
        print(json.dumps({"status": "BLOCKED_PATH_RESTORE_PERMISSION", "error": str(error)},
                         ensure_ascii=False), file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"status": "BLOCKED_INVALID_INPUT", "error": str(error)},
                         ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
