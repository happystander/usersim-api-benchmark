#!/usr/bin/env python3
"""Build an audited code release and a separate licensed local data archive.

Only the exact relative paths in CODE_FILES can enter the GitHub-ready archive.
True inputs, labels, compressed data chunks and the per-row bridge are local only.
This tool never follows symlinks, reads credentials, calls a network, or uploads.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import stat
import sys
import tarfile
from pathlib import Path, PurePosixPath


# Explicit allowlist. New files are excluded unless reviewed and added here.
CODE_FILES = (
    ".gitignore", ".env.example", "README.md", "QUICKSTART.md", "LICENSE", "NOTICE",
    "DATA_SOURCES.md", "COMPARABILITY.md", "PREDICTION_SCHEMA.md", "pyproject.toml", "benchmark.py",
    "MANIFEST.json", "EXPECTED_HASHES.json",
    "configs/chat_completions.example.json", "configs/mock.example.json",
    "configs/responses.example.json",
    "examples/synthetic_inputs.jsonl", "examples/synthetic_labels.jsonl",
    "src/usersim_eval/__init__.py", "src/usersim_eval/__main__.py",
    "src/usersim_eval/io.py", "src/usersim_eval/parsing.py",
    "src/usersim_eval/prompting.py", "src/usersim_eval/run_api.py",
    "src/usersim_eval/score.py", "tests/test_api.py", "tests/test_score.py", "tests/test_api_review.py", "tests/test_release.py",
    "tools/build_data.py", "tools/make_release.py", "audit/verify_data.py",
    "references/README.md", "references/decider_references.json",
    "references/domain_metrics.csv", "references/task_metrics.csv",
    "audit/FAIRNESS.md", "audit/ORIGINAL_SPLIT_ISOLATION.json",
    "audit/PRIOR_API_BRIDGE.json", "audit/reference_verification.json",
    "audit/scorer_sealed_reference_reproduction.json", "audit/sources_manifest.json",
    "audit/class_distribution.csv", "audit/INDEPENDENT_DATA_VERIFICATION.json",
    "audit/data_audit.json", "audit/DATA_COMPLETE.json", "audit/TEMPORAL_VERIFICATION.json",
    "audit/portable_full_cohort_reproduction.json",
    "data/MANIFEST.json", "data/EXPECTED_HASHES.json", "data/task_specs.json",
)
REQUIRED_CODE_FILES = (
    "README.md", "DATA_SOURCES.md", "COMPARABILITY.md", "pyproject.toml",
    "src/usersim_eval/run_api.py", "src/usersim_eval/score.py",
    "tools/build_data.py", "tools/make_release.py",
    "examples/synthetic_inputs.jsonl", "examples/synthetic_labels.jsonl",
    "references/decider_references.json", "data/MANIFEST.json",
    "data/EXPECTED_HASHES.json", "data/task_specs.json",
)
LOCAL_ONLY_FILES = ("data/inputs.jsonl", "data/labels.jsonl", "audit/per_row_bridge.jsonl")
CHUNK_PATH = re.compile(r"data/chunks/(?:inputs|labels)/part-[0-9]{5}\.jsonl\.gz\Z")
IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                ".venv", "venv", "outputs", "test_outputs", "dist", "build"}
SENSITIVE_NAME = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:\..*)?|\.ssh|credentials?(?:\..*)?|secrets?(?:\..*)?|"
    r".*(?:api[_-]?key|private[_-]?key).*)$|\.(?:pem|key|p12|pfx|keystore)$")
SECRET_PATTERNS = (
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{30,})\b")),
    ("api_key_token", re.compile(r"\bsk-[A-Za-z0-9][A-Za-z0-9_-]{18,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("literal_bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{24,}")),
    ("literal_credential_assignment", re.compile(
        r'''(?i)["']?(?:api[_-]?key|password|passwd|client[_-]?secret|access[_-]?token)["']?\s*[:=]\s*["'][A-Za-z0-9._~+/-]{16,}["']''')),
    ("credential_in_url", re.compile(r"https?://[^\s/:@\"']+:[^\s/@\"']+@")),
    ("private_host_address", re.compile(r"\b10\.249\.[0-9]{1,3}\.[0-9]{1,3}\b")),
    # Relative portable paths are fine. Local machine source paths are not.
    ("local_absolute_source_path", re.compile(r"/(?:data[0-9]+|home|mnt)/[^\s\"'`<>]+")),
)
ARCHIVE_PREFIX = "usersim_api_benchmark"


class ReleaseError(Exception):
    pass


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_bytes(obj: object) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def discover(root: Path) -> tuple[dict[str, Path], list[str]]:
    files: dict[str, Path] = {}
    ignored: list[str] = []
    for current, dirs, names in os.walk(root, topdown=True, followlinks=False):
        parent = Path(current)
        for name in list(dirs):
            p = parent / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                raise ReleaseError("symlink_rejected: " + rel)
            if name in IGNORED_DIRS:
                dirs.remove(name)
                ignored.append(rel + "/")
        for name in names:
            p = parent / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                raise ReleaseError("symlink_rejected: " + rel)
            mode = p.lstat().st_mode
            if not stat.S_ISREG(mode):
                raise ReleaseError("non_regular_file_rejected: " + rel)
            if name.endswith((".pyc", ".pyo", ".swp", ".tmp")):
                ignored.append(rel)
                continue
            if SENSITIVE_NAME.search(rel) and rel != ".env.example":
                raise ReleaseError("unapproved_sensitive_filename: " + rel)
            files[rel] = p
    return files, ignored


def validate_synthetic(root: Path) -> None:
    """Do not trust a .jsonl file merely because its filename says synthetic."""
    inputs_path = root / "examples/synthetic_inputs.jsonl"
    labels_path = root / "examples/synthetic_labels.jsonl"
    if inputs_path.stat().st_size > 64 << 10 or labels_path.stat().st_size > 64 << 10:
        raise ReleaseError("oversized_synthetic_fixture: examples/")
    rows = [json.loads(s) for s in inputs_path.read_text().splitlines() if s.strip()]
    labels = [json.loads(s) for s in labels_path.read_text().splitlines() if s.strip()]
    if not rows or len(rows) > 100 or len(labels) != len(rows):
        raise ReleaseError("invalid_synthetic_fixture_size: examples/")
    ids = set()
    for row in rows:
        uid = row.get("row_uid", "")
        domain = row.get("domain", "")
        if not isinstance(uid, str) or not uid.lower().startswith(("synthetic", "toy")):
            raise ReleaseError("non_synthetic_uid: examples/synthetic_inputs.jsonl")
        if not isinstance(domain, str) or not domain.lower().startswith(("synthetic", "toy")):
            raise ReleaseError("non_synthetic_domain: examples/synthetic_inputs.jsonl")
        target = row.get("target_item", {})
        history = row.get("history_lines", [])
        if len(history) > 10:
            raise ReleaseError("oversized_synthetic_history: examples/synthetic_inputs.jsonl")
        items = [target] + [json.loads(line) for line in history]
        for item in items:
            item_id = str(item.get("item_id", ""))
            title = str(item.get("title", "")).lower()
            if not item_id.lower().startswith(("synthetic", "toy")) or not any(
                    word in title for word in ("fictional", "synthetic", "toy")):
                raise ReleaseError("unapproved_synthetic_item: examples/synthetic_inputs.jsonl")
        ids.add(uid)
    if len(ids) != len(rows) or ids != {r.get("row_uid") for r in labels}:
        raise ReleaseError("synthetic_uid_coverage_mismatch: examples/")


def validate_empty_env_example(root: Path) -> None:
    path = root / ".env.example"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#"):
            continue
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*\s*=\s*(?:\"\"|'')?", clean):
            raise ReleaseError("env_example_must_have_only_empty_values: .env.example")


def scan_code(files: dict[str, Path]) -> dict:
    findings = []
    for rel, path in sorted(files.items()):
        if path.stat().st_size > 8 << 20:
            findings.append({"kind": "oversized_non_data_file", "path": rel})
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeError:
            findings.append({"kind": "non_text_file", "path": rel})
            continue
        for kind, pattern in SECRET_PATTERNS:
            if pattern.search(content):
                findings.append({"kind": kind, "path": rel})
        if rel.endswith(".json"):
            try:
                json.loads(content)
            except (ValueError, TypeError):
                findings.append({"kind": "invalid_json", "path": rel})
    if findings:
        # Deliberately never print matched values, substrings, or line contents.
        raise ReleaseError(json.dumps({"status": "REJECTED", "findings": findings},
                                      ensure_ascii=False, sort_keys=True))
    return {"status": "PASS", "n_files": len(files),
            "scope": "GitHub-ready allowlisted text only; true histories are not scanned",
            "pattern_categories": [name for name, _ in SECRET_PATTERNS],
            "matches": []}


def validate_data_members(files: dict[str, Path], root: Path) -> list[str]:
    local = list(LOCAL_ONLY_FILES)
    for rel in local:
        if rel not in files:
            raise ReleaseError("required_local_data_missing: " + rel)
    code_set = set(CODE_FILES)
    for rel in files:
        if rel.startswith("data/") and rel not in code_set and rel not in LOCAL_ONLY_FILES:
            if CHUNK_PATH.fullmatch(rel):
                local.append(rel)
            else:
                raise ReleaseError("unknown_data_member_rejected: " + rel)
    manifest = json.loads((root / "data/MANIFEST.json").read_text())
    for item in manifest.get("files", {}).values():
        rel = item["path"]
        if rel not in local or rel not in files:
            raise ReleaseError("manifest_data_not_selected: " + str(rel))
        if files[rel].stat().st_size != item["bytes"] or digest_file(files[rel]) != item["sha256"]:
            raise ReleaseError("manifest_data_hash_mismatch: " + rel)
    for category in manifest.get("chunks", {}).values():
        for item in category:
            rel = item["path"]
            if not CHUNK_PATH.fullmatch(rel) or rel not in local:
                raise ReleaseError("manifest_chunk_not_selected: " + str(rel))
            if files[rel].stat().st_size != item["bytes"] or digest_file(files[rel]) != item["sha256"]:
                raise ReleaseError("manifest_chunk_hash_mismatch: " + rel)
    return sorted(set(local))


def member_info(path: Path) -> dict:
    st = path.stat()
    return {"bytes": st.st_size, "sha256": digest_file(path),
            "mode": "0755" if st.st_mode & stat.S_IXUSR else "0644"}


def add_bytes(tar: tarfile.TarFile, name: str, content: bytes, mode: int = 0o644) -> None:
    info = tarfile.TarInfo(ARCHIVE_PREFIX + "/" + name)
    info.size = len(content)
    info.mtime, info.uid, info.gid, info.mode = 0, 0, 0, mode
    info.uname = info.gname = ""
    tar.addfile(info, io.BytesIO(content))


def build_archive(dest: Path, selected: dict[str, Path], members: dict, manifest: dict,
                  marker: tuple[str, bytes] | None = None) -> dict:
    manifest_bytes = canonical_bytes(manifest)
    temp = dest.with_name(dest.name + ".tmp")
    for path in (dest, temp, dest.with_name(dest.name + ".RELEASE_MANIFEST.json"),
                 dest.with_name(dest.name + ".sha256")):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ReleaseError("unsafe_output_path_rejected: " + path.name)
    if temp.exists():
        temp.unlink()
    try:
        with temp.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as gz:
                with tarfile.open(fileobj=gz, mode="w|") as tar:
                    for rel, p in sorted(selected.items()):
                        before = p.stat()
                        with p.open("rb") as handle:
                            info = tarfile.TarInfo(ARCHIVE_PREFIX + "/" + rel)
                            info.size, info.mtime, info.uid, info.gid = before.st_size, 0, 0, 0
                            info.mode = int(members[rel]["mode"], 8)
                            info.uname = info.gname = ""
                            tar.addfile(info, handle)
                        after = p.stat()
                        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                            raise ReleaseError("source_changed_while_packaging: " + rel)
                    if marker is not None:
                        add_bytes(tar, marker[0], marker[1])
                    add_bytes(tar, "RELEASE_MANIFEST.json", manifest_bytes)
        # Audit archived bytes themselves; catches changes after hashing and path mistakes.
        expected = {rel: members[rel] for rel in selected}
        expected["RELEASE_MANIFEST.json"] = {"bytes": len(manifest_bytes),
                                               "sha256": hashlib.sha256(manifest_bytes).hexdigest()}
        if marker is not None:
            expected[marker[0]] = {"bytes": len(marker[1]), "sha256": hashlib.sha256(marker[1]).hexdigest()}
        seen = set()
        with tarfile.open(temp, "r:gz") as tar:
            for item in tar:
                prefix = ARCHIVE_PREFIX + "/"
                if not item.isfile() or not item.name.startswith(prefix):
                    raise ReleaseError("unexpected_archive_member_type")
                rel = item.name[len(prefix):]
                if rel in seen or rel not in expected or ".." in PurePosixPath(rel).parts:
                    raise ReleaseError("unexpected_archive_member: " + rel)
                seen.add(rel)
                h = hashlib.sha256()
                handle = tar.extractfile(item)
                assert handle is not None
                for b in iter(lambda: handle.read(8 << 20), b""):
                    h.update(b)
                if item.size != expected[rel]["bytes"] or h.hexdigest() != expected[rel]["sha256"]:
                    raise ReleaseError("archived_member_hash_mismatch: " + rel)
        if seen != expected.keys():
            raise ReleaseError("archive_member_coverage_mismatch")
        temp.replace(dest)
        sidecar = dest.with_name(dest.name + ".RELEASE_MANIFEST.json")
        sidecar.write_bytes(manifest_bytes)
        checksum = digest_file(dest)
        dest.with_name(dest.name + ".sha256").write_text(checksum + "  " + dest.name + "\n")
        return {"filename": dest.name, "bytes": dest.stat().st_size, "sha256": checksum,
                "release_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "archived_members_verified": len(expected)}
    finally:
        if temp.exists():
            temp.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("../usersim_api_benchmark_release"))
    parser.add_argument("--check-only", "--check", action="store_true", help="validate selection, hashes and code scan without writing archives")
    args = parser.parse_args()
    root = args.root.absolute()
    if root.is_symlink() or not root.is_dir():
        raise ReleaseError("root_must_be_real_directory")
    root = root.resolve()
    out = args.out.absolute()
    if out.is_symlink():
        raise ReleaseError("output_directory_must_not_be_symlink")
    out = out.resolve()
    if out == root or root in out.parents:
        raise ReleaseError("output_directory_must_be_outside_package_root")
    files, ignored = discover(root)
    for rel in REQUIRED_CODE_FILES:
        if rel not in files:
            raise ReleaseError("required_code_file_missing: " + rel)
    code = {rel: files[rel] for rel in CODE_FILES if rel in files}
    validate_synthetic(root)
    validate_empty_env_example(root)
    scan = scan_code(code)
    local_paths = validate_data_members(files, root)
    local = dict(code)
    local.update({rel: files[rel] for rel in local_paths})
    metadata = {rel: member_info(p) for rel, p in local.items()}
    summary = {"schema": "usersim_release_build_v1", "status": "PASS", "secret_scan": scan,
               "github_ready_files": sorted(code), "local_only_files": local_paths,
               "excluded_paths": sorted(set(files)-set(local)), "ignored_paths": sorted(ignored),
               "true_dataset_rows_in_github_archive": False,
               "network_used": False, "credentials_read": False}
    if args.check_only:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    if (out / "RELEASE_SUMMARY.json").is_symlink():
        raise ReleaseError("unsafe_output_path_rejected: RELEASE_SUMMARY.json")
    common = {"schema": "usersim_release_manifest_v1", "archive_prefix": ARCHIVE_PREFIX,
              "hash": "sha256", "files": None,
              "manifest_self_reference": "RELEASE_MANIFEST.json is excluded from its own members; its SHA is in archive sidecar and RELEASE_SUMMARY.json",
              "source_artifacts_not_modified": True}
    code_manifest = {**common, "distribution": "GITHUB_CODE_ONLY", "true_dataset_rows": False,
                     "files": {rel: metadata[rel] for rel in sorted(code)}, "secret_scan": scan}
    marker_text = ("LICENSED_LOCAL_ONLY\n\nThis archive contains the licensed fixed six-domain test data and per-row audit bridge.\n"
                   "Keep it local under the applicable upstream dataset terms. Do not upload it to GitHub,\n"
                   "including private repositories, or redistribute it as a public download.\n"
                   "See DATA_SOURCES.md for MIND/Tenrec restrictions and all upstream sources.\n").encode()
    local_manifest = {**common, "distribution": "LICENSED_LOCAL_ONLY", "true_dataset_rows": True,
                      "files": {rel: metadata[rel] for rel in sorted(local)},
                      "additional_generated_members": {"LICENSED_LOCAL_ONLY.txt": {
                          "bytes": len(marker_text), "sha256": hashlib.sha256(marker_text).hexdigest()}},
                      "github_upload_permitted": False, "code_secret_scan": scan,
                      "true_histories_scanned_for_secret_patterns": False}
    summary["archives"] = [
        build_archive(out / "usersim_api_benchmark.github-ready.tar.gz", code,
                      metadata, code_manifest),
        build_archive(out / "usersim_api_benchmark.LICENSED_LOCAL_ONLY.tar.gz", local,
                      metadata, local_manifest, ("LICENSED_LOCAL_ONLY.txt", marker_text)),
    ]
    (out / "RELEASE_SUMMARY.json").write_bytes(canonical_bytes(summary))
    print(json.dumps({"status": "PASS", "archives": summary["archives"],
                      "github_ready_files": len(code), "local_only_files": len(local_paths),
                      "secret_scan": "PASS", "true_histories_secret_scanned": False},
                     ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Error text contains only paths/categories from this script, never data rows.
        if isinstance(exc, ReleaseError):
            print(str(exc), file=sys.stderr)
        else:
            print("release_build_failed: " + type(exc).__name__, file=sys.stderr)
        raise SystemExit(2)
