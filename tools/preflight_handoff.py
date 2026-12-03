#!/usr/bin/env python3
"""CPU-only checks of explicitly supplied handoff assets, never an evaluation run.

No asset path defaults to the original server. A checkpoint check additionally
requires a successful, input-bound restore_legacy_paths report because the
unchanged scientific verifier intentionally reads sealed absolute provenance.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
OOD = {
    "rating": ("80817a949031ed7c416e365190d8810fe5667fd6045fbd2b3a4a6e88ff0563e8", 16495,
               "evaluate_decider_rating_ood", "RatingCache"),
    "usersim": ("1f92b3186a391e36edc56918a12a606e761136fb0140b0404037e9fe07e9a88a", 15200,
                "usersim_ood4_common", "UserSimCache"),
}
API_MANIFEST_SHA256 = "43a336425cf822dc4915811a4682caeabea98cbc7dfe79c1aeca5e1e4c85a50a"
REQUIRED_TRAINING_BUNDLES = {"train_native", "native_sft_reference", "checkpoints"}


class PreflightError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(condition, code, message):
    if not condition:
        raise PreflightError(code, message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, entry):
    require(path.is_file(), "BLOCKED_MISSING_DATA", "Missing declared asset: " + str(path))
    require(path.stat().st_size == entry["size_bytes"] and file_sha(path) == entry["sha256"],
            "BLOCKED_INTEGRITY", "Declared asset bytes differ: " + str(path))


def extracted_path(roots, member):
    name = PurePosixPath(member)
    require(not name.is_absolute() and ".." not in name.parts and "\\" not in member
            and len(name.parts) > 1 and name.parts[0] == "legacy-layout",
            "BLOCKED_INVALID_INPUT", "Unsafe declared archive member")
    for root in roots:
        path = root.joinpath(*name.parts)
        require(path.resolve().is_relative_to(root), "BLOCKED_INVALID_INPUT", "Asset path escapes extraction root")
        current = path
        while current != root:
            require(not current.is_symlink(), "BLOCKED_INVALID_INPUT", "Symlink in extracted asset path: " + str(current))
            current = current.parent
        if path.is_file():
            return path
    raise PreflightError("BLOCKED_MISSING_DATA", "No explicit extraction root contains: " + member)


def asset_path(path, roots):
    """Reject accidental use of an original-host source outside the extraction."""
    resolved = Path(path).resolve()
    require(any(resolved.is_relative_to(root) for root in roots), "BLOCKED_INVALID_INPUT",
            "Requested asset is outside all explicit --assets-dir roots: " + str(path))
    require(resolved.exists(), "BLOCKED_MISSING_DATA", "Missing requested asset: " + str(path))
    return resolved


def verify_transfer(manifest_paths, roots, selected=None):
    bundles, seen_ids, inputs = [], set(), []
    for path in manifest_paths:
        content = read(path)
        inputs.append({"path": str(path.resolve()), "sha256": file_sha(path)})
        for bundle in content["bundles"]:
            identity = bundle["id"]
            if selected and identity not in selected:
                continue
            require(identity not in seen_ids, "BLOCKED_INVALID_INPUT", "Duplicate bundle ID: " + identity)
            seen_ids.add(identity)
            require(bool(bundle["files"]), "BLOCKED_INVALID_INPUT", "Empty declared bundle: " + identity)
            for entry in bundle["files"]:
                expected = "legacy-layout/" + entry["source_absolute_path"].lstrip("/")
                require(entry["member"] == expected, "BLOCKED_INVALID_INPUT", "Member/original-path binding differs")
                verify_file(extracted_path(roots, entry["member"]), entry)
            bundles.append(bundle)
    require(bool(bundles) and (not selected or seen_ids == set(selected)),
            "BLOCKED_INVALID_INPUT", "No bundles selected, or unknown --bundle ID")
    return {"status": "PASS", "n_bundles": len(bundles),
            "n_files": sum(len(b["files"]) for b in bundles), "bundle_ids": sorted(seen_ids),
            "manifest_inputs": inputs, "source_roots": [str(root) for root in roots]}, bundles


def frozen_module(project, name):
    require((project / "scripts" / (name + ".py")).is_file(), "BLOCKED_MISSING_CODE",
            "Missing frozen verifier: " + name)
    for child in ("scripts", "src", "vendor/decider"):
        sys.path.insert(0, str(project / child))
    module = importlib.import_module(name)
    require(Path(module.__file__).resolve().is_relative_to(project), "BLOCKED_INVALID_INPUT",
            "A verifier from another project was already imported")
    return module


def verify_ood(project, directory, kind):
    pin, count, module_name, class_name = OOD[kind]
    require(file_sha(directory / "manifest.json") == pin, "BLOCKED_INTEGRITY", "Historical OOD cohort pin differs")
    cache = getattr(frozen_module(project, module_name), class_name)(directory)
    try:
        require(len(cache) == count, "BLOCKED_INTEGRITY", "Historical OOD question count differs")
        # Native loaders verify all payload hashes, shapes and ragged offsets.
        # Full per-row token hashing remains part of the subsequent evaluator.
        return {"status": "PASS", "path": str(directory), "n_questions": len(cache),
                "manifest_sha256": pin, "native_loader_and_payload_hashes_verified": True,
                "full_per_row_token_roundtrip_executed": False}
    finally:
        if hasattr(cache, "handle"):
            cache.handle.close()


def canonical_stage(api_root, stage):
    required = [api_root / "data/MANIFEST.json", api_root / "audit/DATA_COMPLETE.json",
                api_root / "audit/per_row_bridge.jsonl"]
    for path in required:
        require(path.is_file(), "BLOCKED_MISSING_DATA", "Missing canonical audit asset: " + str(path))
    manifest = read(required[0])
    for entry in list(manifest["files"].values()) + [row for rows in manifest["chunks"].values() for row in rows]:
        path = (api_root / entry["path"]).resolve()
        require(path.is_relative_to(api_root) and path.is_file(), "BLOCKED_MISSING_DATA",
                "Missing/escaping canonical audit member: " + entry["path"])
    require(stage is not None, "BLOCKED_INVALID_INPUT", "--api-root requires a new --canonical-stage-dir")
    stage = Path(stage).absolute()
    resolved = stage.resolve()
    require(not resolved.is_relative_to(api_root) and not api_root.is_relative_to(resolved),
            "BLOCKED_INVALID_INPUT", "Canonical audit staging overlaps original assets")
    require(not stage.exists() and not stage.is_symlink(), "BLOCKED_INVALID_INPUT", "Audit staging must be a new directory")
    stage.mkdir(parents=True, exist_ok=False)
    (stage / "audit").mkdir()
    (stage / "data").symlink_to(api_root / "data", target_is_directory=True)
    for name in ("DATA_COMPLETE.json", "per_row_bridge.jsonl"):
        (stage / "audit" / name).symlink_to(api_root / "audit" / name)
    return stage


def verify_api(api_root, stage):
    require(file_sha(api_root / "data/MANIFEST.json") == API_MANIFEST_SHA256,
            "BLOCKED_INTEGRITY", "Historical API cohort manifest differs")
    expected = read(REPO / "data/EXPECTED_HASHES.json")
    for kind in ("inputs", "labels"):
        require(file_sha(api_root / "data" / (kind + ".jsonl")) == expected[kind],
                "BLOCKED_INTEGRITY", "Historical API " + kind + " bytes differ")
    sys.path.insert(0, str(REPO / "src"))
    from usersim_eval.run_api import validate_inputs
    summary, _ = validate_inputs(api_root / "data/inputs.jsonl")
    require(summary["n"] == 27695, "BLOCKED_INTEGRITY", "Incomplete historical API cohort")
    staging = canonical_stage(api_root, stage)
    result = subprocess.run([sys.executable, str(REPO / "audit/verify_data.py"), "--root", str(staging)],
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, text=True, capture_output=True)
    require(result.returncode == 0, "BLOCKED_CANONICAL_AUDIT", "Canonical CPU audit failed: " + result.stderr[-3000:])
    proof = read(staging / "audit/INDEPENDENT_DATA_VERIFICATION.json")
    require(proof.get("status") == "PASS" and proof.get("n_questions") == 27695
            and proof.get("native_token_roundtrip_receipts") == 27695,
            "BLOCKED_CANONICAL_AUDIT", "Canonical receipt is incomplete")
    return {"status": "PASS", "path": str(api_root), "n_questions": summary["n"],
            "domain_counts": summary["domains"], "inputs_sha256": summary["inputs_sha256"],
            "canonical_audit": proof, "canonical_audit_output": str(staging / "audit/INDEPENDENT_DATA_VERIFICATION.json")}


def verify_legacy_report(report_path, transfer, bundles, roots):
    require(report_path is not None, "BLOCKED_LEGACY_PATHS",
            "Checkpoint verification needs explicit --legacy-path-report from restore_legacy_paths --apply")
    proof = read(report_path)
    require(proof.get("status") == "PATHS_VERIFIED" and proof.get("mode") == "applied"
            and proof.get("verified_input_files", 0) > 0
            and proof.get("verified_legacy_files") == proof["verified_input_files"],
            "BLOCKED_LEGACY_PATHS", "A dry run or incomplete path report cannot authorize absolute-path verification")
    require(REQUIRED_TRAINING_BUNDLES <= set(proof.get("bundle_ids", []))
            and REQUIRED_TRAINING_BUNDLES <= set(transfer["bundle_ids"]),
            "BLOCKED_LEGACY_PATHS", "Path and transfer reports must cover all training/reference/checkpoint bundles")
    supplied = {row["sha256"] for row in transfer["manifest_inputs"]}
    require(bool(proof.get("manifest_inputs"))
            and all(row["sha256"] in supplied for row in proof["manifest_inputs"]),
            "BLOCKED_LEGACY_PATHS", "Restore report is bound to another asset manifest")
    reported_roots = {str(Path(path).resolve()) for path in proof.get("source_roots", [])}
    require(bool(reported_roots) and reported_roots <= {str(root) for root in roots},
            "BLOCKED_LEGACY_PATHS", "Restore report is not bound to the explicit extraction roots")
    static = REPO / "training/LEGACY_STATIC_FILES.json"
    require(static.is_file() and any(row.get("sha256") == file_sha(static)
                                    for row in proof.get("static_manifest_inputs", [])),
            "BLOCKED_LEGACY_PATHS", "Restore report lacks the current LEGACY_STATIC_FILES closure")
    checked = 0
    for bundle in bundles:
        if bundle["id"] in REQUIRED_TRAINING_BUNDLES:
            for row in bundle["files"]:
                verify_file(Path(row["source_absolute_path"]), row)
                checked += 1
    static_count = 0
    for row in read(static)["files"]:
        source = (REPO / row["repo_relative_path"]).resolve()
        require(source.is_relative_to(REPO), "BLOCKED_LEGACY_PATHS", "Static source escapes the code repository")
        verify_file(source, row)
        verify_file(Path(row["source_absolute_path"]), row)
        static_count += 1
    return {"status": "PASS", "restore_report": str(Path(report_path).resolve()),
            "restore_report_sha256": file_sha(report_path), "fresh_legacy_bundle_files_verified": checked,
            "fresh_static_legacy_files_verified": static_count, "static_manifest_sha256": file_sha(static),
            "path_scope": "This host only; not independent proof of another receiver's filesystem"}


def verify_checkpoint(project, checkpoint):
    before = file_sha(checkpoint / "COMPLETE")
    trainer = frozen_module(project, "train_decider_component_ablation")
    proof = trainer.validate_checkpoint(checkpoint, config=None, epoch=1, require_production=True)
    require(proof["config"]["ablation"] == "no_rhfc", "BLOCKED_INTEGRITY", "Expected no_rhfc epoch1 checkpoint")
    require(before == file_sha(checkpoint / "COMPLETE") == proof["checkpoint_sha256"],
            "BLOCKED_INTEGRITY", "Checkpoint seal changed during read-only validation")
    return {"status": "PASS", "checkpoint": str(checkpoint), "checkpoint_sha256": before,
            "epoch": proof["progress"]["epoch"], "update": proof["progress"]["update"],
            "cfg_none_production_verifier_passed": True, "configuration_or_seal_rewritten": False}


def attempt(function, *args):
    try:
        return function(*args)
    except PreflightError as error:
        return {"status": error.code, "error": str(error)}
    except (ImportError, ModuleNotFoundError) as error:
        return {"status": "BLOCKED_ENVIRONMENT", "error": str(error)}
    except FileNotFoundError as error:
        return {"status": "BLOCKED_MISSING_DATA", "error": str(error)}
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        return {"status": "BLOCKED_VALIDATION", "error": str(error)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--assets-dir", type=Path, action="append", required=True,
                        help="Explicit extracted root containing legacy-layout; repeat as needed")
    parser.add_argument("--bundle", action="append", help="Check only these bundle IDs; default all declared bundles")
    parser.add_argument("--project-root", type=Path, default=REPO / "training/project")
    parser.add_argument("--rating-cache", type=Path)
    parser.add_argument("--usersim-cache", type=Path)
    parser.add_argument("--api-root", type=Path)
    parser.add_argument("--canonical-stage-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--legacy-path-report", type=Path)
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    roots = [path.resolve() for path in args.assets_dir]
    state = {"schema": "usersim_handoff_preflight_v1", "GPU_used": False, "API_calls": False,
             "training_started": False, "endpoint_complete": False,
             "scope": "Data and provenance preconditions only; does not certify any 14/14 evaluation endpoint",
             "transfer": None, "data_validation": {}, "legacy_path_validation": {"status": "NOT_REQUESTED"},
             "checkpoint": {"status": "NOT_REQUESTED"}}
    try:
        state["transfer"], bundles = verify_transfer(args.manifest, roots, set(args.bundle) if args.bundle else None)
    except (PreflightError, ValueError, OSError, KeyError, TypeError) as error:
        state["transfer"] = {"status": getattr(error, "code", "BLOCKED_TRANSFER"), "error": str(error)}
        bundles = []
    for kind, path in (("rating", args.rating_cache), ("usersim", args.usersim_cache), ("api", args.api_root)):
        if path is None:
            result = {"status": "NOT_REQUESTED"}
        elif state["transfer"]["status"] != "PASS":
            result = {"status": "BLOCKED_TRANSFER", "error": "No fallback to original-server assets was attempted"}
        else:
            def check_data():
                explicit = asset_path(path, roots)
                return verify_api(explicit, args.canonical_stage_dir) if kind == "api" else verify_ood(args.project_root.resolve(), explicit, kind)
            result = attempt(check_data)
        state["data_validation"][kind] = result
    if args.checkpoint:
        if state["transfer"]["status"] == "PASS":
            state["legacy_path_validation"] = attempt(verify_legacy_report, args.legacy_path_report, state["transfer"], bundles, roots)
            if state["legacy_path_validation"]["status"] == "PASS":
                state["checkpoint"] = attempt(lambda: verify_checkpoint(args.project_root.resolve(), asset_path(args.checkpoint, roots)))
            else:
                state["checkpoint"] = {"status": "BLOCKED_LEGACY_PATHS"}
        else:
            state["legacy_path_validation"] = state["checkpoint"] = {"status": "BLOCKED_TRANSFER"}
    checks = [state["transfer"], *state["data_validation"].values(), state["legacy_path_validation"], state["checkpoint"]]
    blocked = any(item["status"].startswith("BLOCKED") for item in checks)
    state["full_handoff_preconditions_passed"] = all(item["status"] == "PASS" for item in checks)
    state["status"] = "BLOCKED_HANDOFF_PRECONDITIONS" if blocked else "PREFLIGHT_PASSED_FOR_REQUESTED_CHECKS"
    print(json.dumps(state, ensure_ascii=False, indent=2))
    return 2 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
