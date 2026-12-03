"""Offline safety regressions; real-cohort acceptance is a separate preflight run."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools/preflight_handoff.py"
SPEC = importlib.util.spec_from_file_location("tested_preflight_handoff", MODULE_PATH)
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")
    return path


class PreflightHandoffTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="synthetic-preflight-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.extracted = self.root / "extracted"
        self.extracted.mkdir()
        self.target = self.extracted / "legacy-layout/data3/project/tiny.fixture"
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"synthetic fixture\n")
        self.row = {"member": "legacy-layout/data3/project/tiny.fixture",
                    "source_absolute_path": "/data3/project/tiny.fixture",
                    "size_bytes": self.target.stat().st_size,
                    "sha256": preflight.file_sha(self.target)}
        self.manifest = write_json(self.root / "manifest.json", {
            "bundles": [{"id": "fixture", "files": [self.row]}]})

    def test_transfer_checks_each_extracted_file_and_rejects_corruption(self):
        result, bundles = preflight.verify_transfer([self.manifest], [self.extracted])
        self.assertEqual((result["status"], result["n_files"], len(bundles)), ("PASS", 1, 1))
        self.target.write_bytes(b"x" * self.row["size_bytes"])
        with self.assertRaisesRegex(preflight.PreflightError, "bytes differ"):
            preflight.verify_transfer([self.manifest], [self.extracted])

    def test_missing_extracted_copy_never_reads_original_absolute_source(self):
        self.target.unlink()
        original = self.root / "original.fixture"
        original.write_bytes(b"synthetic fixture\n")
        entry = {**self.row, "source_absolute_path": str(original),
                 "member": "legacy-layout/" + str(original).lstrip("/")}
        write_json(self.manifest, {"bundles": [{"id": "fixture", "files": [entry]}]})
        with self.assertRaises(preflight.PreflightError) as caught:
            preflight.verify_transfer([self.manifest], [self.extracted])
        self.assertEqual(caught.exception.code, "BLOCKED_MISSING_DATA")

    def test_bundle_selection_and_member_binding_fail_closed(self):
        with self.assertRaisesRegex(preflight.PreflightError, "unknown"):
            preflight.verify_transfer([self.manifest], [self.extracted], {"unknown"})
        row = {**self.row, "member": "legacy-layout/../outside"}
        write_json(self.manifest, {"bundles": [{"id": "fixture", "files": [row]}]})
        with self.assertRaises(preflight.PreflightError):
            preflight.verify_transfer([self.manifest], [self.extracted])

    def test_extracted_symlink_and_explicit_source_outside_roots_are_rejected(self):
        original = self.root / "original.fixture"
        self.target.replace(original)
        self.target.symlink_to(original)
        with self.assertRaises(preflight.PreflightError):
            preflight.verify_transfer([self.manifest], [self.extracted])
        with self.assertRaisesRegex(preflight.PreflightError, "outside"):
            preflight.asset_path(original, [self.extracted])

    def api_fixture(self):
        root = self.root / "api"
        write_json(root / "data/MANIFEST.json", {
            "files": {"inputs.jsonl": {"path": "data/inputs.jsonl"}},
            "chunks": {"inputs": [{"path": "data/chunks/part.jsonl.gz"}]}})
        (root / "data/inputs.jsonl").write_text("synthetic\n")
        (root / "data/chunks").mkdir()
        (root / "data/chunks/part.jsonl.gz").write_bytes(b"synthetic gzip placeholder")
        write_json(root / "audit/DATA_COMPLETE.json", {"synthetic": True})
        (root / "audit/per_row_bridge.jsonl").write_text("synthetic bridge\n")
        return root

    def test_canonical_audit_output_is_isolated_from_original_data(self):
        root = self.api_fixture()
        sentinel = root / "audit/INDEPENDENT_DATA_VERIFICATION.json"
        sentinel.write_bytes(b"original receipt must remain unchanged")
        before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        staging = preflight.canonical_stage(root, self.root / "new_stage")
        write_json(staging / "audit/INDEPENDENT_DATA_VERIFICATION.json", {"synthetic": "new receipt"})
        after = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual((staging / "data/inputs.jsonl").read_bytes(), b"synthetic\n")

    def test_canonical_stage_requires_all_chunks_and_never_overwrites(self):
        root = self.api_fixture()
        existing = self.root / "existing"
        existing.mkdir()
        with self.assertRaisesRegex(preflight.PreflightError, "new directory"):
            preflight.canonical_stage(root, existing)
        with self.assertRaisesRegex(preflight.PreflightError, "overlaps"):
            preflight.canonical_stage(root, root / "inside")
        (root / "data/chunks/part.jsonl.gz").unlink()
        destination = self.root / "missing_chunk_stage"
        with self.assertRaises(preflight.PreflightError) as caught:
            preflight.canonical_stage(root, destination)
        self.assertEqual(caught.exception.code, "BLOCKED_MISSING_DATA")
        self.assertFalse(destination.exists())

    def legacy_fixture(self):
        repo = self.root / "repo"
        source = repo / "training/config.json"
        write_json(source, {"synthetic": True})
        legacy = self.root / "legacy/config.json"
        legacy.parent.mkdir()
        legacy.write_bytes(source.read_bytes())
        static_row = {"repo_relative_path": "training/config.json", "source_absolute_path": str(legacy),
                      "size_bytes": source.stat().st_size, "sha256": preflight.file_sha(source)}
        static = write_json(repo / "training/LEGACY_STATIC_FILES.json", {"files": [static_row]})
        bundles = [{"id": key, "files": [{"source_absolute_path": str(self.target),
                     "size_bytes": self.row["size_bytes"], "sha256": self.row["sha256"]}]}
                   for key in sorted(preflight.REQUIRED_TRAINING_BUNDLES)]
        transfer = {"bundle_ids": sorted(preflight.REQUIRED_TRAINING_BUNDLES),
                    "manifest_inputs": [{"path": str(self.manifest), "sha256": preflight.file_sha(self.manifest)}]}
        proof = {"status": "PATHS_VERIFIED", "mode": "applied", "verified_input_files": 4,
                 "verified_legacy_files": 4, "bundle_ids": transfer["bundle_ids"],
                 "manifest_inputs": transfer["manifest_inputs"], "source_roots": [str(self.extracted)],
                 "static_manifest_inputs": [{"path": str(static), "sha256": preflight.file_sha(static)}]}
        path = write_json(self.root / "path_report.json", proof)
        return repo, legacy, bundles, transfer, proof, path

    def test_legacy_report_requires_real_apply_all_bundles_static_and_roots(self):
        repo, _, bundles, transfer, proof, path = self.legacy_fixture()
        with patch.object(preflight, "REPO", repo):
            result = preflight.verify_legacy_report(path, transfer, bundles, [self.extracted])
            self.assertEqual(result["fresh_static_legacy_files_verified"], 1)
            for change in ({"status": "DRY_RUN_NO_CHANGES"}, {"bundle_ids": ["checkpoints"]},
                           {"static_manifest_inputs": []}, {"source_roots": [str(self.root / "wrong")]},
                           {"manifest_inputs": [{"sha256": "stale"}]}):
                with self.subTest(change=change):
                    write_json(path, {**proof, **change})
                    with self.assertRaises(preflight.PreflightError) as caught:
                        preflight.verify_legacy_report(path, transfer, bundles, [self.extracted])
                    self.assertEqual(caught.exception.code, "BLOCKED_LEGACY_PATHS")

    def test_legacy_report_rechecks_current_bytes_instead_of_trusting_stale_receipt(self):
        repo, legacy, bundles, transfer, _, path = self.legacy_fixture()
        legacy.write_bytes(b"x" * legacy.stat().st_size)
        with patch.object(preflight, "REPO", repo), self.assertRaises(preflight.PreflightError) as caught:
            preflight.verify_legacy_report(path, transfer, bundles, [self.extracted])
        self.assertEqual(caught.exception.code, "BLOCKED_INTEGRITY")

    def test_checkpoint_uses_cfg_none_and_never_calls_a_training_or_model_entry(self):
        checkpoint = self.root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "COMPLETE").write_text("synthetic seal\n")
        digest = preflight.file_sha(checkpoint / "COMPLETE")
        verifier = SimpleNamespace(validate_checkpoint=lambda path, **kwargs: {
            "config": {"ablation": "no_rhfc"}, "checkpoint_sha256": digest,
            "progress": {"epoch": 1, "update": 2590}} if kwargs == {
                "config": None, "epoch": 1, "require_production": True} else self.fail("Wrong verifier call"))
        with patch.object(preflight, "frozen_module", return_value=verifier):
            result = preflight.verify_checkpoint(self.root, checkpoint)
        self.assertTrue(result["cfg_none_production_verifier_passed"])
        self.assertEqual(preflight.file_sha(checkpoint / "COMPLETE"), digest)

    def test_native_cache_uses_default_integrity_loader_and_requires_exact_count(self):
        cache_dir = self.root / "cache"
        manifest = write_json(cache_dir / "manifest.json", {"synthetic": True})
        calls = []

        class Cache:
            def __init__(self, directory, *, verify=True):
                calls.append((directory, verify))

            def __len__(self):
                return 3

        definition = {"rating": (preflight.file_sha(manifest), 3, "tiny_module", "Cache")}
        with patch.object(preflight, "OOD", definition), patch.object(
                preflight, "frozen_module", return_value=SimpleNamespace(Cache=Cache)):
            result = preflight.verify_ood(self.root, cache_dir, "rating")
            self.assertEqual(calls, [(cache_dir, True)])
            self.assertTrue(result["native_loader_and_payload_hashes_verified"])
            self.assertFalse(result["full_per_row_token_roundtrip_executed"])
            definition["rating"] = (preflight.file_sha(manifest), 4, "tiny_module", "Cache")
            with self.assertRaisesRegex(preflight.PreflightError, "count differs"):
                preflight.verify_ood(self.root, cache_dir, "rating")

    def invoke(self, extra):
        output = io.StringIO()
        with redirect_stdout(output), patch.dict(os.environ):
            code = preflight.main(["--manifest", str(self.manifest), "--assets-dir", str(self.extracted), *extra])
        return code, json.loads(output.getvalue())

    def test_partial_preflight_never_claims_full_handoff_or_complete_endpoint(self):
        code, result = self.invoke([])
        self.assertEqual(code, 0)
        self.assertEqual(result["data_validation"]["api"]["status"], "NOT_REQUESTED")
        self.assertFalse(result["full_handoff_preconditions_passed"])
        self.assertFalse(result["endpoint_complete"])
        self.assertEqual((result["API_calls"], result["GPU_used"], result["training_started"]), (False, False, False))

    def test_transfer_failure_blocks_loader_without_source_fallback(self):
        self.target.unlink()
        with patch.object(preflight, "verify_ood") as loader:
            code, result = self.invoke(["--rating-cache", str(self.root / "original")])
        self.assertEqual(code, 2)
        self.assertEqual(result["data_validation"]["rating"]["status"], "BLOCKED_TRANSFER")
        loader.assert_not_called()

    def test_checkpoint_without_bound_path_report_is_blocked_before_import(self):
        with patch.object(preflight, "verify_checkpoint") as verifier:
            code, result = self.invoke(["--checkpoint", str(self.target.parent)])
        self.assertEqual(code, 2)
        self.assertEqual(result["checkpoint"]["status"], "BLOCKED_LEGACY_PATHS")
        verifier.assert_not_called()


if __name__ == "__main__":
    unittest.main()
