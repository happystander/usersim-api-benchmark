"""Offline original-path restoration checks; all writes stay in TemporaryDirectory."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "restore_legacy_paths.py"
SPEC = importlib.util.spec_from_file_location("tested_restore_legacy_paths", MODULE_PATH)
restore = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(restore)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True) + "\n").encode()


class LegacyPathRestorationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="synthetic-legacy-restoration-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.assets = self.root / "assets"
        self.original = self.root / "original"
        self.rows = []

    def asset(self, relative, payload):
        target = self.original / relative
        member = "legacy-layout/" + str(target).lstrip("/")
        source = self.assets / member
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(payload)
        row = {"source_absolute_path": str(target), "member": member,
               "size_bytes": len(payload), "sha256": digest(payload)}
        self.rows.append(row)
        return target, source

    def sealed_cache(self, relative="cache", extra_payload=None):
        payloads = {"manifest.json": encoded({"schema": "synthetic_sealed_cache_v1"}),
                    "epoch1/indices.bin": b"synthetic\x00index"}
        if extra_payload:
            payloads.update(extra_payload)
        seal = {"status": "PASS", "files_sha256": {key: digest(value) for key, value in payloads.items()}}
        for name, payload in payloads.items():
            self.asset(relative + "/" + name, payload)
        self.asset(relative + "/COMPLETE", encoded(seal))
        return self.original / relative

    def manifest(self, bundle_id="synthetic"):
        return {"bundles": [{"id": bundle_id, "files": self.rows}]}

    def entries(self, manifest=None, roots=None):
        return restore.collect_entries([manifest or self.manifest()], roots or [self.assets])

    def test_default_plan_reads_every_hash_and_changes_nothing(self):
        target = self.sealed_cache()
        before = {str(path): path.read_bytes() for path in self.assets.rglob("*") if path.is_file()}
        plan = restore.make_plan(self.entries())
        self.assertEqual(plan["mode"], "dry_run")
        self.assertEqual(plan["verified_input_files"], 3)
        self.assertEqual(plan["actions"][0]["action"], "directory_symlink")
        self.assertFalse(self.original.exists())
        self.assertFalse(target.exists())
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.assets.rglob("*") if path.is_file()})

    def test_directory_alias_preserves_resolved_seal_containment_and_bytes(self):
        target = self.sealed_cache()
        plan = restore.make_plan(self.entries(), [self.original])
        result = restore.apply_plan(plan)
        self.assertEqual(result["status"], "PATHS_VERIFIED")
        self.assertTrue(target.is_symlink())
        seal = json.loads((target / "COMPLETE").read_text())
        for name, expected in seal["files_sha256"].items():
            file = (target / name).resolve()
            self.assertTrue(file.is_relative_to(target.resolve()))
            self.assertEqual(restore.sha256(file), expected)
        again = restore.make_plan(self.entries(), [self.original])
        self.assertEqual(again["actions"], [])
        self.assertEqual(restore.apply_plan(again)["existing_matching_files"], 3)

    def test_nested_no_rhfc_root_alias_is_allowed_but_source_caches_are_copied(self):
        source_root = self.original / "sources" / "train"
        self.sealed_cache("sources/train")
        cache = self.sealed_cache("no_rhfc", {"manifest.json": encoded({
            "source_caches": {"domain": {"directory": str(source_root)}}})})
        plan = restore.make_plan(self.entries(), [self.original])
        self.assertIn(str(source_root), plan["strict_regular_directory_roots"])
        self.assertEqual([row["target"] for row in plan["actions"] if row["action"] == "directory_symlink"],
                         [str(cache)])
        restore.apply_plan(plan)
        self.assertFalse(source_root.is_symlink())
        self.assertTrue(cache.is_symlink())
        for path in source_root.rglob("*"):
            self.assertFalse(path.is_symlink())
        # Mirror the original strict _verify_source comparison: literal root.
        self.assertTrue((source_root / "epoch1/indices.bin").resolve().is_relative_to(source_root))

    def test_source_cache_existing_ancestor_alias_is_explicitly_blocked(self):
        source_root = self.original / "sources" / "train"
        self.sealed_cache("sources/train")
        self.sealed_cache("no_rhfc", {"manifest.json": encoded({
            "source_caches": {"domain": {"directory": str(source_root)}}})})
        self.original.mkdir()
        (self.original / "sources").symlink_to(
            self.assets / "legacy-layout" / str(self.original / "sources").lstrip("/"),
            target_is_directory=True)
        with self.assertRaises(restore.RestoreError) as context:
            restore.make_plan(self.entries(), [self.original])
        self.assertEqual(context.exception.code, "BLOCKED_PATH_ALIAS_CONTAINMENT")

    def test_apply_requires_explicit_original_prefix(self):
        self.asset("item.txt", b"synthetic")
        with self.assertRaises(restore.RestoreError) as context:
            restore.apply_plan(restore.make_plan(self.entries()))
        self.assertEqual(context.exception.code, "BLOCKED_PATH_SCOPE_REQUIRED")
        self.assertFalse(self.original.exists())

    def test_prefix_scope_cannot_restore_unrelated_paths(self):
        self.asset("one/item.txt", b"synthetic")
        self.asset("two/item.txt", b"synthetic")
        with self.assertRaisesRegex(restore.RestoreError, "allow-prefix"):
            restore.make_plan(self.entries(), [self.original / "one"])
        self.assertFalse(self.original.exists())

    def test_regular_copies_preserve_existing_identical_inode_and_mtime(self):
        target, _ = self.asset("keep/config.json", b'{"sealed":true}\n')
        target.parent.mkdir(parents=True)
        target.write_bytes(b'{"sealed":true}\n')
        other, _ = self.asset("keep/second.txt", b"synthetic")
        before = target.stat()
        result = restore.apply_plan(restore.make_plan(self.entries(), [self.original], method="copy"))
        after = target.stat()
        self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))
        self.assertEqual(result["existing_matching_files"], 1)
        self.assertEqual(other.read_bytes(), b"synthetic")
        self.assertFalse(other.is_symlink())
        self.assertEqual(list(self.original.rglob(".legacy-restore-*")), [])

    def test_different_existing_file_blocks_entire_plan_before_any_writes(self):
        target, _ = self.asset("one/changed.txt", b"new")
        untouched, _ = self.asset("two/unwritten.txt", b"synthetic")
        target.parent.mkdir(parents=True)
        target.write_bytes(b"old")
        before = target.stat()
        with self.assertRaises(restore.RestoreError) as context:
            restore.make_plan(self.entries(), [self.original])
        self.assertEqual(context.exception.code, "BLOCKED_EXISTING_PATH_CONFLICT")
        self.assertEqual(target.read_bytes(), b"old")
        self.assertEqual((before.st_ino, before.st_mtime_ns), (target.stat().st_ino, target.stat().st_mtime_ns))
        self.assertFalse(untouched.exists())

    def test_missing_or_corrupted_input_is_not_repaired_by_existing_legacy_file(self):
        target, source = self.asset("item.txt", b"synthetic")
        target.parent.mkdir(parents=True)
        target.write_bytes(b"synthetic")
        source.write_bytes(b"corrupted")
        with self.assertRaises(restore.RestoreError) as context:
            self.entries()
        self.assertEqual(context.exception.code, "BLOCKED_ASSET_HASH")
        source.unlink()
        with self.assertRaises(restore.RestoreError) as context:
            self.entries()
        self.assertEqual(context.exception.code, "BLOCKED_MISSING_ASSET")

    def test_partial_seal_and_undeclared_extraction_contents_disable_alias(self):
        for kind in ("partial_seal", "undeclared"):
            with self.subTest(kind=kind):
                self.rows = []
                target = self.sealed_cache(kind)
                source = self.assets / "legacy-layout" / str(target).lstrip("/")
                if kind == "partial_seal":
                    seal = {"status": "PASS", "files_sha256": {"not-in-packet": "0" * 64}}
                    payload = encoded(seal)
                    (source / "COMPLETE").write_bytes(payload)
                    row = next(row for row in self.rows if row["source_absolute_path"].endswith("/COMPLETE"))
                    row.update(size_bytes=len(payload), sha256=digest(payload))
                else:
                    (source / "undeclared.txt").write_text("must not be exposed")
                plan = restore.make_plan(self.entries(), [self.original])
                self.assertTrue(all(action["action"] == "regular_copy" for action in plan["actions"]))
                restore.apply_plan(plan)
                self.assertFalse(target.is_symlink())
                self.assertFalse((target / "undeclared.txt").exists())

    def test_extraction_symlink_and_path_traversal_are_rejected(self):
        target, source = self.asset("item.txt", b"synthetic")
        outside = self.root / "outside.txt"
        outside.write_bytes(b"synthetic")
        source.unlink()
        source.symlink_to(outside)
        with self.assertRaises(restore.RestoreError):
            self.entries()
        source.unlink()
        source.write_bytes(b"synthetic")
        for field, value in (("member", "legacy-layout/../escape"),
                             ("source_absolute_path", str(target.parent / ".." / "escape"))):
            invalid = {**self.rows[0], field: value}
            with self.subTest(field=field), self.assertRaises(restore.RestoreError):
                self.entries({"bundles": [{"id": "bad", "files": [invalid]}]})

    def test_duplicate_different_pins_and_unknown_bundle_fail(self):
        self.asset("item.txt", b"synthetic")
        duplicate = {**self.rows[0], "sha256": "0" * 64}
        manifest = {"bundles": [{"id": "same", "files": self.rows + [duplicate]}]}
        with self.assertRaises(restore.RestoreError):
            self.entries(manifest)
        with self.assertRaisesRegex(restore.RestoreError, "Unknown selected bundle"):
            restore.collect_entries([self.manifest()], [self.assets], {"missing"})

    def test_separate_transfer_roots_and_selected_bundles_are_supported(self):
        self.asset("one.txt", b"first")
        first = self.manifest("first")
        self.rows = []
        second_assets = self.root / "transfer-assets"
        self.assets, previous = second_assets, self.assets
        second_target, _ = self.asset("two.txt", b"second")
        second = self.manifest("second")
        entries = restore.collect_entries([first, second], [previous, second_assets])
        self.assertEqual(len(entries), 2)
        selected = restore.collect_entries([first, second], [second_assets], {"second"})
        self.assertEqual([row["target"] for row in selected], [second_target])

    def test_permission_failure_is_reported_without_migration_or_config_edits(self):
        self.asset("item.txt", b"synthetic")
        plan = restore.make_plan(self.entries(), [self.original])
        with mock.patch.object(restore, "ensure_parent", side_effect=PermissionError("synthetic deny")):
            with self.assertRaises(restore.RestoreError) as context:
                restore.apply_plan(plan)
        self.assertEqual(context.exception.code, "BLOCKED_PATH_RESTORE_PERMISSION")
        self.assertNotIn("MIGRATION_REQUIRED", str(context.exception))
        self.assertFalse(self.original.exists())

    def test_input_changed_after_review_is_rejected_before_any_alias_or_copy(self):
        self.sealed_cache()
        entries = self.entries()
        plan = restore.make_plan(entries, [self.original])
        entries[0]["source"].write_bytes(b"changed after dry-run")
        with self.assertRaises(restore.RestoreError) as context:
            restore.apply_plan(plan)
        self.assertEqual(context.exception.code, "BLOCKED_ASSET_HASH")
        self.assertFalse(self.original.exists())

    def test_existing_file_that_appears_after_review_is_never_overwritten(self):
        target, _ = self.asset("item.txt", b"synthetic")
        plan = restore.make_plan(self.entries(), [self.original])
        target.parent.mkdir(parents=True)
        target.write_bytes(b"owner edit")
        with self.assertRaises(restore.RestoreError) as context:
            restore.apply_plan(plan)
        self.assertEqual(context.exception.code, "BLOCKED_EXISTING_PATH_CONFLICT")
        self.assertEqual(target.read_bytes(), b"owner edit")

    def test_existing_only_confirmation_cannot_turn_into_a_restoration_write(self):
        target, _ = self.asset("item.txt", b"synthetic")
        missing_plan = restore.make_plan(self.entries(), [self.original])
        with self.assertRaises(restore.RestoreError) as context:
            restore.apply_plan(missing_plan, require_no_actions=True)
        self.assertEqual(context.exception.code, "BLOCKED_MISSING_LEGACY_PATH")
        self.assertFalse(self.original.exists())
        target.parent.mkdir(parents=True)
        target.write_bytes(b"synthetic")
        existing_plan = restore.make_plan(self.entries(), [self.original])
        stat_before = target.stat()
        result = restore.apply_plan(existing_plan, require_no_actions=True)
        self.assertEqual(result["status"], "PATHS_VERIFIED")
        self.assertEqual(result["actions"], [])
        self.assertEqual((stat_before.st_ino, stat_before.st_mtime_ns),
                         (target.stat().st_ino, target.stat().st_mtime_ns))
        target.unlink()
        with self.assertRaises(restore.RestoreError):
            restore.apply_plan(existing_plan, require_no_actions=True)
        self.assertFalse(target.exists())

    def test_base_model_is_local_only_and_config_alias_is_a_regular_copy(self):
        self.asset("other.txt", b"synthetic")
        model = self.root / "downloaded-model"
        model.mkdir()
        config = b'{"model":"synthetic"}\n'
        weights = b"not-real-model-weights"
        (model / "config.json").write_bytes(config)
        (model / "model.safetensors").write_bytes(weights)
        destination = self.original / "models" / "v8"
        config_alias = self.original / "config-only" / "config.json"
        manifest = self.manifest()
        manifest["base_model"] = {"legacy_directory": str(destination),
            "files": [{"path": name, "size_bytes": len(value), "sha256": digest(value)}
                      for name, value in (("config.json", config), ("model.safetensors", weights))],
            "legacy_config_alias": {"path": str(config_alias), "source_model_file": "config.json",
                                    "sha256": digest(config), "config_only": True}}
        entries = restore.collect_entries([manifest], [self.assets], base_model_dir=model)
        result = restore.apply_plan(restore.make_plan(entries, [self.original]))
        self.assertTrue(destination.is_symlink())
        self.assertFalse(config_alias.is_symlink())
        self.assertEqual(config_alias.read_bytes(), config)
        self.assertFalse((config_alias.parent / "model.safetensors").exists())
        self.assertFalse(result["base_model_downloaded"])

    def test_pinned_git_configs_are_copied_without_rewriting_their_bytes(self):
        repo = self.root / "git-checkout"
        source = repo / "training/campaign/original_run_config.json"
        source.parent.mkdir(parents=True)
        payload = b'{\n  "data": "/original/path", "sealed": true\n}\n'
        source.write_bytes(payload)
        target = self.original / "run" / "run_config.json"
        manifest = {"schema": "usersim_legacy_static_files_v1", "files": [{
            "repo_relative_path": "training/campaign/original_run_config.json",
            "source_absolute_path": str(target), "size_bytes": len(payload), "sha256": digest(payload)}]}
        entries = restore.collect_static_entries(manifest, repo)
        result = restore.apply_plan(restore.make_plan(entries, [self.original]))
        self.assertEqual(result["verified_legacy_files"], 1)
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(source.read_bytes(), payload)
        self.assertFalse(target.is_symlink())
        source.write_bytes(b"modified Git config")
        with self.assertRaises(restore.RestoreError) as context:
            restore.collect_static_entries(manifest, repo)
        self.assertEqual(context.exception.code, "BLOCKED_STATIC_FILE_HASH")

    def test_git_config_path_escape_or_source_symlink_is_rejected(self):
        repo = self.root / "git-checkout"
        repo.mkdir()
        outside = self.root / "outside.json"
        payload = b'{"synthetic":true}\n'
        outside.write_bytes(payload)
        row = {"repo_relative_path": "../outside.json", "source_absolute_path": str(self.original / "config.json"),
               "size_bytes": len(payload), "sha256": digest(payload)}
        manifest = {"schema": "usersim_legacy_static_files_v1", "files": [row]}
        with self.assertRaises(restore.RestoreError):
            restore.collect_static_entries(manifest, repo)
        row["repo_relative_path"] = "linked.json"
        (repo / "linked.json").symlink_to(outside)
        with self.assertRaises(restore.RestoreError):
            restore.collect_static_entries(manifest, repo)

    def test_static_and_bundle_config_alias_pins_are_deduplicated_or_rejected(self):
        self.asset("config.json", b'{"synthetic":true}\n')
        first = self.entries()
        second = [{**first[0], "kind": "static_copy"}]
        self.assertEqual(len(restore.merge_entries(first, second)), 1)
        second[0]["sha256"] = "0" * 64
        with self.assertRaises(restore.RestoreError):
            restore.merge_entries(first, second)

    def test_command_line_defaults_to_dry_run(self):
        self.sealed_cache()
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps(self.manifest()))
        result = subprocess.run([sys.executable, "-B", str(MODULE_PATH), "--manifest", str(manifest),
                                 "--assets-dir", str(self.assets), "--no-static-files"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "DRY_RUN_NO_CHANGES")
        self.assertFalse(self.original.exists())

    def test_cli_includes_default_git_static_manifest_under_repo_root(self):
        self.asset("dataset.txt", b"synthetic dataset")
        assets_manifest = self.root / "assets.json"
        assets_manifest.write_text(json.dumps(self.manifest()))
        repo = self.root / "git-checkout"
        source = repo / "training/config.json"
        source.parent.mkdir(parents=True)
        payload = b'{"synthetic-config":true}\n'
        source.write_bytes(payload)
        static_manifest = {"schema": "usersim_legacy_static_files_v1", "files": [{
            "repo_relative_path": "training/config.json", "source_absolute_path": str(self.original / "config.json"),
            "size_bytes": len(payload), "sha256": digest(payload)}]}
        (repo / "training/LEGACY_STATIC_FILES.json").write_text(json.dumps(static_manifest))
        result = subprocess.run([sys.executable, "-B", str(MODULE_PATH), "--manifest", str(assets_manifest),
                                 "--assets-dir", str(self.assets), "--repo-root", str(repo)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["status"], "DRY_RUN_NO_CHANGES")
        self.assertEqual(output["verified_input_files"], 2)
        self.assertFalse(self.original.exists())

    def test_cli_applied_report_binds_manifest_bytes_selected_bundles_and_roots(self):
        self.asset("item.txt", b"synthetic")
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps(self.manifest()))
        report = self.root / "reports" / "paths.json"
        command = [sys.executable, "-B", str(MODULE_PATH), "--manifest", str(manifest),
                   "--assets-dir", str(self.assets), "--no-static-files", "--apply",
                   "--allow-prefix", str(self.original), "--report", str(report)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(report.read_text())
        self.assertEqual(output, json.loads(result.stdout))
        self.assertEqual(output["status"], "PATHS_VERIFIED")
        self.assertEqual(output["verified_legacy_files"], output["verified_input_files"])
        self.assertEqual(output["manifest_inputs"], [{"path": str(manifest), "sha256": restore.sha256(manifest)}])
        self.assertEqual(output["static_manifest_inputs"], [])
        self.assertEqual(output["bundle_ids"], ["synthetic"])
        self.assertEqual(output["source_roots"], [str(self.assets)])
        before = report.read_bytes()
        repeated = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(repeated.returncode, 2)
        self.assertEqual(json.loads(repeated.stderr)["status"], "BLOCKED_EXISTING_PATH_CONFLICT")
        self.assertEqual(report.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
