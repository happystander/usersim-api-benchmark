"""Offline asset extraction regressions using tiny synthetic tar archives only."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile
import tempfile
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "fetch_training_assets.py"
SPEC = importlib.util.spec_from_file_location("tested_fetch_training_assets", MODULE_PATH)
assets = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assets)


def digest(content):
    return hashlib.sha256(content).hexdigest()


class HandoffAssetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="synthetic-handoff-assets-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "output"

    def archive(self, members):
        """members = [(name, bytes, optional tar type, optional link target)]."""
        archive = self.root / "synthetic.tar.gz"
        rows = []
        with tarfile.open(archive, "w:gz") as stream:
            for member in members:
                name, payload = member[:2]
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                if len(member) > 2:
                    info.type = member[2]
                    info.linkname = member[3]
                stream.addfile(info, io.BytesIO(payload))
                rows.append({"member": name, "size_bytes": len(payload), "sha256": digest(payload)})
        return archive, {"size_bytes": archive.stat().st_size,
                         "sha256": assets.sha256(archive), "files": rows}

    def test_regular_members_and_each_file_hash_are_verified(self):
        members = [("legacy-layout/data3/project/config.json", b'{"synthetic":true}\n'),
                   ("legacy-layout/data3/project/tiny.fixture", b"\x00synthetic\xff")]
        archive, bundle = self.archive(members)
        self.assertEqual(assets.extract_archive(archive, bundle, self.output), 2)
        self.assertEqual(assets.verify_files(bundle, self.output), 2)
        for name, payload in members:
            self.assertEqual((self.output / name).read_bytes(), payload)
        target = self.output / members[0][0]
        target.write_bytes(b"x" * len(members[0][1]))
        with self.assertRaisesRegex(ValueError, "hash differs"):
            assets.verify_files(bundle, self.output)

    def test_repeat_extraction_is_idempotent_without_replacing_files(self):
        archive, bundle = self.archive([("legacy-layout/project/kept.txt", b"synthetic")])
        assets.extract_archive(archive, bundle, self.output)
        target = self.output / bundle["files"][0]["member"]
        before = target.stat()
        self.assertEqual(assets.extract_archive(archive, bundle, self.output), 1)
        after = target.stat()
        self.assertEqual((before.st_dev, before.st_ino, before.st_mtime_ns),
                         (after.st_dev, after.st_ino, after.st_mtime_ns))
        self.assertEqual(target.read_bytes(), b"synthetic")

    def test_bad_archive_hash_or_size_rejected_before_extraction(self):
        archive, bundle = self.archive([("legacy-layout/project/asset.txt", b"synthetic")])
        for field, bad in (("sha256", "0" * 64), ("size_bytes", bundle["size_bytes"] + 1)):
            invalid = {**bundle, field: bad}
            with self.subTest(field=field), self.assertRaises(ValueError):
                assets.extract_archive(archive, invalid, self.output)
            self.assertFalse(self.output.exists())

    def test_bad_member_hash_never_publishes_target_or_temp_file(self):
        archive, bundle = self.archive([("legacy-layout/project/asset.txt", b"synthetic")])
        bundle["files"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Member SHA-256 differs"):
            assets.extract_archive(archive, bundle, self.output)
        self.assertFalse((self.output / bundle["files"][0]["member"]).exists())
        self.assertEqual(list(self.output.rglob(".handoff-*")), [])

    def test_escaping_paths_cannot_write_outside_output(self):
        outside = self.root / "escaped.txt"
        for name in ("../escaped.txt", "legacy-layout/../../escaped.txt",
                     str(outside), "another-root/escaped.txt", "legacy-layout\\escaped.txt"):
            archive, bundle = self.archive([(name, b"synthetic")])
            with self.subTest(member=name), self.assertRaises(ValueError):
                assets.extract_archive(archive, bundle, self.output)
            self.assertFalse(outside.exists())

    def test_tar_symlink_and_hardlink_members_are_rejected(self):
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
            archive, bundle = self.archive([("legacy-layout/project/link", b"", kind, "../outside")])
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "Links, devices"):
                assets.extract_archive(archive, bundle, self.output)
            self.assertFalse((self.output / "legacy-layout/project/link").is_symlink())
            self.assertFalse((self.output / "legacy-layout/project/link").exists())

    def test_existing_different_asset_is_never_overwritten(self):
        archive, bundle = self.archive([("legacy-layout/project/asset.txt", b"new")])
        target = self.output / bundle["files"][0]["member"]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"old")  # Same size, different content.
        before = target.stat()
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            assets.extract_archive(archive, bundle, self.output)
        after = target.stat()
        self.assertEqual(target.read_bytes(), b"old")
        self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))

    def test_existing_destination_symlink_is_not_followed(self):
        archive, bundle = self.archive([("legacy-layout/project/asset.txt", b"synthetic")])
        outside = self.root / "outside"; outside.mkdir()
        self.output.mkdir(); (self.output / "legacy-layout").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            assets.extract_archive(archive, bundle, self.output)
        self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
