"""Release verification must use selected members, not the metadata superset."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile
import tempfile
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "make_release.py"
SPEC = importlib.util.spec_from_file_location("usersim_make_release", MODULE_PATH)
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


class ReleaseArchiveTests(unittest.TestCase):
    def test_code_archive_excludes_local_files_from_superset_metadata(self):
        with tempfile.TemporaryDirectory(prefix="release_member_test_") as temp:
            root = Path(temp)
            code = root / "README.md"
            code.write_text("Synthetic release fixture.\n")
            local = root / "local_fixture.jsonl"
            local.write_text('{"synthetic":true}\n')
            selected = {"README.md": code}
            # This is the production call shape: both archives share metadata.
            all_metadata = {"README.md": release.member_info(code),
                            "data/inputs.jsonl": release.member_info(local)}
            manifest = {"distribution": "GITHUB_CODE_ONLY",
                        "files": {"README.md": all_metadata["README.md"]}}
            archive = root / "code.tar.gz"
            result = release.build_archive(archive, selected, all_metadata, manifest)
            self.assertEqual(result["archived_members_verified"], 2)
            with tarfile.open(archive, "r:gz") as handle:
                self.assertEqual(set(handle.getnames()), {
                    "usersim_api_benchmark/README.md",
                    "usersim_api_benchmark/RELEASE_MANIFEST.json"})
                blob = handle.extractfile("usersim_api_benchmark/README.md").read()
                self.assertEqual(hashlib.sha256(blob).hexdigest(), all_metadata["README.md"]["sha256"])
                packed_manifest = json.load(handle.extractfile("usersim_api_benchmark/RELEASE_MANIFEST.json"))
                self.assertEqual(set(packed_manifest["files"]), {"README.md"})
            self.assertEqual(result["sha256"], release.digest_file(archive))


if __name__ == "__main__":
    unittest.main()
