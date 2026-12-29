"""Offline export identity controls; no model execution is implied."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from speculative.export_identity import fingerprint_export


class ExportIdentityTests(unittest.TestCase):
    def test_content_and_layout_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left, right = root / "left", root / "right"
            left.mkdir()
            right.mkdir()
            for directory, names in ((left, ("a.xml", "b.bin")),
                                     (right, ("b.bin", "a.xml"))):
                for name in names:
                    (directory / name).write_bytes(name.encode())
            original = fingerprint_export(left)
            self.assertEqual(original, fingerprint_export(right))
            self.assertEqual(original["total_bytes"], 10)
            (right / "b.bin").write_bytes(b"c.bin")
            self.assertNotEqual(original["sha256"], fingerprint_export(right)["sha256"])
            (right / "b.bin").write_bytes(b"b.bin")
            (right / "b.bin").rename(right / "c.bin")
            self.assertNotEqual(original["sha256"], fingerprint_export(right)["sha256"])

    def test_nested_paths_and_large_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            (root / "nested" / "weights.bin").write_bytes(b"x" * (2**20 + 1))
            (root / "config.json").write_bytes(b"{}")
            identity = fingerprint_export(root)
            self.assertEqual(identity["total_bytes"], 2**20 + 3)
            self.assertEqual([entry["path"] for entry in identity["files"]],
                             ["config.json", "nested/weights.bin"])
            with (root / "nested" / "weights.bin").open("r+b") as stream:
                stream.seek(2**20)
                stream.write(b"y")
            self.assertNotEqual(identity["sha256"], fingerprint_export(root)["sha256"])

    def test_scan_failure_is_not_an_empty_directory(self):
        def fail_walk(root, *, followlinks, onerror):
            onerror(PermissionError("unreadable"))
            yield root, [], []

        with tempfile.TemporaryDirectory() as tmp:
            with patch("speculative.export_identity.os.walk", side_effect=fail_walk):
                with self.assertRaises(PermissionError):
                    fingerprint_export(Path(tmp))

    def test_empty_and_symlinks_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            with self.assertRaises(ValueError):
                fingerprint_export(model)
            (model / "weights").write_bytes(b"x")
            link = root / "link"
            link.symlink_to(model, target_is_directory=True)
            with self.assertRaises(ValueError):
                fingerprint_export(link)
            (model / "alias").symlink_to(model / "weights")
            with self.assertRaises(ValueError):
                fingerprint_export(model)


if __name__ == "__main__":
    unittest.main()
