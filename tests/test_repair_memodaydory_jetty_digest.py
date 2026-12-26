"""JETTY public digest and device-side integrity checks with dummy bytes."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import rtm_repair_memodaydory_jetty_digest as d


class Digests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.device = root / "dummy"
        self.public = root / "public"
        self.device.mkdir()
        self.public.mkdir()
        for stage, files in d.PHASES.items():
            rows = []
            for name in files:
                data = b"dummy " + name.encode()
                (self.device / name).write_bytes(data)
                rows.append(hashlib.sha256(data).hexdigest() + "  " + name + "\n")
            (self.public / (stage + ".sha256")).write_text("".join(rows))

    def test_private(self):
        self.assertEqual(d.audit(self.public, self.device), 18)
        (self.device / "history.json").write_bytes(b"modified")
        self.assertEqual(d.audit(self.public), 18)
        with self.assertRaises(ValueError):
            d.audit(self.public, self.device)

    def test_only_digests(self):
        (self.public / "unexpected").write_bytes(b"dummy")
        with self.assertRaises(ValueError):
            d.audit(self.public)

    def test_invalid_order(self):
        path = self.public / "history.sha256"
        path.write_text("".join(path.read_text().splitlines(keepends=True)[::-1]))
        with self.assertRaises(ValueError):
            d.audit(self.public)

    def test_symlink(self):
        path = self.public / "train.sha256"
        alternate = self.device / "target"
        path.rename(alternate)
        path.symlink_to(alternate)
        with self.assertRaises(ValueError):
            d.audit(self.public)
