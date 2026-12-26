"""SPAR phase guards and revisions on non-experimental dummy inputs."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import rtm_repair_memodaydory_spar_worker as w


class SparWorker(unittest.TestCase):
    def test_phases(self):
        seen = set()
        for step, (prior, output) in w.PHASES.items():
            self.assertTrue(set(prior) <= seen)
            self.assertFalse(seen.intersection(output))
            if step in ("capture", "fit"):
                self.assertFalse(
                    set(prior).intersection(
                        {"targets.json", "testcalls.json", "seed.bin"}
                    )
                )
                self.assertFalse(
                    seen.intersection(
                        {"targets.json", "testcalls.json", "predictions.json"}
                    )
                )
            if step == "testcalls":
                self.assertIn("predictions.json", seen)
            seen.update(output)
        self.assertEqual(len(seen), 11)

    def test_public(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public = root / "hashes"
            public.mkdir()
            for stage, (_, files) in w.PHASES.items():
                lines = []
                for file in files:
                    data = ("dummy-" + file).encode()
                    (root / file).write_bytes(data)
                    lines.append(hashlib.sha256(data).hexdigest() + "  " + file + "\n")
                (public / (stage + ".sha256")).write_text("".join(lines))
            w.check_public(public, w.PHASES, root)
            (root / "predictions.json").write_bytes(b"other")
            w.check_public(public, w.PHASES)
            with self.assertRaises(ValueError):
                w.check_public(public, w.PHASES, root)
            (public / "extra").touch()
            with self.assertRaises(ValueError):
                w.check_public(public, w.PHASES)

    def test_rollback(self):
        train = {"calls": [[[0, 1, 0], [1, 1, 0]] for _ in range(4)]}
        x = w.edited(train)
        self.assertNotEqual(x, train)
        self.assertEqual(train["calls"][2:], x["calls"][2:])
        self.assertEqual(x["calls"][0][1], [1, 0, 1])
        self.assertEqual(w.edited(x), train)
