"""Synthetic paired interventions, validation and leakage guards."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_cube as cube


class Cube(unittest.TestCase):
    def test_interaction_vs_local_and_unique(self):
        for pattern, expected in (
            ("00000001", (1, 1, 1, 1, 1)),
            ("01111111", (1, 0, 0, 0, 0)),
            ("10000001", (0, 1, 0, 1, 1)),
            ("00000000", (0,) * 5),
        ):
            with self.subTest(pattern=pattern):
                v = [int(x) for x in pattern]
                a = cube.decompose(v)
                b = cube.decompose([1 - x for x in v])
                self.assertEqual(a[7:], expected)
                self.assertEqual(b, (1 - a[0], *(-x for x in a[1:])))

    def test_invalid(self):
        for v in ([0] * 7, [0] * 9, [0] * 7 + [2], [1] * 7 + [True], [1] * 7 + [0.0]):
            with self.assertRaises(ValueError):
                cube.decompose(v)
        for a in (np.zeros((0, 8), bool), np.zeros((1, 8)), np.zeros((8, 1), bool)):
            with self.assertRaises(ValueError):
                cube.summarize(a)

    def test_independent_disagreement(self):
        with (
            patch("rtm_repair_memodaydory_cubecheck.verify", return_value=(0,) * 12),
            self.assertRaises(ArithmeticError),
        ):
            cube.summarize(np.ones((1, 8), bool))

    def test_pair_counts_and_axes(self):
        ok = np.zeros((22, 8, 4, 2), bool)
        numeric = np.indices((8, 4))[0] < 4
        conflict = np.indices((8, 4))[1] < 2
        ok[16, 0, 0, 0] = True
        ok[7, 6, 3, 1] = ok[16, 6, 3, 1] = True
        ok[18, 7, 2, 0] = True
        ok[0] = True
        groups = cube.panel(ok, numeric, conflict)
        self.assertEqual(groups["all"]["hits"], [1, 1, 0, 0, 0, 0, 0, 2])
        self.assertEqual(groups["all"]["neighborSigns"], [2, 62, 0])
        self.assertEqual(groups["all"]["vsNormalized"], [2, 61, 1])
        for name in ("conflict", "numeric"):
            self.assertEqual(groups[name]["uniqueSigns"], [1, 31, 0])
        for name in ("invariant", "other"):
            self.assertEqual(groups[name]["uniqueSigns"], [0, 32, 0])
        for triplet in [
            (ok[:-1], numeric, conflict),
            (ok, numeric & False, conflict),
            (ok, numeric, conflict.astype(int)),
        ]:
            with self.assertRaises(ValueError):
                cube.panel(*triplet)

    def test_missing_or_unverified_primary(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaises(FileNotFoundError):
                cube.physical(folder, "x", "y")
            for name in ("scores", "check", "detail"):
                (folder / f"{name}.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "primary"):
                cube.physical(folder, "x", "y")

    def test_archive_and_tampering(self):
        import json
        import shutil

        with TemporaryDirectory() as d:
            folder = Path(d)
            for ext in ("json", "npz"):
                shutil.copyfile(cube.ROOT / f"cube.{ext}", folder / f"cube.{ext}")
            seal = "a3265cd1b8d1f187993e3a5f04be32c4a9ae154774ea9b98c12cae56742bfa66"
            result = cube.grid(folder, seal)
            self.assertEqual(result, json.loads((cube.ROOT / "grid.json").read_text()))
            self.assertEqual(result["summary"]["uniqueSigns"], [1, 254, 1])
            with self.assertRaises(ValueError):
                cube.grid(folder, "invalid")
            raw = folder / "cube.npz"
            raw.write_bytes(raw.read_bytes() + b"0")
            with self.assertRaises(ValueError):
                cube.grid(folder, seal)

    def test_stub_primary_replay_with_synthetic_masks(self):
        import json
        from types import SimpleNamespace

        numeric = np.indices((8, 4))[0] < 4
        conflict = np.indices((8, 4))[1] < 2
        scores = np.zeros((22, 8, 4, 2))
        scores[16, 0, 0, 0] = 1
        fake = {
            "rtm_repair_memodaydory_unit_score": SimpleNamespace(
                report=lambda *_: {"seal": "test"}
            ),
            "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                targets=lambda _: (np.ones((8, 4, 2), bool), conflict, None)
            ),
            "rtm_repair_memodaydory_unit_prepare": SimpleNamespace(TEST=0),
        }
        counts = [int(k == 16) for k in range(22)]
        primary = {"hits": counts, "byType": [[k, 0] for k in counts]}
        audit = {
            **primary,
            "seal": "test",
            "quantities": {"hits": primary["byType"]},
            "reproduced": True,
        }
        with TemporaryDirectory() as d, patch.dict("sys.modules", fake):
            folder = Path(d)
            for name, data in (
                ("scores", primary),
                ("check", audit),
                ("detail", {"seal": "test"}),
            ):
                (folder / f"{name}.json").write_text(json.dumps(data))
            grid_seal = cube.io.sha(cube.ROOT / "cube.json")
            read = cube.io.load

            def load(path, digest):
                if path == folder / "unit.json":
                    return {"numeric": numeric, "scores": scores}
                return read(path, digest)

            with patch.object(cube.io, "load", load):
                report = cube.physical(folder, "test", grid_seal)
                self.assertEqual(report["groups"]["numeric"]["uniqueSigns"], [1, 31, 0])
                scores[16] = 0
                with self.assertRaisesRegex(ArithmeticError, "primary counts"):
                    cube.physical(folder, "test", grid_seal)
