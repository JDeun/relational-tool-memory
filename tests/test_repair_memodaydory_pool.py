"""Synthetic feasibility tests without a checkpoint or a model panel."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_pool as pool


def fixture():
    s = np.zeros((20, 8, 4, 2), np.float32)
    shared = np.indices((8, 4))[1] == 0
    s[[4, 9], :, 0, :] = [-2, 2]
    s[12, :, 0] = [2, -1]
    truth = np.zeros((8, 4, 2), bool)
    truth[:5, 0] = True
    return s, shared, truth


class Pool(unittest.TestCase):
    def test_strict_threshold(self):
        poses = ((1, 1), (0, 0))
        self.assertEqual(pool._verified(((-1, 1), (-2, 2)), poses), (4, 4, 2, 2))
        self.assertEqual(pool._verified(((-2, 1), (-1, 2)), poses), (4, 2, 2, 0))
        self.assertEqual(pool._verified(((0, 1), (-1, 0)), poses), (4, 4, 4, 4))
        self.assertEqual(pool._verified(((0, 0), (1, 2)), poses), (0, 0, 0, 0))

    def test_symmetric_and_repeated(self):
        x = ((-2, 1), (-1, 2), (-1, 2), (1, 0)) * 2
        y = ((1, 1), (0, 0), (1, 0), (0, 0)) * 2
        expected = pool._verified(x, y)
        self.assertEqual(expected, (14, 10, 10, 2))
        self.assertEqual(
            pool._verified(tuple((b, a) for a, b in reversed(x)), y[::-1]), expected
        )
        self.assertEqual(
            pool._verified(tuple((2**300 * a, 2**300 * b) for a, b in x), y), expected
        )

    def test_exact_float_conversion(self):
        lo = np.nextafter(np.float32(0), np.float32(1))
        hi = np.finfo(np.float32).max
        vals = np.array([[lo, -0.0], [-hi, 1.5]], np.float32)
        (a, b), (c, d) = pool._integers(vals)
        self.assertEqual((a, b), (1, 0))
        self.assertEqual(c, -int(hi) * 2**149)
        self.assertEqual(d, 3 * 2**148)

    def test_synthetic_targets(self):
        x, shared, truth = fixture()
        r = pool.compare(x, shared, truth)
        self.assertEqual(r["candidateHits"], 56)
        self.assertEqual(r["candidateSharedHits"], 8)
        for arm in ("4", "9"):
            t = r["comparisons"][arm]
            self.assertEqual(t["correct"]["shared"], [16, 10, 10, 6])
            self.assertEqual(t["correct"]["total"], [64, 58, 58, 54])
            self.assertEqual(t["reproduce12"]["shared"], [8] * 4)
            self.assertEqual(t["reproduce12"]["splitTargets"], 8)
        json.dumps(r, allow_nan=False)

    def test_invalid_shapes_and_mean_path(self):
        x, shared, truth = fixture()
        with self.assertRaises(ValueError):
            pool.compare(x[:-1], shared, truth)
        x[18, 4, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "common"):
            pool.compare(x, shared, truth)
        x[18, 4, 1, 1] = 1
        with self.assertRaisesRegex(ValueError, "unselected"):
            pool.compare(x, shared, truth)
        for bad in ((True, 0), (0, 1.0), (0,), "1"):
            with self.assertRaises(ValueError):
                pool.bounds((bad,), ((0, 1),))
        with (
            patch("rtm_repair_memodaydory_poolcheck.verify", return_value=(0, 0, 0)),
            self.assertRaises(ArithmeticError),
        ):
            pool._verified(((1, 2),), ((1, 1),))

    def test_requires_prior_record(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(FileNotFoundError):
                pool.physical(root, "x", "y")
            for name in ("check.json", "detail.json"):
                (root / name).write_text("{}")
            with self.assertRaisesRegex(ValueError, "independently"):
                pool.physical(root, "x", "y")

    def test_verify_synthetic_archive(self):
        import shutil

        with TemporaryDirectory() as d:
            folder = Path(d)
            for name in ("pool.npz", "pool.json"):
                shutil.copyfile(pool.ROOT / name, folder / name)
            digest = "e717354347b501fb982bb9ab008d372e038bfbd67b13052bdba35aac5bb25e02"
            self.assertEqual(
                pool.grid(folder, digest),
                json.loads((pool.ROOT / "grid.json").read_text()),
            )
            with self.assertRaises(ValueError):
                pool.grid(folder, "no")
            path = folder / "pool.npz"
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                pool.grid(folder, digest)

    def test_mock_measured_flow(self):
        from types import SimpleNamespace

        x, shared, truth = fixture()
        detail = {"seal": "fake"}
        modules = {
            "rtm_repair_memodaydory_equal_score": SimpleNamespace(
                report=lambda *args: detail
            ),
            "rtm_repair_memodaydory_equal_prepare": SimpleNamespace(TEST=0),
            "rtm_repair_memodaydory_mistake_prepare": SimpleNamespace(
                targets=lambda _: (truth, None, None)
            ),
        }

        def load(path, key):
            if path.name == "equal.json":
                return {"shared": shared, "scores": x}
            return original(path, key)

        original = pool.io.load
        digest = "e717354347b501fb982bb9ab008d372e038bfbd67b13052bdba35aac5bb25e02"
        check = {
            "seal": "fake",
            "reproduced": True,
            "hits": ((x > 0) == truth).sum((1, 2, 3)).tolist(),
            "quantities": {
                "hits": ((x[:, shared] > 0) == truth[shared])
                .sum((1, 2))
                .reshape(-1, 1)
                .tolist()
            },
        }
        with (
            TemporaryDirectory() as d,
            patch.dict("sys.modules", modules),
            patch.object(pool.io, "load", load),
        ):
            folder = Path(d)
            (folder / "detail.json").write_text(json.dumps(detail))
            (folder / "check.json").write_text(json.dumps(check))
            self.assertTrue(pool.physical(folder, "fake", digest)["verified"])
            check["hits"][18] += 1
            (folder / "check.json").write_text(json.dumps(check))
            with self.assertRaisesRegex(ArithmeticError, "counts"):
                pool.physical(folder, "fake", digest)
