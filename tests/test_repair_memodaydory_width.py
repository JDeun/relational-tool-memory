"""Exact paired padding checks on synthetic batches."""

import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_repair_memodaydory_width as w


class Width(unittest.TestCase):
    def test_dependence_between_groups(self):
        # One modified pair belongs to exactly one group for any permutation.
        for n in (8, 32):
            x = (1,) * n
            y = x[:-1] + (4,)
            for p in (1, 2):
                self.assertEqual(w.moments(x, y, p), (4**p - 1, 0))

    def test_same_marginal_different_pairing(self):
        x = (1, 1, 1, 1, 1, 1, 2, 2)
        y = (1, 1, 1, 1, 1, 2, 1, 2)
        # One of the two high pairs is always shared, they meet with prob. 3/7.
        # In one direction only, swap breaks a tie with probability (3/7)(4/6).
        self.assertEqual(w.moments(x, x, 1), (0, 0))
        self.assertEqual(w.moments(x, y, 1), (0, Fraction(4, 7)))
        self.assertEqual(w.moments(x, y, 2), (0, Fraction(36, 7)))

    def test_both_sides_and_batch_shape(self):
        lengths = np.ones((2, 8, 8), np.int64)
        lengths[1, 0, 1] = 3
        lengths[1, 1, 2] = 3
        result = w.panel(lengths)
        self.assertEqual(result["tokens"], [64, 68])
        self.assertEqual(result["widths"][1], [3, 3] + [1] * 6)
        for i, d in enumerate((2, 8)):
            obj = result["panels"][i]
            self.assertEqual(obj["observed"], 2 * d)
            self.assertEqual(Fraction(obj["mean"]), d * (2 - Fraction(3, 31)))
            self.assertEqual(Fraction(obj["variance"]), d * d * Fraction(3 * 28, 31**2))

    def test_validation(self):
        x = (1,) * 8
        for arg in ((x, x, 0), (x, x, True), (x, x[:4], 1), ((0,) * 8, x, 2)):
            with self.assertRaises(ValueError):
                w.moments(*arg)
        for a in (
            np.zeros((2, 8, 8), np.int64),
            np.ones((2, 8, 8)),
            np.ones((2, 8, 4), np.int64),
        ):
            with self.assertRaises(ValueError):
                w.panel(a)

    def test_requires_primary_and_factorial(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaises(FileNotFoundError):
                w.physical(folder, "x", "y")
            (folder / "cube.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "factorial"):
                w.physical(folder, "x", "y")

    def test_grid_rejects_changed_archives(self):
        import json
        import shutil

        with TemporaryDirectory() as d:
            here = Path(d)
            for suffix in ("json", "npz"):
                name = f"width.{suffix}"
                shutil.copyfile(w.ROOT / name, here / name)
            digest = "d7977c40da94cbb1b5c305efa054f0913bffe3e803268dbad78431b6333e0770"
            self.assertEqual(
                w.grid(here, digest), json.loads((w.ROOT / "grid.json").read_text())
            )
            raw = here / "width.npz"
            raw.write_bytes(raw.read_bytes() + b"void")
            with self.assertRaises(ValueError):
                w.grid(here, digest)
