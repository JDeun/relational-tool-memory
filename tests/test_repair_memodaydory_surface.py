"""Toy marker layouts only, with no model inputs or evaluation assignments."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_repair_memodaydory_surface as m
from rtm_repair_memodaydory_surface_check import _check_counts


class MarkerTest(unittest.TestCase):
    def test_generation(self):
        p = m.candidates()
        self.assertEqual(p.shape, (216, 8))
        self.assertEqual(p.dtype, np.int64)
        self.assertTrue(np.all(np.diff(p @ 3 ** np.arange(7, -1, -1)) > 0))
        for i in (1, 2):
            self.assertTrue(np.all((p == i).sum(1) == 2))

    def test_uninformative_position(self):
        rows = np.array([[0] * 8, [1] * 8], np.int64)
        a, b = m.counts(rows)
        _check_counts(rows.tolist(), a, b)
        self.assertEqual(a.tolist(), [[16, 16, 16, 16], [16, 8, 16, 8]])
        np.testing.assert_array_equal(b[1, 0], b[0, 1])
        np.testing.assert_array_equal(b[1, 1], 2 * a[1])

    def test_different_distributions(self):
        p = m.candidates()
        rows = p[[1, 41, 52, 106, 124, 169, 209]]
        a, b = m.counts(rows)
        _check_counts(rows.tolist(), a, b)
        ok = (b == [32, 24, 32, 24]).all(-1)
        np.testing.assert_array_equal(ok, m.joint_criterion(rows))
        self.assertFalse((b > a[:, None] + a[None, :]).any())

    def test_no_shape_or_value_coercion(self):
        p = np.zeros((2, 8), np.int64)
        for bad in (p[:, 1:], p.astype(bool), p.ravel(), p + 3, p - 1, p[:0]):
            with self.assertRaises(ValueError):
                m.limits(bad, True, False)

    def test_unsealed(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "surface.json").write_text("{}")
            with self.assertRaises(ValueError):
                m.audit(root, "wrong")
