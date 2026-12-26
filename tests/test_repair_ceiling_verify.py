"""Synthetic tests of the optimistic common-gate bound and count certificates."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_ceiling_verify as audit


def exhaustive(a, d, e):
    """Allow every signed replacement and both possible gate states."""
    n = a.size
    curve = np.zeros(n + 1)
    for actions in product((-1, 0, 1), repeat=n):
        k = np.count_nonzero(actions != a)
        for enabled in product((False, True), repeat=n):
            gap = np.mean(0.21375 * (actions - d) * e * enabled)
            curve[k:] = np.maximum(curve[k:], gap)
    count = int((curve < 0.01 - 1e-12).sum())
    return count, np.array([curve[0], curve[max(0, count - 1)], curve[min(n, count)]])


class TestCeiling(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(678900)
        observed = set()
        for _ in range(20):
            base, a, d = rng.integers(-1, 2, size=(3, 4))
            edge = rng.uniform(-0.12, 0.12, 4)
            count, ideal = exhaustive(a, d, edge)
            observed.add(count)
            actual = audit.boundary(base, a, d, edge, count)
            np.testing.assert_allclose(actual, ideal, rtol=0, atol=1e-14)
            for other in (count - 1, count + 1):
                with self.assertRaises(ValueError):
                    audit.boundary(base, a, d, edge, other)
        self.assertTrue({0, 5}.issubset(observed))
        self.assertTrue(observed.intersection(range(1, 5)))

    def test_threshold_ties_and_impossible(self):
        x = np.zeros(4, int)
        gain = np.full(4, 0.01 / 0.21375)
        np.testing.assert_allclose(
            audit.boundary(x, x, x, gain, 4), [0, 0.0075, 0.01], atol=1e-15
        )
        np.testing.assert_allclose(
            audit.boundary(x, x + 1, x, gain, 0), [0.01] * 3, atol=1e-15
        )
        self.assertEqual(audit.boundary(x, x, x + 1, gain, 5), (0, 0, 0))
        self.assertEqual(audit.boundary(x, x, x, gain * 0, 5), (0, 0, 0))
        with self.assertRaises(ValueError):
            audit.boundary(x, x, x, np.full(4, np.nan), 0)

    def test_panels_and_signs(self):
        rng = np.random.default_rng(678901)
        edge = rng.uniform(-0.08, 0.08, (48, 4, 2, 16))
        packets = {6672: {}}
        estimated = []
        for freeze in (6741, 6779):
            sign = rng.integers(-1, 2, size=(2, *audit.SIGN), dtype=np.int8)
            packets[freeze] = {"sign": sign}
            for j in range(2):
                packets[freeze - 2 + j] = {"margin": sign[j].astype(np.float32) * 1.25}
            estimated.append(audit.src.bound(sign, edge))
        packets[6788] = {
            k: np.stack([v[k] for v in estimated]) for k in ("upper", "needed")
        }
        with (
            patch.object(audit.io, "load", side_effect=lambda path, key: packets[key]),
            patch.object(audit.old, "targets", return_value=(edge, None, None)),
            patch.object(audit, "PINS", {n: n for n in range(6596, 6789)}),
        ):
            meta, data = audit.report()
            self.assertEqual(meta["run"], 6789)
            self.assertEqual(data["upperError"].shape, (2, 2, 2, 2, 2, 4))
            self.assertLess(data["upperError"].max(), 1e-12)
            self.assertTrue((data["at"] >= data["before"] - 1e-12).all())
            packets[6739]["margin"][0, 1, 0, 0, 0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                audit.report()
            packets[6739]["margin"].fill(0)
            with self.assertRaises(AssertionError):
                audit.report()
