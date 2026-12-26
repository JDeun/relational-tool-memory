"""Synthetic one-probe laws and corruption checks for the exact policy audit."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_parity_verify as audit


def synthetic_grid():
    """Use floating joint tables and marginal maxima as a separate test oracle."""
    grid = {key: np.empty((2, 2, 5, 2)) for key in audit.METRICS}
    grid.update(laws=np.asarray(audit.LAWS), rho=np.asarray(audit.RHO))
    for idx in np.ndindex(2, 2, 5, 2):
        panel, kind, level, axis = idx
        p = grid["laws"][panel, kind].reshape(2, 2) / 100
        p = p if axis == 0 else p.T
        change = grid["rho"][level] / 100
        stable = p * (1 - change)
        flipped = (p[::-1, :] + p[:, ::-1]) * change / 2
        joint = stable + flipped
        grid["best"][idx] = joint.max(axis=1).sum()
        grid["constant"][idx] = joint.sum(axis=0).max()
        grid["detect"][idx] = np.maximum(stable.sum(axis=1), flipped.sum(axis=1)).sum()
        grid["told"][idx] = stable.max(axis=1).sum() + flipped.max(axis=1).sum()
    return grid


class TestParityVerify(unittest.TestCase):
    def test_equal_parity_blind_spot(self):
        for axis in (0, 1):
            for rho in (0, 10, 25, 50, 100):
                result = audit.enumerate_scores((50, 0, 0, 50), rho, axis)
                expected = Fraction(max(rho, 100 - rho), 100)
                self.assertEqual(result["detect"], expected)
                self.assertEqual(result["best"], expected)
                self.assertEqual(result["constant"], Fraction(1, 2))
                self.assertEqual(result["told"], 1)
                self.assertTrue(all(isinstance(v, Fraction) for v in result.values()))

    def test_informed_predictor_still_does_not_know_the_flip(self):
        result = audit.enumerate_scores((50, 50, 0, 0), 100, 0)
        self.assertEqual(result["told"], Fraction(1, 2))
        self.assertEqual(result["best"], Fraction(1, 2))
        self.assertEqual(result["detect"], 1)

    def test_fixed_axis_orders_and_detection(self):
        # A starts fixed and B starts fair. A diagnoses onset but B stays fair.
        a, b = (audit.enumerate_scores((50, 50, 0, 0), 50, axis) for axis in (0, 1))
        self.assertEqual(tuple(a.values()), (0.5, 0.5, 0.75, 0.5))
        self.assertEqual(tuple(b.values()), (0.75, 0.75, 0.5, 0.75))

    def test_enumeration_agrees_with_marginal_maxima(self):
        grid = synthetic_grid()
        result = audit.verify(grid)
        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 40)
        self.assertEqual(result["compared"], 160)
        self.assertLess(result["maxError"], 1e-14)
        ratio = result["numerator"] / result["denominator"]
        expected = np.stack([grid[name] for name in audit.METRICS])
        np.testing.assert_allclose(ratio, expected, atol=1e-14, rtol=0)
        # At half onset, seeing the other axis cannot beat a fixed response.
        for name in ("numerator", "denominator"):
            exact = result[name][:, :, :, audit.RHO.index(50), :]
            np.testing.assert_array_equal(exact[0], exact[1])

    def test_reject_changed_grid_and_incorrect_rates(self):
        grid = synthetic_grid()
        for key in ("laws", "rho", *audit.METRICS):
            with self.subTest(key=key):
                bad = grid[key].copy()
                if key in ("laws", "rho"):
                    bad.flat[0], bad.flat[1] = bad.flat[1], bad.flat[0]
                else:
                    bad.flat[0] -= 2e-12
                with self.assertRaises(ValueError):
                    audit.verify({**grid, key: bad})
        with self.assertRaises(ValueError):
            audit.verify({**grid, "told": grid["told"][..., 0]})
        grid["constant"].flat[-1] = np.nan
        with self.assertRaises(ValueError):
            audit.verify(grid)

    def test_reject_malformed_laws(self):
        for law, rho, axis in (
            ((100, 0, 0), 50, 0),
            ((20, 30, 0, 0), 10, 0),
            ((100, -1, 1, 0), 10, 0),
            ((100, 0, 0, 0), 101, 0),
            ((100, 0, 0, 0), 50, 2),
        ):
            with self.assertRaises(ValueError):
                audit.enumerate_scores(law, rho, axis)
