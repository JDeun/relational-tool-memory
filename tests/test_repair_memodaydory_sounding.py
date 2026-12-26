"""Hand-built two-key, three-value GDP examples only."""

import math
import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memodaydory_sounding as sounding


class Sounding(unittest.TestCase):
    def test_hand_calculation(self):
        cert = sounding.certificate(2, 3)
        self.assertEqual((cert["initialNoops"], cert["writeTokens"]), (1, 1))
        c = float(Fraction(cert["cFraction"]))
        hi = 0.08 / math.sqrt(1.01 + 0.03**2)
        lo = 0.08 / math.sqrt(1.01 + 5 * 0.03**2)
        self.assertLess(lo, c)
        self.assertLess(c, hi)
        self.assertAlmostEqual(
            cert["maxWriteNorm"], math.sqrt(c * c + 2 * 0.03**2) / 0.95
        )
        signs = np.array([[1, -1], [-1, 1]])
        for dt, tol in ((np.float64, 1e-15), (np.float32, 1e-7)):
            state, err = sounding.write(signs, dt)
            self.assertLess(err, tol)
            before = state.copy()
            scores = sounding.read(state)
            np.testing.assert_array_equal(state, before)
            self.assertEqual(scores.dtype, dt)
            np.testing.assert_allclose(
                scores, np.where(signs == 1, hi, lo) - c, rtol=0, atol=tol
            )
            np.testing.assert_array_equal(np.sign(scores), signs)
            for mode, score in (
                ("fixed", 0.08 - c),
                ("projected", 0.08 / math.sqrt(1.01) - c),
            ):
                np.testing.assert_allclose(
                    sounding.read(state, mode), score, rtol=0, atol=tol
                )

    def test_two_extremes(self):
        pos = np.array([[1, 1], [1, 1]])
        out = sounding.evaluate({"positive": pos, "negative": -pos}, np.float64)
        self.assertEqual(out["reads"], 8)
        self.assertEqual(out["signErrors"], 0)
        self.assertGreater(out["minSignedMargin"], 0)
        for row in out["controls"].values():
            self.assertFalse(row["distinguishesExtremes"])
            self.assertEqual(row["pairs"], 4)
