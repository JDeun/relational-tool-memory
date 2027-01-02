"""Synthetic exact mixtures and Holm correction families for separate slots."""

import unittest

import numpy as np
import rtm_repair_memoseparate_score as s


def _example():
    v = np.zeros((2, 3, 64, 2, 2, 2, 17), dtype=np.int8)
    v[:, 0, ..., 0] = 1 - 2 * np.arange(2)
    v[:, 2, ..., 0] = 1 - 2 * np.arange(2)[:, None]
    z = {"vote": v, "rates": s.p.RATES.copy(), "mix": s.p.mix()}
    return z, [{"control": np.zeros((3, 2, 120, 4))} for _ in range(2)]


class Comparisons(unittest.TestCase):
    def test_families(self):
        z, raw = _example()
        y = s.evaluate(z, raw)
        self.assertEqual(y["groups"].shape, (2, 16, 5, 17))
        old, recent = z["rates"].T
        first, neutral, last = z["mix"].T
        expected = first * (1 - recent) + 0.5 * neutral + last * (1 - old)
        np.testing.assert_allclose(y["groups"][0, 0, :, 0], expected)
        np.testing.assert_allclose(y["groups"][..., 1:], 0.5)
        for key, delta, n in (
            ("adjusted", "gain", 2),
            ("againstDirect", "lead", 9),
            ("againstDiagnostic", "diagnostic", 5),
        ):
            self.assertEqual(y[key].shape, (2, n))
            np.testing.assert_allclose(y[key], 2 * n * 2 / 65536)
            np.testing.assert_allclose(y[delta], expected.mean() - 0.5)
        np.testing.assert_array_equal(y["superior"], True)

    def test_vetoes(self):
        z, raw = _example()
        v = z["vote"]
        v[0, ..., 10] = v[0, ..., 0]
        v[1, ..., 13] = v[1, ..., 0]
        y = s.evaluate(z, raw)
        np.testing.assert_array_equal(y["keep"], [False, True])
        np.testing.assert_array_equal(y["directPass"], [True, False])
        np.testing.assert_array_equal(y["superior"], False)
        self.assertEqual(y["adjusted"][0, 1], 1)
        self.assertEqual(y["againstDirect"][1, -1], 1)

    def test_diagnostics_and_preservation(self):
        z, raw = _example()
        z["vote"][..., 16] = z["vote"][..., 0]
        raw[0]["control"][2, 1, :6, 3] = 1
        raw[1]["control"][0, 0, :7, 3] = 1
        y = s.evaluate(z, raw)
        np.testing.assert_array_equal(y["againstDiagnostic"][:, -1], 1)
        np.testing.assert_array_equal(y["directPass"], True)
        for key in ("preserved", "keep", "superior"):
            np.testing.assert_array_equal(y[key], [True, False])
        raw[0]["control"][1, 0, :, 1] = 0.021
        raw[1]["control"].fill(0)
        raw[1]["control"][2, 0, 0, 0] = 1e-12
        np.testing.assert_array_equal(s.evaluate(z, raw)["preserved"], False)

    def test_tampering(self):
        z, raw = _example()
        z["vote"][0, 0, 0, 0, 0, 0, 9] = 1
        with self.assertRaises(AssertionError):
            s.evaluate(z, raw)
        z["vote"][0, 0, 0, 0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            s.evaluate(z, raw)
