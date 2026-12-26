"""Synthetic audit mixtures, separate Holm families and prompt safeguards."""

import unittest

import numpy as np
import rtm_repair_memoparallel_score as s


def _example():
    vote = np.zeros((2, 3, 64, 2, 2, 2, 9), dtype=np.int8)
    # Rely on the less error-prone source under each asymmetric profile.
    # The neutral internal reader and all other readers abstain.
    vote[:, 0, ..., 0] = 1 - 2 * np.arange(2)
    vote[:, 2, ..., 0] = 1 - 2 * np.arange(2)[:, None]
    z = {"vote": vote, "mix": s.p.mix(), "rates": s.p.RATES.copy()}
    return z, [{"control": np.zeros((3, 2, 120, 4))} for _ in range(2)]


class TestParallelScore(unittest.TestCase):
    def test_mixture_and_holm(self):
        z, raw = _example()
        y = s.evaluate(z, raw)
        self.assertEqual(y["groups"].shape, (2, 16, 5, 10))
        self.assertEqual(y["summary"].shape, (2, 10))
        old, recent = z["rates"].T
        first, neutral, last = z["mix"].T
        expected = first * (1 - recent) + 0.5 * neutral + last * (1 - old)
        np.testing.assert_allclose(y["groups"][1, 15, :, 0], expected)
        np.testing.assert_allclose(y["groups"][..., 1:], 0.5)
        np.testing.assert_allclose(y["summary"][:, 0], expected.mean())
        np.testing.assert_array_equal(y["keep"], True)
        np.testing.assert_array_equal(y["superior"], True)
        for name, count in (("adjusted", 2), ("againstDirect", 7)):
            self.assertEqual(y[name].shape, (2, count))
            np.testing.assert_allclose(y[name], 2 * count * 2 / 65536)

    def test_neutral_and_ridge_vetoes(self):
        z, raw = _example()
        z["vote"][0, ..., 0] = 1 - 2 * np.arange(2)
        z["vote"][1, ..., 8] = z["vote"][1, ..., 0]
        y = s.evaluate(z, raw)
        np.testing.assert_array_equal(y["keep"], [False, True])
        np.testing.assert_array_equal(y["superior"], False)
        np.testing.assert_array_equal(y["directPass"], [True, False])
        self.assertEqual(y["adjusted"][0, 0], 1)
        self.assertEqual(y["againstDirect"][1, -1], 1)

    def test_preservation_by_profile_and_display(self):
        z, raw = _example()
        raw[0]["control"][0, 1, :6, 3] = 1
        raw[1]["control"][2, 0, :7, 3] = 1
        y = s.evaluate(z, raw)
        self.assertEqual(y["changed"].shape, (2, 3, 2))
        np.testing.assert_array_equal(y["preserved"], [True, False])
        np.testing.assert_array_equal(y["superior"], [True, False])
        raw[0]["control"][1, 1, :, 1] = 0.021
        raw[1]["control"].fill(0)
        raw[1]["control"][2, 0, 0, 0] = 1e-12
        y = s.evaluate(z, raw)
        self.assertEqual(y["kl"].shape, (2, 3, 2))
        np.testing.assert_array_equal(y["preserved"], False)
        np.testing.assert_array_equal(y["keep"], False)

    def test_reject_tampering(self):
        z, raw = _example()
        z["mix"][2] = z["mix"][2, ::-1]
        with self.assertRaises(AssertionError):
            s.evaluate(z, raw)
        z, raw = _example()
        z["vote"].flat[0] = 2
        with self.assertRaises(ValueError):
            s.evaluate(z, raw)
