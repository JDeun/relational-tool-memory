"""Synthetic checks of the two-probe forecast tree and information bounds."""

import unittest

import numpy as np
from rtm_repair_memomatrix_bayes import posterior
from rtm_repair_memomatrix_policy import ARMS, _store, freeze


class MatrixPolicyTest(unittest.TestCase):
    def test_shared_coin_is_identified_by_either_probe(self):
        a = np.zeros((2, 4, 8), dtype=int)
        h = np.ones((2, 8), dtype=int)
        logits = np.zeros((2, 2, 2, 5, 6, 7, 4), dtype=np.float32)
        logits[0, ..., 3] = 1000
        frozen = freeze(a, h, logits)
        p = frozen["p"]
        self.assertEqual(p.shape, (2, 2, 2, 5, 6, 11, 4))
        self.assertEqual(p.dtype, np.float32)
        np.testing.assert_array_equal(frozen["probe"], 0)
        np.testing.assert_array_equal(frozen["mass"][..., :2], 0.5)
        np.testing.assert_array_equal(frozen["mass"][..., 2:], 0)
        np.testing.assert_array_equal(frozen["ceiling"], [[0.5, 1], [0.5, 1]])
        np.testing.assert_array_equal(p[0, ..., :7, 3], 1)
        np.testing.assert_array_equal(p[1, ..., :7, :], 0.25)
        np.testing.assert_array_equal(p[..., ARMS.index("oldCopy"), 1], 1)
        np.testing.assert_array_equal(p[..., ARMS.index("columnMode"), 0], 1)
        np.testing.assert_array_equal(p[..., ARMS.index("trainBayes"), :2], 0.5)
        for branch, day in ((1, 0), (2, 1)):
            np.testing.assert_array_equal(p[:, :, :, branch, :, 10, day], 1)
        for branch in (0, 3, 4):
            np.testing.assert_array_equal(p[:, :, :, branch, :, 10, :2], 0.5)

    def test_probe_selection_and_no_feedback_from_logits(self):
        rng = np.random.default_rng(106)
        a = rng.integers(4, size=(20, 4, 8))
        h = rng.integers(4, size=(20, 8))
        logits = rng.normal(size=(2, 20, 2, 5, 6, 7, 4))
        z = freeze(a, h, logits)
        swapped = freeze(a, h, logits[::-1])
        for key in ("mass", "ceiling", "probe"):
            np.testing.assert_array_equal(z[key], swapped[key])
        np.testing.assert_array_equal(z["p"], swapped["p"][::-1])
        np.testing.assert_array_equal(z["p"][..., :7, :].argmax(-1), logits.argmax(-1))

        def expected(probe, shared):
            prob, receipt = posterior(a, h, probe, shared)
            joint = prob[:, 1:] * receipt[:, :, None, None]
            return joint.max(-1).sum(1).mean(-1)

        fixed = np.zeros(len(a), dtype=int)
        best = expected(fixed + 1, False) > expected(fixed, False) + 1e-12
        self.assertEqual(set(z["probe"]), {0, 1})
        np.testing.assert_array_equal(z["probe"], best)
        np.testing.assert_allclose(
            z["ceiling"][:, 1],
            [expected(fixed, True).mean(), expected(best.astype(int), True).mean()],
        )

    def test_column_tie_and_rounding(self):
        a = np.broadcast_to(np.arange(3, -1, -1)[None, :, None], (1, 4, 8))
        h = np.zeros((1, 8), dtype=int)
        logits = np.zeros((2, 1, 2, 5, 6, 7, 4))
        logits[..., 1] = 1e-9
        z = freeze(a, h, logits)
        np.testing.assert_array_equal(z["p"][..., 8, 0], 1)
        np.testing.assert_array_equal(z["p"][..., :7, :].argmax(-1), 1)
        p = np.array([[0.3 - 1e-9, 0.3, 0.3, 0.1 + 1e-9]])
        packed = _store(p, p)
        self.assertEqual(packed.argmax(-1).item(), 1)
        self.assertEqual(packed[0, 1], packed[0, 2])
        self.assertLess(packed[0, 0], packed[0, 1])

    def test_invalid_forecasts(self):
        a = np.zeros((1, 4, 8), dtype=int)
        h = np.zeros((1, 8), dtype=int)
        logits = np.zeros((2, 1, 2, 5, 6, 7, 4))
        with self.assertRaises(ValueError):
            freeze(a, h, logits[..., :-1])
        logits.flat[-1] = np.nan
        with self.assertRaises(ValueError):
            freeze(a, h, logits)


if __name__ == "__main__":
    unittest.main()
