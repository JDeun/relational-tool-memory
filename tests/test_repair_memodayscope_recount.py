"""Independent fixtures for delivery scope verification."""

import unittest

import numpy as np
from rtm_repair_memodayscope_recount import recount


def _fixture():
    ids = np.random.default_rng(84).permutation(256)
    days = np.arange(32) % 8
    pairs = np.column_stack((days, (days + 5) % 8))
    personal = ids % 2 == ids // 2 % 2
    answer = np.where(personal[:, None], pairs[:, 0], pairs[:, 1])
    pred = np.broadcast_to((answer + 1) % 8, (2, 3, 18, 256, 32)).copy()
    pred[:, :, 0] = answer
    return pred, pairs, ids, answer


class ScopeRecountTest(unittest.TestCase):
    def test_policy_pairing_and_slices(self):
        pred, pairs, ids, answer = _fixture()
        # One seed always copies the first candidate. Another is wrong just
        # for Korean destination zero. The last gets each policy backwards.
        pred[1, 0, 0] = pairs[:, 0]
        mask = (ids // 4 % 2 == 1) & (ids % 2 == 0)
        pred[1, 1, 0, mask] = (answer[mask] + 1) % 8
        pred[1, 2, 0] = (answer + 1) % 8
        out = recount(pred, pairs, ids)
        np.testing.assert_array_equal(out["target"], answer, strict=True)
        np.testing.assert_allclose(
            out["bySeed"][1, :, :, 0], [[0.5, 0], [0.75, 0.75], [0, 0]]
        )
        np.testing.assert_allclose(out["rate"][1, :, 0], [5 / 12, 0.25])
        np.testing.assert_allclose(out["byLanguage"][1, :, 0], [0.5, 1 / 3])
        np.testing.assert_allclose(out["byPolicy"][1, :, 0], [7 / 12, 0.25])

    def test_cartesian_draws_and_best_direct(self):
        pred, pairs, ids, answer = _fixture()
        first = ids < 128
        pred[:, :, 1][:, :, first, :16] = answer[first, :16]
        pred[:, :, 3][:, :, first] = answer[first]
        pred[:, :, 10, :, :16] = answer[:, :16]
        pred[:, :, 14:] = answer
        out = recount(pred, pairs, ids)
        draws = np.random.default_rng(856803).integers(32, size=(4096, 2, 32))
        factors = (draws < 16).mean(axis=2)
        empirical = np.stack((1 - factors.prod(1), 1 - factors.max(1)), axis=1)
        expected = np.percentile(empirical, (2.5, 97.5), axis=0).T
        for model in range(2):
            for metric in range(2):
                np.testing.assert_allclose(
                    out["interval"][model, metric, [0, 2]], expected
                )
                np.testing.assert_allclose(
                    out["delta"][model, metric], [0.75, 1, 0.5, 1, 1, 1]
                )
        np.testing.assert_array_equal(out["eligible"], [True, True])

    def test_small_gaps_and_inconclusive_gaps(self):
        pred, pairs, ids, answer = _fixture()
        pred[0, :, 11][:, ids >= 8] = answer[ids >= 8]
        pred[1, :, 13] = answer
        for order in range(32):
            missing = ((ids // 8) == order) & (ids % 8 == 3)
            pred[1, :, 13][:, missing, order] = (answer[missing, order] + 1) % 8
        out = recount(pred, pairs, ids)
        self.assertEqual(out["delta"][0, 0, 3], 1 / 32)
        self.assertEqual(out["interval"][0, 0, 3, 0], 0)
        self.assertEqual(out["delta"][1, 0, 5], 1 / 256)
        self.assertGreater(out["interval"][1, 0, 5, 0], 0)
        np.testing.assert_array_equal(out["eligible"], [False, False])

    def test_invalid_domains(self):
        pred, pairs, ids, _ = _fixture()
        for bad in (
            (pred[:, :, :17], pairs, ids),
            (pred, pairs[:, [0, 0]], ids),
            (pred, pairs + 1, ids),
            (pred, pairs, ids % 255),
            (pred, pairs, ids.astype(float)),
        ):
            with self.assertRaises(ValueError):
                recount(*bad)


if __name__ == "__main__":
    unittest.main()
