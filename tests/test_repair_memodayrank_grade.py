"""R8575 synthetic delivery contrasts and independent cell recount."""

import unittest

import numpy as np
from rtm_repair_memodayrank_grade import grade, recount
from rtm_repair_memodayscope_grade import grade as original


def _fixture():
    p = np.random.default_rng(24).permutation(256)
    days = np.arange(32) % 8
    pairs = np.stack((days, (days + 5) % 8), axis=1)
    target = pairs[:, np.isin(p % 4, (1, 2)).astype(int)].T
    pred = np.broadcast_to((target + 1) % 8, (2, 3, 22, 256, 32)).copy()
    pred[:, :, 0] = target
    return pred, pairs, p, target


def _both(pred, pairs, p):
    first, second = grade(pred, pairs, p), recount(pred, pairs, p)
    assert first.keys() == second.keys()
    for name, value in first.items():
        np.testing.assert_array_equal(value, second[name], strict=True, err_msg=name)
    return first


class RankGradeTest(unittest.TestCase):
    def test_shuffled_multiseed_replay_and_existing_denominators(self):
        pred, pairs, p, target = _fixture()
        mask = np.random.default_rng(333).random(pred.shape) < 0.4
        pred = np.where(mask, target, pred)
        result = _both(pred, pairs, p)
        old = original(pred[:, :, :18], pairs, p)
        np.testing.assert_array_equal(result["target"], target)
        self.assertEqual(set(result), set(old))
        for name in ("rate", "bySeed", "byPolicy", "byLanguage"):
            self.assertEqual(result[name].shape[-1], 22)
            np.testing.assert_array_equal(result[name][..., :18], old[name])
        self.assertEqual(result["interval"].shape, (2, 2, 9, 2))
        self.assertEqual(result["passed"].shape, (2, 2, 9))

    def test_crossed_reselection_and_new_contrasts(self):
        pred, pairs, perm, target = _fixture()
        # The added reader specializes in orders and old arm 10 in families.
        pred[:, :, 19, :, :16] = target[:, :16]
        pred[:, :, 10][:, :, perm < 128] = target[perm < 128]
        pred[:, :, 3] = pairs[:, 0]
        pred[:, :, 3][:, :, perm < 64] = target[perm < 64]
        for i, arm in enumerate((1, 2, 11, 12, 13, 18, 20), start=1):
            pred[:, :, arm, :, :i] = target[:, :i]
        pred[:, :, 14:18] = target
        pred[:, :, 21] = target
        result = _both(pred, pairs, perm)
        draw = np.random.default_rng(857503).integers(32, size=(4096, 2, 32))
        order = (draw[:, 1] < 16).mean(axis=1)
        pair = np.maximum(order, (draw[:, 0] < 16).mean(axis=1))
        overall = np.maximum(pair, (1 + (draw[:, 0] < 8).mean(axis=1)) / 2)
        for m, best in enumerate((overall, pair)):
            expected = [1, 2, 20 if m == 0 else 16, 3, 4, 5, 6, 16, 7]
            np.testing.assert_allclose(
                result["delta"][0, m], 1 - np.array(expected) / 32
            )
            for col, ref in ((2, best), (7, order)):
                np.testing.assert_allclose(
                    result["interval"][1, m, col], np.quantile(1 - ref, [0.025, 0.975])
                )
        np.testing.assert_array_equal(result["eligible"], [True, True])

    def test_positive_interval_and_effect_required_for_added_arms(self):
        pred, pairs, p, target = _fixture()
        pred[0, :, 18][:, p >= 8] = target[p >= 8]
        pred[1, :, 20] = target
        for order in range(32):
            row = p == order * 8
            pred[1, :, 20][:, row, order] = (target[row, order] + 1) % 8
        result = _both(pred, pairs, p)
        self.assertEqual(result["delta"][0, 1, 6], 1 / 32)
        self.assertEqual(result["interval"][0, 1, 6, 0], 0)
        self.assertEqual(result["delta"][1, 1, 8], 1 / 128)
        self.assertGreater(result["interval"][1, 1, 8, 0], 0)
        np.testing.assert_array_equal(result["eligible"], [False, False])

    def test_invalid_panel(self):
        pred, pairs, p, _ = _fixture()
        for f in (grade, recount):
            for args in (
                (pred[:, :, :18], pairs, p),
                (pred, pairs[:, [0, 0]], p),
                (pred, pairs, p % 255),
                (pred, pairs.astype(float), p),
                (pred + 8, pairs, p),
            ):
                with self.assertRaises(ValueError):
                    f(*args)


if __name__ == "__main__":
    unittest.main()
