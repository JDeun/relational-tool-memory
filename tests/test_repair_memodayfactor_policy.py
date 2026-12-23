import unittest

import numpy as np
from rtm_repair_memodayfactor_data import unseen
from rtm_repair_memodayfactor_policy import apply, panel


class Matched(unittest.TestCase):
    def test_holdout(self):
        train = np.broadcast_to([0, 1], (64, 16, 2))
        future = unseen(train)
        keys = {
            (i // 8, (i // 2 + j) % 2, *pair)
            for i, rows in enumerate(future)
            for j, pair in enumerate(rows)
        }
        self.assertEqual(len(keys), 256)
        self.assertFalse(any((a, b) == (0, 1) for _, _, a, b in keys))

    def test_locked_heads(self):
        rng = np.random.default_rng(3)
        train = np.broadcast_to([2, 7], (64, 16, 2))
        offers = train[:, :4]
        tr = rng.normal(size=(64, 5, 16, 3))
        means = rng.normal(size=(3, 3))
        w = rng.normal(size=(3, 3, 8))
        raw = {
            "hidden": rng.normal(size=(4, 64, 7, 4, 3)),
            "scores": rng.normal(size=(4, 64, 7, 4, 8)),
        }
        pred, orig, contrast, joint = panel(raw, tr, train, offers, means, w)
        self.assertEqual(pred.shape, (4, 64, 7, 4))
        self.assertEqual(joint[0], 0)
        self.assertEqual(contrast.shape, (4, 64, 2, 2, 4))
        self.assertEqual(orig.shape, pred.shape)
        for k in range(4):
            np.testing.assert_array_equal(
                pred[k], apply(raw["hidden"][k], means, w, offers)
            )
        raw["hidden"][:, :, 2] *= -100
        np.testing.assert_array_equal(
            pred[:, :, 1], apply(raw["hidden"], means, w, offers)[:, :, 1]
        )
