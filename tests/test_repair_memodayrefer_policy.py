"""Check mask-only effects, tie handling and the limit on accuracy gains."""

import unittest

import numpy as np
from rtm_repair_memodayrefer_policy import allocate, apply
from rtm_repair_memodayrefer_score import bound
from rtm_repair_memodayrefer_verify import ordered


class Rechecking(unittest.TestCase):
    def test_selection_before_rereading(self):
        rng = np.random.default_rng(863001)
        raw = {"logits": rng.normal(size=(3, 2, 256, 8)).astype(np.float32)}
        m = raw["logits"][..., 0] - raw["logits"][..., 1]
        margin = m[:, 0] - m[:, 1]
        score = rng.normal(size=(3, 3, 256, 7))
        score[0, 0, :8] = 0
        mask = allocate(margin, score)
        a, dis = ordered(raw, score)
        np.testing.assert_array_equal(a, mask)
        np.testing.assert_array_equal(np.where(mask[1, 1, :8])[0], [0, 1])
        np.testing.assert_array_equal(
            dis, ((margin >= 0) != (score[0, 0, :, :3].T >= 0)).sum(-1)
        )
        for k in (0, 1, 2, 3, 4, 5, 7):
            self.assertTrue((mask[:, k].reshape(3, 32, 8).sum(-1) == 2).all())
        pred = rng.integers(0, 8, (3, 22, 256, 32))
        old = apply(pred, mask)
        pred[:, 16][~mask[:, 0]] ^= 1
        np.testing.assert_array_equal(old[:, 0], apply(pred, mask)[:, 0])

    def test_bound_tight_with_disjoint_replacements(self):
        # Each of the four changes per queue helps, two in each direction.
        v = np.arange(256) % 8
        score = np.zeros((3, 3, 256, 7))
        score[0, 0, :, :3] = abs(v[:, None] - 2.5)
        mask = allocate(np.tile(v, (3, 1)), score)
        pred = np.zeros((3, 22, 256, 32), np.int64)
        pred[:, 16] = 1
        y = apply(pred, mask)
        stats = bound(np.stack([mask] * 2), np.stack([y] * 2), y[0, 0])
        np.testing.assert_array_equal(stats["upper"], [0.5, 0.5])
        self.assertTrue((stats["affected"] == 4096).all())
        self.assertTrue((stats["fixed"] == 4096).all())
        y[:, 1, 7, 0] ^= 1
        with self.assertRaises(ValueError):
            bound(np.stack([mask] * 2), np.stack([y] * 2), y[0, 0])
