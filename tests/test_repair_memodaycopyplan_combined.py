"""Synthetic validation of optimal probe planning and paired counts."""

import unittest

import numpy as np
import rtm_repair_memodaycopyplan_data as plan
from rtm_repair_memodaycopyplan_exact import check
from rtm_repair_memodaycopyplan_policy import encode
from rtm_repair_memodaycopyplan_score import evaluate
from rtm_repair_memodaytrustscale_counts import contexts


class Plan(unittest.TestCase):
    def test_optimal(self):
        p = plan.report()[1]
        expected = check(p["states"], p["actions"], p["posterior"])
        np.testing.assert_allclose(expected, p["expected"], rtol=0, atol=1e-13)
        s = expected.mean(1)
        self.assertEqual(s[:, 0].argmax(), 1)
        self.assertEqual(s[:, 1].argmin(), 2)
        for row in p["states"].tolist():
            if plan.old._spent(row) == 8:
                continue
            for a in range(3):
                if a == 0 or row[a - 1]:
                    self.assertEqual(sum(p for p, _ in plan.branches(tuple(row), a)), 1)

    def test_same_replies(self):
        shape = (2, 3, 2, 4, 3)
        old = np.ones((2, 32), np.int8)
        sites = np.broadcast_to(np.repeat(np.arange(4), 2), (*shape, 8))
        replies = np.ones_like(sites, np.int8)
        p = np.full((*shape, 32), 0.5)
        np.testing.assert_array_equal(encode(old, sites, replies, p), 22)
        replies[..., 0] = -1
        self.assertTrue((encode(old, sites, replies, p) < 18).all())
        p.fill(1.1)
        with self.assertRaises(ValueError):
            encode(old, sites, replies, p)

    def test_compare(self):
        rng = np.random.default_rng(34)
        ix = rng.integers(27, size=(5, 3, 2, 4, 3, 32), dtype=np.uint8)
        ix[:, :, :, 2:] = ix[:, :, :, :2]
        scores = rng.standard_normal((2, 7, 3, 9, 16, 16), dtype=np.float32)
        truth = rng.choice([-1, 1], size=(5, 2, 32))
        labels = rng.integers(2, size=(16, 16, 2))
        vals = evaluate(scores, ix, truth, labels)
        for j in range(3):
            rep = np.stack([ix[..., j, :]] * 6)
            np.testing.assert_array_equal(
                vals[:, :, j], contexts(scores, rep, truth, labels)[:, :, :7]
            )
        ix[:, :, :, 3] = (ix[:, :, :, 3] + 1) % 27
        with self.assertRaises(ValueError):
            evaluate(scores, ix, truth, labels)
