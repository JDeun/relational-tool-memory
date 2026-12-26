import unittest

import numpy as np
import rtm_repair_guardedit_verify as v


class Regions(unittest.TestCase):
    def test_verification(self):
        q = np.random.default_rng(7200).uniform(size=(4, 16))
        q[:, :2] = [0, 1]
        post = np.full((17, 5), 0.2)
        post[:5] = np.eye(5)
        m = np.tile(
            v.p.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (1, 1, 1, 16),
        )
        f = v.p.decide(q, post, m)
        v.replay(q, post, f)
        f["support"].flat[0] += 0.01
        with self.assertRaisesRegex(ValueError, "mass"):
            v.replay(q, post, f)

    def test_counts(self):
        rng = np.random.default_rng(7200)
        counts = {"mean": rng.random((5, 5, 2, 3, 68)), "wrong": rng.random((5, 5, 3))}
        passed = np.ones(2, bool)
        v.compare(
            {**counts, **v.score.compare(counts["mean"], counts["wrong"], passed)},
            v.evaluate(counts, passed),
        )
