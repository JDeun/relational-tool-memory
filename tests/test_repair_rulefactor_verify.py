import unittest

import numpy as np
import rtm_repair_rulefactor_verify as v


class Audit(unittest.TestCase):
    def test_agreement(self):
        rng = np.random.default_rng(7347)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        idx = rng.permutation(idx)
        score = rng.choice([0.0, 1.0, -0.8, 1e-14], size=(4, 4, 2, 128, 5))
        choices = rng.integers(4, size=16)
        v.compare(
            v.reduce_votes(idx, choices, score), v.s.integrate(idx, choices, score)
        )

    def test_shared(self):
        d = v.p.inputs()
        f = v.p.policy(d)
        v.shared(d, f)
        self.assertLessEqual(v.verify(d, f), 1e-12)
        f["score"][0, 0, 0, 0, 3] += 0.1
        with self.assertRaises(AssertionError):
            v.shared(d, f)
