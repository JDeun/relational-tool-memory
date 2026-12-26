import unittest

import numpy as np
import rtm_repair_originprobe_score as s
from rtm_repair_originprobe_counts import reduce_votes


class Scores(unittest.TestCase):
    def test_integral(self):
        rng = np.random.default_rng(7328)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        idx = rng.permutation(idx)
        state = rng.integers(4, size=(16, 4, 2, 2, 16, 8))
        raw = rng.integers(-1, 2, (2, 4, 128, 250), dtype=np.int8)
        y = s.integrate(
            idx,
            {
                "state": state,
                "raw": raw,
                "passed": np.ones(2, bool),
                "law": s.p.peer.fit()[0],
            },
        )
        for m, row in enumerate(raw):
            for k, item in reduce_votes(idx, row, state).items():
                np.testing.assert_allclose(
                    y[k][m] if k == "groups" else y[k], item, rtol=0, atol=1e-12
                )

    def test_gates(self):
        g = np.full((2, 4, 8, 8, 250), 0.5)
        g[:, :, :, 0, 2] = 0.52
        g[:, :, :, 0, 3] = 0.54

        def score():
            return s.summarize(g, np.ones(2, bool))

        self.assertTrue(score()["trust"].all())
        self.assertTrue(score()["internal"].all())
        g[:, 1, :, 0, 2] = 0.489
        self.assertFalse(score()["trust"].any())
        g[:, 0, :, 0, 248] = 0.65
        self.assertFalse(score()["internal"].all())
