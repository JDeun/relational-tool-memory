import unittest

import numpy as np
import rtm_repair_pairspan_score as s
from rtm_repair_pairspan_policy import route
from rtm_repair_queryfit_counts import reduce_votes


class Score(unittest.TestCase):
    def test_independent_paths(self):
        rng = np.random.default_rng(7316)
        shape = s.p.prev.PATH
        _, use, stages = route(
            rng.dirichlet(np.ones(4), size=shape), rng.integers(4, size=shape)
        )
        votes = rng.integers(-1, 2, (2, 21, 128, 245), dtype=np.int8)
        mass = rng.dirichlet(np.ones(17), size=(5, 5))
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        f = {
            "use": use,
            "stages": stages,
            "raw": votes,
            "passed": np.ones(2, bool),
            "calls": np.ones(shape, dtype=int),
        }
        r = s.integrate(idx, f, mass)
        for k, v in reduce_votes(idx, f, mass).items():
            np.testing.assert_allclose(r[k], v, atol=1e-12)
        self.assertAlmostEqual(float(r["inspections"]), 48)

    def test_gate(self):
        g = np.full((8, 2, 252), 0.6)
        g[..., 0] = 0.63
        self.assertTrue(s.summarize(g, np.ones(2, bool))["both"])
        self.assertFalse(s.summarize(g, np.array([False, True]))["both"])
        for i in (4, 5, 6, 7, 8, 88, 89, 169, 170, 250, 251):
            x = g.copy()
            x[:, 0, i] = 0.63
            x[0, 0, i] = 0
            self.assertFalse(s.summarize(x, np.ones(2, bool))["both"])
