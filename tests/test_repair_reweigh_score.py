import unittest

import numpy as np
import rtm_repair_reweigh_score as s
from rtm_repair_reweigh_counts import reduce_votes
from rtm_repair_reweigh_review import route


class Score(unittest.TestCase):
    def test_independent_paths(self):
        rng = np.random.default_rng(7274)
        shape = s.p.prev.PATH
        _, use, stages = route(
            rng.dirichlet(np.ones(4), size=shape), rng.integers(4, size=shape)
        )
        votes = rng.integers(-1, 2, (2, 13, 128, 83), dtype=np.int8)
        mass = rng.dirichlet(np.ones(17), size=(5, 5))
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        r = s.integrate(
            idx,
            {
                "use": use,
                "stages": stages,
                "raw": votes,
                "passed": np.ones(2, bool),
                "calls": np.ones(shape),
            },
            mass,
        )
        g, e = reduce_votes(idx, stages, votes, mass)
        np.testing.assert_allclose(r["group"], g, atol=1e-12)
        np.testing.assert_allclose(r["effects"], e, atol=1e-12)
        self.assertAlmostEqual(float(r["inspections"]), 48)

    def test_gate(self):
        g = np.full((8, 2, 170), 0.6)
        g[..., 0] = 0.63
        self.assertTrue(s.summarize(g, np.ones(2, bool))["both"])
        self.assertFalse(s.summarize(g, np.array([False, True]))["both"])
        for i in (6, 86, 87, 88, 168, 169):
            x = g.copy()
            x[:, 0, i] = 0.63
            x[0, 0, i] = 0
            self.assertFalse(s.summarize(x, np.ones(2, bool))["both"])
