import unittest

import numpy as np
import rtm_repair_memodaydory_azurewarbler as m


class Mixture(unittest.TestCase):
    def test_revise(self):
        rng = np.random.default_rng(97399001)
        prior = rng.dirichlet(np.ones(81))
        bank = m.hypotheses(prior)
        np.testing.assert_allclose(bank.sum(-1), [0.55, 0.15, 0.15, 0.15])
        data = rng.uniform(0.004, 0.02, (24, 81))
        got = m.revise(bank, data)
        np.testing.assert_allclose(
            m.revise(m.revise(bank, data[:10]), data[10:]), got, rtol=1e-11
        )
        np.testing.assert_allclose(
            got.sum(0), m.o.advance(bank.sum(0), data, 0.0), rtol=1e-11
        )

    def test_no_disagreement(self):
        rng = np.random.default_rng(97399002)
        net, _ = m.a.train(rng)
        v, _ = m.a.draw(rng, 16, m.a.links(rng), 1)
        event = m.a.start(rng, v)
        self.assertLess(float(m.bonus(net, event, np.ones((16, 16)) / 16).max()), 1e-12)
