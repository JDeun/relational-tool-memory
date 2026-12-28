import unittest

import numpy as np
import rtm_repair_memodaydory_mottledrail as m


class Change(unittest.TestCase):
    def test_paths(self):
        rng = np.random.default_rng(85999001)
        models = m.p.hypotheses(m.p.train(rng))
        left, right = [
            m.likelihood(models, m.p.log(m.p.draw(rng, 24, i))) for i in (1, 0)
        ]
        prior = m.f.PRIOR
        mass = (np.diag(prior) + prior[:, None] * prior[None, :]) / 2
        joint = mass * np.exp(left.sum(0)[:, None] + right.sum(0)[None])
        np.testing.assert_allclose(m.update(left, right), joint.sum(0) / joint.sum())
        np.testing.assert_allclose(
            m.update(left, right, 1), m.normalize(np.log(prior) + right.sum(0))
        )
