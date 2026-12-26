"""R1861. Verify the regret cap and tie rules for a three-way intervention."""

import unittest

import numpy as np
import rtm_carry_probe_allowance as study


class Allowance(unittest.TestCase):
    def test_choice(self):
        v = np.array(
            [[0.004, 0.0038, 0.0037], [0.004, 0.0038, 0.0037], [0.0, 0.0, 0.0]]
        )
        info = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 2.0], [1.0, 1.0, 0.0]])
        control, limited = study.select(v, info)
        np.testing.assert_array_equal(limited, [[0, 1, 0], [1, 0, 0], [0.5, 0.5, 0]])
        self.assertLessEqual(((control - limited) * v).sum(-1).max(), study.LIMIT)

    def test_risk(self):
        p = (
            np.random.default_rng(186101)
            .dirichlet(np.ones(12), 10)
            .reshape(10, 2, 3, 2)
        )
        joint = p.sum(-2)
        before = joint[..., 1].sum(-1)
        after = joint[..., 1] / joint.sum(-1)
        goal = before * (1 - before) - (joint.sum(-1) * after * (1 - after)).sum(-1)
        np.testing.assert_allclose(study.value(p), goal, atol=1e-12, rtol=0)
