import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_limit as m


class TestLimit(unittest.TestCase):
    def test_constant_rates(self):
        for r in (0, 0.125, 0.35, 0.5):
            paths, joint, mass, p, *_ = m.prev.exact_law(r)
            v = m.analyze(np.stack([paths] * 3), np.stack([joint] * 3))
            np.testing.assert_allclose(p, v["coupling"], atol=1e-12)
            np.testing.assert_allclose(v["knownRate"], v["minimum"] @ mass)
            np.testing.assert_allclose(v["posterior"], 1 / 3)

    def test_mixture_conditioning(self):
        paths, joint, _, p, *_ = map(
            np.stack, zip(*(m.prev.exact_law(r) for r in m.prev.RATES), strict=True)
        )
        v = m.analyze(paths, joint)
        self.assertGreater(abs(v["coupling"] - p.mean(0)).max(), 0.001)
        np.testing.assert_allclose(
            (p.T * v["posterior"]).sum(-1), v["coupling"], atol=1e-12
        )
        np.testing.assert_allclose(v["branch"].sum(-1), 2 / 3)
        self.assertTrue((v["minimum"] < 0.25).any())

    def test_all_independent(self):
        risk, post, branch = m.optimize(np.full((64, 12), 1 / 768))
        np.testing.assert_allclose(risk[:, 0], 0.25)
        np.testing.assert_allclose(risk[:, 1], 2 / 9 + 0.04)
        np.testing.assert_allclose(post[:, 1, 0], 1 / 6)
        np.testing.assert_allclose(branch[:, 1, 1], 1 / 6)

    def test_unknown_history(self):
        with self.assertRaises(ValueError):
            m.mixtures(np.zeros((3, 16, 64)))
        with self.assertRaises(ValueError):
            m.optimize(np.zeros((64, 12)))
