import unittest

import numpy as np
import rtm_context_gate as gate


class TestGate(unittest.TestCase):
    def setUp(self):
        self.q = np.random.default_rng(8712).uniform(size=(2, 2, len(gate.ARMS), 48))
        self.y = np.tile([1, 1, 0, 0], 12)

    def test_baseline_and_limits(self):
        z, mask, order = gate.decide(self.q, 0, 0)
        np.testing.assert_array_equal(
            z, np.broadcast_to(self.q[..., gate.BASE : gate.BASE + 1, :], z.shape)
        )
        for x in np.ndindex(2, 2):
            np.testing.assert_array_equal(
                mask[x], gate.source.plan.pred.policy.purchase(z[x])
            )
        np.testing.assert_array_equal(mask, np.argsort(order, axis=-1) < 12)
        s = gate.choose(self.q, self.y)
        np.testing.assert_array_equal(s["selected"][:, gate.BASE], np.zeros((2, 2)))
        for w, l in ((-1, 0), (1, 1.01)):
            with self.assertRaises(ValueError):
                gate.decide(self.q, w, l)

    def test_independent_search(self):
        values = gate.choose(self.q, self.y)
        w, l = values["selected"].transpose(2, 0, 1)
        z, m, _ = gate.decide(self.q, w, l)
        self.assertTrue((m.sum(-1) == 12).all())
        err = np.where(m, 0.04, (z - self.y) ** 2).mean(-1)
        np.testing.assert_allclose(
            0.75 * err[0] + 0.25 * err[1], values["objective"].min(-1)
        )
        tied = np.full_like(self.q, 0.5)
        np.testing.assert_array_equal(
            gate.choose(tied, self.y)["choice"], np.zeros_like(w)
        )
        tied[:, :, 0, 3] = 0.9
        _, _, order = gate.decide(tied, 0, 0.25)
        self.assertTrue((order[:, :, 0, 0] == 3).all())
