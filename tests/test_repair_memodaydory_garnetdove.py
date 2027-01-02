import unittest

import numpy as np
import rtm_repair_memodaydory_garnetdove as r


class Pending(unittest.TestCase):
    def test_all(self):
        rng = np.random.default_rng(80599001)
        net = r.d.model(np.ones(16) / 16, [0.66, 0.5])
        s = r.d.norm(rng.random((10, len(net.prior))))
        t = r.e.moments(s, r.e.matrix(net))
        for plan in (r.f.fixed(len(s), 2, 5), r.e.choose(r.e.grid(t), True)):
            a = r.compress(t, plan)
            for y in r.e.Y:
                for z in r.e.Y:
                    response = np.full(len(s), y)
                    last = np.full(len(s), z)
                    ledger = (plan.first, response, plan.branches[:, 1 + y], last)
                    expected = r.f.posterior(net, s, ledger) @ net.target
                    np.testing.assert_allclose(
                        r.read(r.next_state(a, response), last), expected, atol=1.0e-11
                    )

    def test_count(self):
        plan = r.e.Plan(np.zeros(3, int), np.array([[2, 2, 2], [2, 2, 4], [2, 3, 4]]))
        self.assertEqual(r.nchoices(plan).tolist(), [1, 2, 3])
