import unittest

import numpy as np
import rtm_repair_memodaydory_silverfenlinnet as z


class TestSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = z.y.fit(153856001, n=128)[0]

    def test_branches(self):
        p, _, plan, r, _ = self.model.base
        n = 256
        _tags, stream, _ = z.y.scenario(153856002, n, 9)
        t = next(stream)
        _log, idx = z.b.prefix(t, plan)
        prior = np.tile(r.ravel(), (n, 1))
        policy, gains, end, obs = z.requests(t, plan, idx, prior, p)
        self.assertTrue(np.all(abs(gains[obs == 2]) < 1.0e-12))
        values = z.outcomes(t, plan, idx, policy, end)
        np.testing.assert_array_equal(values["passive"], end[0])
        for u, v in zip(
            z.m.normalize(values["coin"], prior), z.m.normalize(values["memory"], prior)
        ):
            mask = t.coins[5][:, 1]
            np.testing.assert_allclose(u[mask], v[mask], atol=1e-12)

    def test_counts(self):
        for k in [1, 4, 6, 9]:
            row = z.trial(153856010 + k, k, self.model, 96)
            self.assertEqual(sum(row["types"]), 96)
            self.assertEqual(sum(row["identification"]["memory"][1:]), 0)

    def test_zero(self):
        p, _, plan, _r, _ = self.model.base
        _, stream, _ = z.y.scenario(153856003, 128, 3)
        t = next(stream)
        _, idx = z.b.prefix(t, plan)
        prior = np.zeros((128, 9))
        prior[:, 4] = 1.0
        _, g, _, _ = z.requests(t, plan, idx, prior, p)
        np.testing.assert_allclose(g, 0, atol=2e-13)
