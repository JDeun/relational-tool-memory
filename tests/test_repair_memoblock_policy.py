import unittest

import numpy as np
import rtm_repair_memoblock_policy as p
from test_repair_memoblock_verify import fixture
from test_repair_memofit_policy import panel


def sample():
    d, r = panel()
    u, v = fixture()
    d.update(u)
    for x, y in zip(r, v, strict=True):
        x.update(y, stressNativeError=np.zeros(48))
    ref = p.prior.policy(d, r)
    return d, r, p.policy(d, r, ref), ref


class GateTest(unittest.TestCase):
    def test_off(self):
        _d, raw, z, _ = sample()
        for r in raw:
            a = p.decisions(r, np.zeros(1024, bool))
            self.assertFalse(a[..., 0].any())
        self.assertEqual(z["tool"].shape, (2, 3, 1024))
        np.testing.assert_array_equal(z["open"][:, 2].sum(-1), 2)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            p.normalize(np.zeros((1, 2)))

    def test_individual(self):
        _, r, _, _ = sample()
        v = p.decisions(r[0], np.arange(1024) % 2 == 1)
        self.assertTrue(v[..., 0].any())
