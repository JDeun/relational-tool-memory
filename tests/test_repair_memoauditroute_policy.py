import unittest

import numpy as np
import rtm_repair_memoauditroute_policy as p
from rtm_repair_memoauditroute_replay import replay
from test_repair_memodispute_policy import p as reader
from test_repair_memodispute_policy import synthetic


class Audit(unittest.TestCase):
    def test_simulated(self):
        for s in (0, 1):
            audit, index, error, state = p.world(s)
            self.assertEqual(error.shape, (8192,))
            self.assertEqual(state.shape, (32, 32))
            np.testing.assert_equal(
                np.sort(index.reshape(64, 128)), np.tile(np.arange(128), (64, 1))
            )
            x, g = p.filter_source(audit)
            y, h = replay(audit)
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)
            np.testing.assert_equal(h, g)
            audit[:, 6:] = ~audit[:, 6:]
            np.testing.assert_equal(p.filter_source(audit)[1][:, :6], g[:, :6])

    def test_abstain(self):
        d, x, m = synthetic()
        a = reader.decode(d, x, m)["actions"]
        b = p.before(d, x)
        t = p.table(a, b)
        self.assertEqual(t.shape, (128, 3, 8, 26))
        np.testing.assert_equal(t[:, 0, :, 2:], b)
        np.testing.assert_equal(t[:, 0, :, 0], a[:, 0, :, 6])
        np.testing.assert_equal(t[:, 1:, :, 2:], a[..., 9:])
        np.testing.assert_equal(t[:, 1:, :, 0], a[..., 0])
        np.testing.assert_equal(t[:, 1:, :, 1], a[..., 8])
