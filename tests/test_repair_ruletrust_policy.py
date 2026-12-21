import unittest

import numpy as np
import rtm_repair_ruletrust_policy as p


class Trust(unittest.TestCase):
    def test_available(self):
        out = np.array([[3, 2], [2, 3]])
        x = np.array([[1, -1], [-1, 1]])
        c, j = p.match(x, out, x[0], out[0])
        np.testing.assert_array_equal(c, [0, 1, 2, 2])
        np.testing.assert_array_equal(j, [0] * 4)
        c, j = p.match(x, out * 0, x[0], out[0] * 0)
        np.testing.assert_array_equal(c, [3] * 4)
        np.testing.assert_array_equal(j, np.arange(4))

    def test_peer_limit(self):
        a, b = p.posterior(0)
        np.testing.assert_allclose(a, 1 / 12)
        self.assertTrue((b == b[0]).all())
        c = np.zeros((16, 4, 2), dtype=int)
        c[0, 0, 0] = 3
        with self.assertRaises(ValueError):
            p.plans(c, c)

    def test_no_future(self):
        d = p.inputs()
        f = {k: d[k] for k in ("historyExample", "probes", "receipt", "observed")}
        f["observed"][:, :2] = ""
        x = p.plans(*p.observations(f))
        self.assertEqual(x["state"].shape, (16, 4, 2, 136, 4))
        before = np.broadcast_to(np.arange(4)[None, :, None, None], (16, 4, 2, 136))
        np.testing.assert_array_equal(x["state"][..., 3], before)
        np.testing.assert_allclose(x["posterior"].sum(2), 1)
