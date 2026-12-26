import unittest

import numpy as np
import rtm_repair_keyuse_policy as p


class Learn(unittest.TestCase):
    def test_held_out(self):
        rng = np.random.default_rng(7393)
        cal = np.array(list(np.ndindex(8, 2, 2, 2)))
        x = rng.normal(size=(23, 320, 2))
        h = rng.normal(size=(320, 18))
        y = p.train(cal, x, h)
        x[:, 64:] *= -5
        h[64:] *= -1
        z = p.train(cal, x, h)
        for k in ("selected", "calibration", "alpha"):
            np.testing.assert_array_equal(y[k], z[k])
        np.testing.assert_array_equal(z["votes"][32:], -y["votes"][32:])
        np.testing.assert_array_equal(y["votes"][:, :, 3], y["votes"][:, ::-1, 4])

    def test_reject(self):
        cal = np.array(list(np.ndindex(8, 2, 2, 2)))
        with self.assertRaises(ValueError):
            p.train(cal, np.zeros((23, 320, 2)), np.zeros((320, 2)))

    def test_route(self):
        d = p.io.load(p.src.DEST, p.PINS[7390])
        f = p.io.load(p.guard.DEST, p.PINS[7384])
        keys = p.route_keys(f, d["key"])
        self.assertEqual(keys.shape, (128, 4, 2, 2))
        with self.assertRaises(ValueError):
            p.route_keys(f, 1 - d["key"])
