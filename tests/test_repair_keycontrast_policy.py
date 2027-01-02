import unittest

import numpy as np
import rtm_repair_keycontrast_policy as p


class Contrast(unittest.TestCase):
    def test_reverse(self):
        rng = np.random.default_rng(7396)
        route = np.array(list(np.ndindex(40, 2, 2, 2)))
        x = {
            "logits": rng.normal(size=(23, 320, 2)),
            "hidden": rng.normal(size=(320, 8)),
        }

        def run():
            return p.bank(route[:64], route[64::2, 1], x, 8)

        votes, null = run()
        np.testing.assert_array_equal(votes[:, 0, 6], null[:, 0])
        np.testing.assert_array_equal(null[:, :128], -null[:, ::-1][:, :128])
        idx = [2, 5, 6, 7, 8]
        np.testing.assert_array_equal(votes[:, 0, idx], -votes[:, 1, idx])
        x["logits"][1:] += np.arange(320)[None, :, None] * np.array([1, 0])
        z, _ = run()
        np.testing.assert_array_equal(z[:, :, idx], votes[:, :, idx])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            p.bank(None, None, None, 9)
