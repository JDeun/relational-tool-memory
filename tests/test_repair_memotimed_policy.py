import unittest

import numpy as np
from rtm_repair_memotimed_policy import apply


class Reveal(unittest.TestCase):
    def test_disclosure(self):
        x = np.zeros((2, 128, 24), int)
        p = {"initial": x[..., 0], "obs": x, "flag": x}

        def policy(init, obs, flag, reveal):
            obs[:] = 2
            a = []
            for t in range(24):
                mask = np.zeros((2, 128, 6), bool)
                mask[..., :5] = t % 6 == t // 6 % 2
                a.append(reveal(t, mask))
            return {"review": np.stack(a, 2)}

        r = apply(p, 1 - x, policy)["review"]
        self.assertEqual(x.max(), 0)
        self.assertEqual((r == 1).sum(), 5120)
        with self.assertRaises(ValueError):
            apply(p, 1 - x, lambda a, b, c, fn: fn(1, x))
