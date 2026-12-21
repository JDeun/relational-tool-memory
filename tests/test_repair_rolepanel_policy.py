import unittest

import numpy as np
import rtm_repair_rolepanel_policy as policy


class FrozenReader(unittest.TestCase):
    def test_slope_guard(self):
        x = np.ones((2, 7, 4))
        w = np.ones((2, 2, 2))
        data = {"coef": x, "weights": w}
        policy.locked(data, x.copy(), w.copy())
        for key in ("coef", "weights"):
            changed = {**data, key: data[key].copy()}
            changed[key].flat[0] += 1e-10
            with self.assertRaises(ValueError):
                policy.locked(changed, x, w)
