import unittest

import numpy as np
import rtm_repair_twinrisk_score as s


class Shift(unittest.TestCase):
    def test_no_update(self):
        state = np.broadcast_to(
            np.arange(4)[None, :, None, None, None, None, None],
            (153, 4, 2, 2, 2, 4, 16),
        )
        idx = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        b = np.zeros((2, 4, 149, 128), np.int8)
        f = {
            "estimate": np.full((153, 4), 0.2),
            "mass": np.full((6, 153), 1 / 153),
            "state": state,
        }
        result = s.evaluate(idx, b, f, np.ones(2, bool))
        np.testing.assert_allclose(result["mean"], 0.5)
        np.testing.assert_allclose(result["wrong"], 0.2)
        np.testing.assert_allclose(result["mse"][:, 0], (0.2 - s.p.PROB) ** 2)
        self.assertFalse(result["both"])
        f["mass"][0, 0] = 0.1
        with self.assertRaises(ValueError):
            s.evaluate(idx, b, f, np.ones(2, bool))
