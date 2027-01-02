import unittest

import numpy as np
from rtm_repair_memotopicroute_score import evaluate


def sample():
    match = np.tile([0, 1, 1, 0], 128)
    target = np.tile([1, 6], (512, 1))
    margin = np.tile((1 - 2 * match[256:])[None, :, None], (2, 1, 3)).astype(float)
    action = np.tile([1, 6], (2, 256, 3, 1))
    return {"match": match, "target": target}, {
        "margin": margin,
        "read": action[:, :, 1:].copy(),
        "action": action,
    }


class TestRouteScore(unittest.TestCase):
    def test_loss_and_rescue(self):
        d, h = sample()
        h["margin"][:, :, 0] = 0
        h["margin"][0, 4, 1] *= -1
        h["read"][0, 12, 0, 1] = 7
        z = evaluate(d, h)
        self.assertEqual(z["lost"][0, 0], 1)
        self.assertEqual(z["rescued"][0, 0], 1)
        self.assertAlmostEqual(z["retention"][0, 0], 30 / 31)
        self.assertFalse(z["passed"][0, 0])
        self.assertTrue(z["passed"][1, 0])

    def test_no_success(self):
        d, h = sample()
        h["margin"][:] = 0
        z = evaluate(d, h)
        np.testing.assert_array_equal(z["retention"], -1)
        self.assertFalse(z["passed"].any())
