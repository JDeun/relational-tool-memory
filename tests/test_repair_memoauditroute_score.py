import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoauditroute_score as r


class Source(unittest.TestCase):
    def test_lock(self):
        with patch.dict(r.PINS, {8197: "changed"}), self.assertRaises(ValueError):
            r.report()

    def test_flip_and_abstain(self):
        events = [r.p.world(i) for i in range(2)]
        a = np.zeros((2, 128, 3, 8, 26), bool)
        a[:, :, 2] = 1
        a[:, :, :, 0] = 1
        g = np.tile([2, 1, 0, 0, 1], (2, 32, 32, 1))
        h = {
            "actions": a,
            "audit": np.array([v[0] for v in events]),
            "order": np.array([v[1] for v in events]),
            "gate": g,
        }
        z = {
            "keep": np.tile(np.arange(8) > 0, (2, 128, 1)),
            "target": np.zeros((128, 8), int),
            "reply": np.zeros((2, 128), int),
            "group": np.arange(128) % 16,
        }
        x = r.score(h, z, 0)
        np.testing.assert_equal(x["hits"][0, :, 2, 0], 7)
        np.testing.assert_equal(x["hits"][0, :, 0, 0], events[0][2] * 7)
        np.testing.assert_equal(x["hits"][0, :, 1, 0], (~events[0][2]) * 7)
