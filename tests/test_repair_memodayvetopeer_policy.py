import unittest

import numpy as np
from rtm_repair_memodaypriority_data import sample
from rtm_repair_memodayvetopeer_policy import decide
from rtm_repair_memodayvetopeer_score import summarize


class ProtectTest(unittest.TestCase):
    def test_protected_votes(self):
        obs = sample(4, 322, 3)
        lock = decide(obs, np.array([1.0, 0.7]))
        p = lock["prob"]
        np.testing.assert_array_equal(
            p[:, :, 2], np.where(lock["asked"], p[:, :, 1], p[:, :, 0])
        )
        np.testing.assert_array_equal(p[:, :, 2] > 0.5, p[:, :, 3] > 0.5)

    def test_reject_missing_probe_noise(self):
        x = np.zeros((3, 512, 7, 64))
        y = np.zeros((3, 512, 64))
        lock = {"prob": x, "asked": np.tile(np.arange(64) < 24, (512, 1))}
        with self.assertRaises(ValueError):
            summarize(lock, y)
        x[:, :, :, 0:6] = 1
        result = summarize(lock, y)
        self.assertFalse(result["passed"])
        np.testing.assert_array_equal(result["observedHits"], 18)
