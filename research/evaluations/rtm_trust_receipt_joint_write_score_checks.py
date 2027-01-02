"""Exercise all prior comparisons and the new joint-write gate on controlled arrays."""

import unittest

import numpy as np
import rtm_trust_receipt_joint_write_score as study


class ScoreTest(unittest.TestCase):
    def test_reproduction(self):
        y = np.zeros((8, 16, 64))
        phase = y.copy()
        phase[:, :8, 0] = 1
        phase[:, :4, 1:] = 3
        phase[:, 4:8, 0] = 2
        phase[:, 4:8, 1:] = 4
        flags = np.zeros((8, 16, 2), bool)
        flags[:, ::2] = True
        old = ["always_a", "always_b", "off", "scope_off"] + [str(i) for i in range(43)]
        names = [*old, *study.train.TRAIN, *study.train.EXTRA]
        acts = {k: np.zeros((8, 16, 2), int) for k in names}
        arms = {k: y + 0.2 for k in names + ["none", "both"]}
        k = study.train.PRIMARY
        acts[k][..., 1] = 1
        arms[k] = y + 0.1
        prior = {"brier": {j: 0.04 for j in old + ["none", "both", "coin"]}}

        def run():
            return study.evaluate(
                y, phase, flags, acts, arms, np.full((8, 8), 0.125), prior
            )

        self.assertTrue(run()["pass"])
        arms[k][phase == 4] = 0.21
        self.assertFalse(run()["guard"])
        prior["brier"]["coin"] = 0.05
        with self.assertRaises(AssertionError):
            run()
