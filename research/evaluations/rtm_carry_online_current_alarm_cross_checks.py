"""R2331–2332. Direction of the factorial contrasts and diagonal additivity."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_cross_score as run


class Cross(unittest.TestCase):
    def test_training_and_read_effects(self):
        # Training reduces loss by two, inference by three at either level.
        v = run.decompose(np.array([5.0, 8.0, 7.0, 10.0]))
        self.assertEqual(
            v,
            {
                "trainAtInternal": 2,
                "trainAtMixed": 2,
                "readAtInternal": 3,
                "readAtMixed": 3,
                "interaction": 0,
                "diagonal": 5,
            },
        )

    def test_joint(self):
        v = run.decompose(np.array([0.0, 1.0, 1.0, 1.0]))
        self.assertEqual(v["interaction"], 1)
        self.assertEqual(v["trainAtMixed"], 0)
        self.assertEqual(v["readAtMixed"], 0)

    def test_zero(self):
        v = run.decompose(np.ones((4, 2, 9, 64)))
        self.assertFalse(any(a.any() for a in v.values()))
