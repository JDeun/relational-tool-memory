import unittest

import numpy as np
from rtm_overlap_memory import Bank, Ridge, design, training
from rtm_overlap_policy import Plan
from rtm_overlap_prior import Direct, empirical, schedule
from rtm_overlap_tool import catalog
from rtm_overlap_trial import corrections, histories, learned_mass, policy


class TrialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = catalog("train")
        cls.plan = Plan(cls.archive)
        cls.h = histories(cls.archive, "A")
        cls.training = empirical(cls.archive)
        keys, y = training(cls.training)
        cls.bank = Bank(Ridge(design(keys), y))

    def test_training(self):
        direct = Direct(self.training)
        self.assertEqual(direct.step, 1)
        self.assertEqual(direct.fit["squared_error"], 0)
        self.assertEqual(len(set(self.h)), 16)
        self.assertFalse(set(self.training) & set(self.h))

    def test_repeat(self):
        keys = np.repeat(self.h[0], 3)
        m = learned_mass(
            keys, self.bank, np.array([[1], [2], [1]]), np.array([[1], [0], [1]])
        )
        np.testing.assert_array_equal(m[0], m[2])
        self.assertGreater(m.min(), 0)

    def test_repair(self):
        v = corrections(
            np.array(self.h),
            self.bank,
            self.plan,
            np.arange(16) % 14,
            np.arange(16) % 2,
        )
        self.assertEqual(v["undo"], 16)
        self.assertEqual(v["withdraw_and_reapply"], 16)
        self.assertEqual(v["isolated"], 16)

    def test_blindness(self):
        w = np.array(list(schedule("A").values())[:1])
        rows, _ = policy("A", self.archive, self.h[:1], self.plan, "fixed", prior=w)
        self.assertEqual(len(rows), 64)
        self.assertEqual(len({(r[2], r[4]) for r in rows}), 1)
        with self.assertRaises(ValueError):
            policy("A", self.archive, self.h, self.plan, "linear")
