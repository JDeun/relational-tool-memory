"""Observed equivalence and adversarial probe controls."""

import unittest

import numpy as np
import rtm_repair_fork_actions as a


class ForkTest(unittest.TestCase):
    def setUp(self):
        self.old = a.data.OBSERVED
        self.new = a.data.QUERIES
        self.x = np.concatenate((self.old, self.new))
        self.truth = a.plan.predictions(self.x)[8:]
        self.stored = self.truth[:, :8]

    def test_complement_and_single_error(self):
        for j in range(-1, 8):
            bits = self.stored.copy()
            if j >= 0:
                bits[:, j] = ~bits[:, j]
            v = a.plan.decide(self.old, self.new, bits)
            self.assertTrue((v["keep"].sum(1) == 2).all())
            self.assertTrue((v["first"] == 0.5).all())
            self.assertTrue((v["errors"].min(1) == int(j >= 0)).all())

    def test_lexicographic_tie_independent_of_position(self):
        rev = self.old[::-1]
        new = self.new[::-1]
        v = a.plan.decide(rev, new, self.stored[:, ::-1])
        for j, p in enumerate((self.old[0], self.new[0])):
            np.testing.assert_array_equal(
                np.concatenate([rev, new])[v["selected"][:, j]], np.tile(p, (12, 1))
            )

    def test_all_new_settings_work_if_truthful_and_invert_if_corrupt(self):
        v = a.plan.decide(self.old, self.new, self.stored)
        for j in range(16):
            for flip in (False, True):
                y = self.truth[:, j] ^ flip
                if j < 8 and flip:
                    with self.assertRaises(ValueError):
                        a.update(self.old, self.new, v["keep"], np.full(12, j), y)
                    continue
                _, p = a.update(self.old, self.new, v["keep"], np.full(12, j), y)
                if j < 8:
                    np.testing.assert_array_equal(p, 0.5)
                else:
                    np.testing.assert_array_equal(p, self.truth[:, 8:] ^ flip)

    def test_uninformative_exception(self):
        for pair in a.data.data.identical.pairs():
            for idx in (1, 2, 4):
                names = [a.data.data.base.observe(pair, i, idx) for i in (0, 1)]
                self.assertTrue(names[0])
                self.assertEqual(names[0], names[1])
