"""Check the prefix intervention and the no-change controls."""

import unittest

import numpy as np
import rtm_carry_probe_prefix as run


class CausalPrefix(unittest.TestCase):
    def setUp(self):
        states = np.zeros((2, 3, 2, 1024))
        states[1] = np.arange(3)[:, None, None]
        self.d = {
            "positions": np.array([[[3, 7]] * 3, [[13, 17], [12, 16], [12, 16]]]),
            "lengths": np.array([[34, 33, 33]] * 2),
            "memoryStates": states,
        }

    def test_wording(self):
        for before, after in zip(run.prior.PROMPTS, run.PROMPTS, strict=True):
            self.assertEqual(sorted(before.split()), sorted(after.split()))
            self.assertTrue(after.endswith(run.base.PROMPT))
            self.assertLess(after.index("evidence"), after.index(" experience"))
            self.assertGreater(before.index("evidence"), before.index(" relation"))

    def test_both_positions_need_to_change(self):
        run.validate(self.d)
        self.d["memoryStates"][1, 1, 0] = 0
        with self.assertRaises(AssertionError):
            run.validate(self.d)

    def test_suffix_must_not_change_memory(self):
        self.d["memoryStates"][0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            run.validate(self.d)

    def test_position_alignment(self):
        self.d["positions"][1, 0] = [13, 12]
        with self.assertRaises(AssertionError):
            run.validate(self.d)
