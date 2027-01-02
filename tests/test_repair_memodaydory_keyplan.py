"""Synthetic policies for checking key choices without executing the experiment."""

import unittest
from collections import defaultdict
from fractions import Fraction as F
from math import comb

import numpy as np
from rtm_repair_memodaydory_keyplan import compile_plan, preference


class Pairs(dict):
    def __missing__(self, state):
        # Always complete the newest singleton before requesting another site.
        return 1 if state[0] else 2 if state[1] else 0


class Reader(dict):
    def __missing__(self, state):
        return (0.5, *[float(n > 0) for n in state])


class KeyPlan(unittest.TestCase):
    def test_historical_agreement_distribution(self):
        # Count valid-only and invalid-only splits by the multinomial formula.
        plus = minus = F(0)
        for e in (1, 12):
            split = F(2 * e * (32 - e), 32**2)
            for copied in range(3):
                original = split * F(2 - copied, 2)
                refreshed = original + split * F(3 * copied, 8)
                plus += refreshed * (1 - original) / 6
                minus += original * (1 - refreshed) / 6
        exact = F(0)
        for wins in range(9):
            for losses in range(9 - wins):
                ties = 8 - wins - losses
                mass = (
                    comb(8, wins)
                    * comb(8 - wins, losses)
                    * plus**wins
                    * minus**losses
                    * (1 - plus - minus) ** ties
                )
                if wins >= losses:
                    exact += mass if wins > losses else mass / 2
        self.assertIsInstance(preference(), F)
        self.assertEqual(preference(), exact)
        self.assertGreater(exact, F(1, 2))

    def test_observations_only_and_tie_break(self):
        arrays = compile_plan(Pairs(), Reader())
        action, key, flip = (arrays[k] for k in ("action", "key", "flip"))
        self.assertEqual(action.shape, (256,))
        self.assertEqual(key.shape, (3, 256))
        self.assertEqual(flip.shape, (256, 6))
        self.assertEqual(
            (action.dtype, key.dtype, flip.dtype), (np.int8, np.int8, np.bool_)
        )
        self.assertEqual(action[0], 0)
        self.assertTrue((key[:, action == 0] == -1).all())
        self.assertTrue((key[0, action != 0] == 0).all())
        # The first pair matched. Current-only changes keys. After equal
        # evidence for both keys, the exact tie must revert to the start.
        self.assertEqual(key[1, 2], 0)
        self.assertEqual(key[1, 8], 1)
        self.assertEqual(key[1, 32], 0)
        # A split on the first pair instead favors keeping the original key.
        self.assertEqual(key[1, 10], 0)
        self.assertEqual(key[2, 10], 0)
        self.assertTrue((key[1] != key[2]).any())
        for bits in range(256):
            stream = [int(b) for b in f"{bits:08b}"]
            pairs = [stream[i] + stream[i + 1] for i in range(0, 8, 2)]
            expected = [False, False, False, *(i in pairs for i in range(3))]
            np.testing.assert_array_equal(flip[bits], expected)
            self.assertEqual(action[128 + bits // 2], 1 + stream[-2])

    def test_first_cache_and_bad_actions(self):
        plan = compile_plan(defaultdict(int), Reader())
        self.assertTrue((plan["key"] == -1).all())
        self.assertFalse(plan["flip"][:, 0].any())
        for action in (1, 2, 3, -1):
            with self.assertRaises(ValueError):
                compile_plan({(0,) * 5: action}, Reader())
        with self.assertRaises(ValueError):
            compile_plan(Pairs(), defaultdict(lambda: [np.nan] * 6))
