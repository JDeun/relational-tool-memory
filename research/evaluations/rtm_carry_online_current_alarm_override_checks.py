"""R2319–2320. First deviation and restoration on all possible stopping sequences."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_current_alarm_override as run


class Override(unittest.TestCase):
    def test_all(self):
        # Two unanimous states and a split vote at every position.
        states = np.array(list(itertools.product(range(6), repeat=3)))
        sign = np.where((states // 2) == 0, -1.0, 1.0)
        direct = np.where((states // 2) == 2, -1.0, sign)
        proposed = np.where(states % 2, -1.0, 1.0)
        a, b, j = run.restore(np.stack([sign] * 4), direct, proposed)
        for i, sequence in enumerate(states):
            first = next((k for k, c in enumerate(sequence) if c % 2 == 0), 3)
            forced = next((k for k, c in enumerate(sequence) if c in (2, 3, 4)), 3)
            self.assertEqual(a[i], first)
            self.assertEqual(b[i], forced)
            self.assertEqual(j[i], min(first, forced) if first != forced else 3)

    def test_old_alarm_is_not_used_after_stop(self):
        ref = np.ones((1, 3))
        changed = np.array([[1.0, -1.0, -1.0]])
        a, b, first = run.restore(np.stack([ref] * 4), ref, changed)
        self.assertEqual((a.item(), b.item(), first.item()), (0, 0, 3))
