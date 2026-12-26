import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding_forecast as t


class ForecastTest(unittest.TestCase):
    def test_link_identity(self):
        cases = set()
        for k, a, r, c in t.old.CASES:
            bits = [a, a ^ r, 1 - a, 1 - (a ^ r), c]
            for flip in (0, 1):
                x = t.observed(k, bits, flip)
                self.assertEqual(
                    x, t.identity(k, t.old.observations(k, a, r ^ flip, c))
                )
                cases.add(x)
        self.assertEqual(len(cases), 32)

    def test_non_target_union(self):
        seen = set()

        def get(i, action):
            self.assertNotIn((i, action), seen)
            self.assertNotEqual(action, "target")
            seen.add((i, action))
            return {
                "a0": 0,
                "a1": 0,
                "b0": 1,
                "b1": 1,
                "c0": 1,
                "audit": 1,
                "probe": 0,
            }[action]

        models = {
            t.identity(k, t.old.observations(k, a, r, c)): np.full((3, 4), 0.4)
            for k, a, r, c in t.old.CASES
        }
        with patch.object(t, "N", 128):
            raw = t.seal(get, models)
            t.replay(raw, models)
            self.assertEqual(len(seen), 128 * 5 + (raw["feedback"] >= 0).sum())
            for a, name in enumerate(("audit", "probe"), 1):
                for i in range(128):
                    self.assertEqual((i, name) in seen, (raw["choice"][i] == a).any())
            raw["feedback"][0, 0] = 7
            with self.assertRaises((ValueError, AssertionError)):
                t.replay(raw, models)
