import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_score as s


class TestScopeScore(unittest.TestCase):
    def test_recover_from_public_results(self):
        for bits in range(64):
            for sentinel in range(4):
                for axis in range(2):
                    history, supplied, _ = s.run.tools.descriptors(sentinel, axis)
                    self.assertEqual(tuple(history[4:7]), supplied)
                    results = []
                    for row in history:
                        b = (bits >> row[:4].index(1)) & 1
                        results.append(
                            b ^ (row[4] & (bits >> 4)) ^ (row[5] & (bits >> 5))
                        )
                    self.assertEqual(
                        s.recover((sentinel, axis), np.array(results)), bits
                    )

    def test_reject_before_opening_targets(self):
        with (
            patch.object(s, "FORECAST", "0" * 64),
            patch.object(s, "acquire") as open_targets,
        ):
            with self.assertRaises((ValueError, AssertionError)):
                s.report(True)
            open_targets.assert_not_called()

    def test_mixed_historical_signal_rejected(self):
        evidence = np.zeros(9, dtype=int)
        evidence[8] = 1
        with self.assertRaises(ValueError):
            s.recover((1, 0), evidence)
