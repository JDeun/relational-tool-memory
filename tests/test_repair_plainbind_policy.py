import unittest

import numpy as np
import rtm_repair_plainbind_policy as p


class MatchedReads(unittest.TestCase):
    def test_lengths_and_disabled_changes(self):
        sample = {k: np.ones(128, dtype=int) for k in ("promptTokens", "routeTokens")}
        sample.update(
            blankChange=np.zeros(128),
            blankStatusChange=np.zeros((128, 2)),
            blankLogits=np.ones((128, 2)),
            routeLogits=np.ones((128, 2)),
        )
        self.assertEqual(p.controls(sample), 0)
        for k in ("blankChange", "blankStatusChange", "routeTokens"):
            with self.assertRaises(ValueError):
                p.controls({**sample, k: sample[k] + 1})

    def test_no_hook_delta(self):
        raw = {k: np.ones(128, dtype=int) for k in ("promptTokens", "routeTokens")}
        raw.update(
            blankChange=np.zeros(128),
            blankStatusChange=np.zeros((128, 2)),
            blankLogits=np.ones((128, 2)),
            routeLogits=np.ones((128, 2)) * 0.99,
        )
        self.assertAlmostEqual(p.controls(raw), 0.01)
