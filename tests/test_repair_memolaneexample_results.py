"""Regression checks on the isolated example edit and exact count gates."""

import unittest

import numpy as np
from rtm_prefix_locks import PINS
from test_repair_memofield_results import get


@unittest.skipUnless(all(n in PINS for n in range(8029, 8035)), "Awaiting R8034")
class RepeatedExample(unittest.TestCase):
    def test_prompt_alignment(self):
        y = get(8032)
        for i in range(2):
            before, after = get(8024 + i), get(8030 + i)
            for name in ("position", "symbols", "block"):
                np.testing.assert_array_equal(before[name], after[name])
            t = before["tokens"]
            b = after["tokens"]
            np.testing.assert_array_equal(t >= 0, b >= 0)
            np.testing.assert_array_equal((t != b).sum(-1), 1)
            for row, task in np.ndindex(32, 2):
                k = y["demoIndex"][i, row, task]
                self.assertGreater(k, y["position"][i, row, task])
                np.testing.assert_array_equal(t[row, task, :, k], before["symbols"][1])
                self.assertTrue((t[row, task, :, k] != b[row, task, :, k]).all())
            for name in y:
                if name != "demoIndex":
                    np.testing.assert_array_equal(y[name][i], after[name])

    def test_replay_gates(self):
        a, b, c = get(8027), get(8033), get(8034)
        for k in c:
            np.testing.assert_array_equal(c[k], b[k])
        old, new = np.moveaxis(b["amounts"], -1, 0)
        np.testing.assert_array_equal(b["copied"], (old == 1) & (new == 2))
        np.testing.assert_array_equal(b["copyGate"], b["copied"][..., 2].sum(1) >= 8)
        np.testing.assert_array_equal(
            b["delta"], (b["summary"][..., 2] - a["summary"][..., 2]) * 32
        )
        for z, v in ((a, old), (b, new)):
            np.testing.assert_array_equal(z["checks"][..., 0], v >= 0)
            self.assertFalse((z["checks"][..., 2] & (v < 3)).any())
