import unittest

import numpy as np
from rtm_repair_ruleprobe_data import challenge


class Panel(unittest.TestCase):
    def test_assignments_and_history(self):
        old = {
            "example": np.array(["old"]),
            "historyExample": np.array(["history"]),
            "beta": np.arange(20),
            "general": np.arange(24),
        }
        result = challenge(old)
        np.testing.assert_array_equal(result["beta"], old["beta"])
        idx = result["index"]
        np.testing.assert_array_equal(
            np.unique(idx, axis=0, return_counts=True)[1], np.full(32, 4)
        )
        np.testing.assert_array_equal(
            np.sort(result["order"], axis=1),
            4 * (2 * idx[:, 0] + idx[:, 1])[:, None] + np.arange(4),
        )
        self.assertEqual(result["gram"].shape, (16, 4, 4, 4))
        self.assertEqual(result["cross"].shape, (128, 4, 4))
        with self.assertRaisesRegex(ValueError, "Repeated"):
            challenge(result)

        self.assertEqual(result["score"].shape, (7, 4, 128))
        self.assertTrue((abs(result["score"]) <= 1).all())
        self.assertTrue((result["survivors"] <= result["counts"]).all())
        np.testing.assert_array_equal(result["survivors"][1:4], result["survivors"][4:])
        np.testing.assert_array_equal(
            result["chosen"][:, 2], result["collision"].argmin(1)
        )

    def test_budget_and_information(self):
        from rtm_repair_ruleprobe_data import observe, plan
        from rtm_repair_ruleprobe_tools import bank, execute, probes

        xs = bank()
        h = np.array(
            [
                [x, execute(g, k, x)]
                for g, l, k, v in np.ndindex(8, 2, 2, 2)
                for x in [xs[g, 2 * l + v]]
            ]
        )
        _, a = plan(h, probes())
        _, b = plan(h.reshape(16, 2, 2, 2)[:, ::-1].reshape(64, 2), probes())
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        calls = []

        def run(g, k, x):
            calls.append((g, k, x))
            return execute(g, k, x)

        for col in range(3):
            calls.clear()
            observe(a["probes"], a["chosen"][:, col : col + 1], run)
            self.assertEqual(len(calls), 32)
            self.assertEqual(len(set(calls)), 32)
