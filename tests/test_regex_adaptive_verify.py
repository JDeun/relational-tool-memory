"""R5803. Validate the independent replay and rejection of inconsistent archives."""

import unittest

import numpy as np
import rtm_regex_adaptive as task
import rtm_regex_adaptive_verify as check


class VerifyAdaptive(unittest.TestCase):
    def test_saved_decisions(self):
        inputs = task.load(task.DEST, task.INPUT)
        for name, sha in (
            (
                "qwen",
                "526af1867d5b586d0077f2efe4c3761acabd2bf4a4c9516db670982ed359c492",
            ),
            (
                "gemma",
                "25d8e79a3faaaa098e90e6e81f373554f4282e8b27f9272dc787af3064823edc",
            ),
        ):
            archive = task.DEST.with_name(
                f"rtm-autoresearch-5803-regex-adaptive-{name}.json"
            )
            rows = task.load(archive, sha)
            result = check.verify(inputs, rows, False)
            self.assertLess(result["maximum"], 1e-8)
            self.assertEqual(result["novel"], 1361)
        for key in ("conditional", "actions", "belief"):
            other = rows[key].copy()
            other.flat[0] = (
                (other.flat[0] + 1) % 3 if key == "actions" else other.flat[0] * 0.95
            )
            with self.assertRaises((AssertionError, ValueError)):
                check.verify(inputs, {**rows, key: other}, False)

    def test_tie_check(self):
        p = np.array([0.25, 0.5, 0.25])
        costs = check._risks(p[None])[0]
        self.assertAlmostEqual(costs[1], costs[2])
        self.assertLess(costs[1], costs[0])
        self.assertEqual(task.choose(p), 1)
