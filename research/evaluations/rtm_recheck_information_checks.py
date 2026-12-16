"""Check information limits, prefix isolation and equal-budget comparisons."""

import unittest

import numpy as np
import rtm_recheck_information_transfer as transfer

task = transfer.task


class InformationChecks(unittest.TestCase):
    def test_zero_or_perfect_reply(self):
        x = np.zeros((3, 3, 2, 2))
        x[0, 1:, 0, 0] = 0.5
        x[1, 1, 0, 0] = x[1, 2, 1, 0] = 0.5
        x[2, 1, 0, 1] = 0.25
        x[2, 2, 1, 1] = 0.75
        np.testing.assert_array_equal(task.information(x), [0, 1, 0.75])
        np.testing.assert_array_equal(
            task.information(x[:, :, ::-1, ::-1]), [0, 1, 0.75]
        )

    def test_prefix_only(self):
        x = np.full((2, 36, 3, 2, 2), 1 / 12)
        x[:, 0] = 0
        x[:, 0, 1, 0, 0] = x[:, 0, 2, 1, 0] = 0.5
        margin = np.full((2, 27), 0.04)
        s = np.full_like(margin, -0.1)
        price = np.full((8, 3), 0.05)
        result = task.plan(x, margin, s, -s, price, [0, 0])
        pairs = task.learn.policy.PAIRS
        self.assertEqual(result["choices"]["informative"], [pairs.index((1, 2))] * 2)
        self.assertEqual(result["choices"]["directInfo"], [0, 0])
        self.assertEqual(result["reads"]["informative"]["beforeApplied"], 2)
        self.assertTrue(result["robust"])
        s[:, [i == 0 for i, _ in task.engine.train.NODES]] = 1.0
        self.assertEqual(
            result["choices"]["informative"],
            task.plan(x, margin, s, -s, price, [0, 0])["choices"]["informative"],
        )

    def test_same_predictions_cannot_pass(self):
        cells = [{"p": np.full((28, 64), 0.5)}] * 128
        y = np.ones((128, 64))
        phase = np.arange(y.size).reshape(y.shape) % 5
        choices = [0] * 128
        model = {
            "choices": {
                "informative": choices,
                "afterChange": choices,
                "infoReverse": choices,
            },
            "robust": True,
            "changes": {},
            "audit": {},
        }
        result = transfer.evaluate(
            cells,
            dict.fromkeys(transfer.audit.controls, choices),
            {"never": choices},
            model,
            y,
            np.arange(128) < 64,
            phase,
        )
        self.assertFalse(result["pass"])
        self.assertEqual(result["margins"]["random"], 0)
        self.assertNotIn("infoReverse", result["margins"])
