"""Numerical symmetry, observation order and influence diagnostics."""

import unittest

import numpy as np
import rtm_recheck_evidence_score as score

task = score.task


class EvidenceChecks(unittest.TestCase):
    def test_before_gating_not_allowed(self):
        x = np.full((5, 36, 3, 2, 2), 1 / 12)
        x[:, :, 1, 0, 1] += 1e-15
        x[:, :, 2, 0, 1] -= 1e-15
        scores = np.full((5, 27), -0.5)
        prices = {k: np.zeros((8, 3)) for k in task.learn.policy.METRICS}

        def run():
            margins = task.learn.policy.margins(x, prices)["value"][
                :, task.learn.ACTIVE
            ]
            return task.decide(x, prices, margins, scores, -scores)

        choices, reads, diag = run()
        self.assertEqual(choices["strict"], [27] * 5)
        self.assertEqual(choices["afterChange"], [0] * 5)
        self.assertEqual(reads["afterChange"]["applied"], 0)
        self.assertTrue(diag["robust"])
        # Only decision nodes reached after feedback should influence the new gate.
        x[:, np.array(task.learn.ACTIVE)[~task.PRIOR], 1] *= 1.5
        x[:, np.array(task.learn.ACTIVE)[~task.PRIOR], 2] *= 0.5
        choices, reads, _ = run()
        self.assertEqual(
            choices["afterChange"], [task.learn.policy.PAIRS.index((0, 7))] * 5
        )
        self.assertEqual(reads["afterChange"]["beforeApplied"], 0)

    def test_one_influential_case(self):
        a = np.full((128, 64), -0.001)
        a[0] = 0.25
        report = score.influence(a)
        self.assertEqual(report["positive"], 1)
        self.assertEqual(report["environment"]["flips"], 1)
        self.assertEqual(report["block"]["flips"], 1)
