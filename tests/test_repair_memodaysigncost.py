import unittest

import numpy as np
import rtm_repair_memodaysigncost_measure as data
import rtm_repair_memodaysigncost_score as score
import rtm_repair_memodaysigncost_verify as verify


class SignCostTest(unittest.TestCase):
    def test_equivalence(self):
        table = data.design()
        rows = data.prepare(data.source.read(9047))
        expected = data.source.read(9049)
        for arm, k in enumerate(data.ARMS):
            for i in (0, 48, 96, 144, 191):
                old, now, _, true = rows[i]
                state = data.history(table, old, arm == 0)
                mat = data.update(table, state, now, true, arm == 0)
                np.testing.assert_allclose(
                    mat, expected["matrix"][i // 48, i % 48, k], atol=1e-10, rtol=0
                )

    def test_counters(self):
        order = np.random.default_rng(905201).permuted(
            np.tile(np.arange(2), (9, 1)), axis=1
        )
        t = np.empty((9, 2, 2, 4), np.int64)
        for r, row in enumerate(order):
            for i, k in enumerate(row):
                t[r, k] = 1000 * (2 * r + i) + np.arange(4) * (7 + 3 * k)
        raw = {
            "ticks": t,
            "order": order,
            "bytes": np.tile([16, 17920], (9, 1)),
            "flips": np.zeros((9, 2)),
            "diff": np.zeros((9, 2)),
        }
        self.assertTrue(verify.audit(raw, score.summarize(raw))["passed"])
        raw["flips"][3, 0] = 1
        self.assertFalse(verify.audit(raw, score.summarize(raw))["passed"])
