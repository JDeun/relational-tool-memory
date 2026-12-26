"""Verify exchangeability blocks and sign-rule transfer gates."""

import unittest

import numpy as np
import rtm_trust_sign_permutation as perm
import rtm_trust_sign_transfer_score as score


class TransferChecks(unittest.TestCase):
    def test_strata(self):
        first = np.tile([1, 16, 16, 32, 48, 48, 48, 64], 8)
        draws, w, sizes = perm.permutations(first, 128)
        self.assertEqual(len(sizes), 32)
        np.testing.assert_array_equal(draws // 8, np.tile(np.arange(64) // 8, (128, 1)))
        np.testing.assert_allclose(w.sum(0), 1)
        row, s = perm.stats(np.ones((64, 64)), draws, w)
        self.assertEqual(row["tail"], 1)
        np.testing.assert_allclose(s, 0)

    def test_identical_controls(self):
        y = np.zeros((4, 32, 64))
        models = {m: y for m in score.seal.MODELS}
        direct = ["time_linear", "time_bilinear", "time_reverse"]
        preds = {
            m + "_" + k: y
            for m in list(models) + direct
            for k in score.trial.rule.MODES
        }
        preds.update({"off": y, "up": y, "down": y})
        item = {
            "matched": [True, False] * 16,
            "data": {"novel": [True] * 32},
            "predictions": {
                name: y[0]
                for name in [score.score.DIRECT] + [str(i) for i in range(16)]
            },
        }
        phase = np.zeros_like(y)
        phase[:, :16, :4] = np.arange(1, 5)
        counts = np.ones((3, 64))
        panel = score.assess([item] * 4, models, preds, y, phase, counts)
        self.assertEqual(panel["matched"], 4096)
        self.assertFalse(any(v["pass"] for v in panel["tests"].values()))
