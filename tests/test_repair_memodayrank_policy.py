"""Cross-check 22 decision arms with independent order-by-order addressing."""

import unittest

import numpy as np
from rtm_repair_memodayrank_data import TIMED
from rtm_repair_memodayrank_policy import decisions, parity
from rtm_repair_memodayrank_score import compare
from rtm_repair_memodayrank_verify import inspect
from rtm_repair_memodayscope_clock import design
from test_repair_memodayrank_math import fixture


class RankReadoutTest(unittest.TestCase):
    def test_rebuild(self):
        raw, ep = fixture()
        signs = np.where(np.arange(128) % 2, 1, -1)
        pred, ridge = decisions(raw, ep["test"], signs)
        raw.update(design())
        ep.update(
            {
                "model_" + k: v
                for k, v in raw.items()
                if k.startswith(("s0_", "s1_", "s2_"))
            }
        )
        for b in ("1", "8"):
            p, o = raw["p" + b], raw["o" + b]
            raw["pred" + b] = np.stack([pred[0, j, p, o] for j in TIMED], axis=1)
            raw["time" + b] = np.ones((len(p), 4, 4))
        np.testing.assert_array_equal(parity(raw, pred), 0)
        result = inspect(raw, ep, pred, signs, "model")
        np.testing.assert_allclose(result["ridge"], ridge, atol=1e-10)
        np.testing.assert_array_equal(result["timedMismatch"], 0)
        np.testing.assert_array_equal(pred[2, 20], np.tile(ep["test"][:, 0], (256, 1)))
        with self.assertRaises(AssertionError):
            pred[0, 18, 0, 0] ^= 1
            inspect(raw, ep, pred, signs, "model")

    def test_proxy_breaks_and_fixes(self):
        x = np.zeros((2, 3, 22, 256, 32), np.int64)
        x[0, 2, 14, 1, 0] = 1
        x[0, 2, 20, 0, :3] = 1
        y = compare(x, np.zeros((256, 32), np.int64))
        self.assertEqual(y["proxyFix"][0, 2], 3)
        self.assertEqual(y["proxyBreak"][0, 2], 1)
        self.assertEqual(y["writeFix"][0, 2], 1)
        self.assertEqual(y["writeBreak"][0, 2], 0)
