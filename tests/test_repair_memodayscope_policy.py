"""Pin the comparison arm order, transmission changes and timing parity."""

import unittest

import numpy as np
from rtm_repair_memodayscope_clock import design
from rtm_repair_memodayscope_policy import decisions, parity
from rtm_repair_memodayscope_score import difference
from rtm_repair_memodayscope_verify import inspect
from test_repair_memodayscope_math import fixture


class ReadoutTest(unittest.TestCase):
    def test_full_grid(self):
        raw, episodes = fixture()
        signs = np.tile([1, -1, -1, 1], 32)
        pred, ridge = decisions(raw, episodes["test"], signs)
        raw.update(design())
        for b in ("1", "8"):
            p, o = raw["p" + b], raw["o" + b]
            raw["pred" + b] = np.stack(
                [pred[0, j, p, o] for j in (0, 14, 4, 10)], axis=1
            )
            raw["time" + b] = np.ones((len(p), 4, 4))
        np.testing.assert_array_equal(parity(raw, pred), 0)
        check = inspect(raw, episodes, pred, signs)
        np.testing.assert_allclose(check["ridge"], ridge, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(check["timedMismatch"], 0)
        np.testing.assert_array_equal(
            pred[:, 14, 0], np.tile(episodes["test"][:, 0], (3, 1))
        )
        np.testing.assert_array_equal(pred[:, 0, 0], pred[:, 14, 0])
        np.testing.assert_array_equal(pred[:, 12, 0], pred[:, 11, 0])
        np.testing.assert_array_equal(pred[:, 13, 0], pred[:, 0, 0])
        raw["pred8"][0, 1, 0] ^= 1
        self.assertEqual(parity(raw, pred)[1, 1], 1)

    def test_transmission(self):
        x = np.zeros((2, 3, 18, 256, 32), np.int64)
        t = np.zeros((256, 32), np.int64)
        x[0, 1, 0, 0, 0] = 1
        x[0, 1, 14, 0, 1:3] = 1
        x[0, 1, 0, 0, 3] = 1
        x[0, 1, 14, 0, 3] = 2
        out = difference(x, t)
        self.assertEqual(out["writeChanges"][0, 1], 4)
        self.assertEqual(out["writeFix"][0, 1], 2)
        self.assertEqual(out["writeBreak"][0, 1], 1)
        self.assertEqual(out["finalErrors"][0, 1], 2)
