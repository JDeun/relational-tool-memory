import unittest

import numpy as np
import rtm_repair_dualcheck_decision as decision
import rtm_repair_dualcheck_score as score


class ReplayTest(unittest.TestCase):
    def test_reply_only(self):
        for i, j, a, r in np.ndindex(2, 2, 2, 2):
            prior = np.array([[i, j]], np.uint8)
            selected = np.array([a], np.uint8)
            table = np.array([[1, 0]], np.uint8)
            value = score.respond(selected, table, np.array([r], np.uint8), prior)
            self.assertEqual(value[0, a], r)
            self.assertEqual(value[0, 1 - a], (1 - (r ^ prior[0, a])) ^ prior[0, 1 - a])

    def test_full_table(self):
        shape = (2, 4, 2, 6, 5, 48, 64)
        pairs = np.random.default_rng(7).permutation(48).reshape(6, 2, 2, 2)
        ticket = np.empty(48, int)
        ticket[pairs.reshape(24, 2)] = np.arange(24)[:, None]
        table = np.arange(96).reshape(6, 2, 4, 2).astype(str)
        data = {
            "ticketPair": ticket,
            "past": np.zeros((2, 24, 64, 25), np.uint8),
            "table": table,
        }
        sel = np.broadcast_to(np.arange(48, dtype=np.uint8)[:, None] % 2, shape).copy()
        policy = {
            "select": sel,
            "other": np.broadcast_to(np.arange(2, dtype=np.uint8), (*shape, 2)),
            "skip": np.zeros((2, 4, 24, 64, 2), np.uint8),
        }
        mode = np.zeros((2, 4, 24, 64), np.uint8)
        mode[1] = 3
        actual = score.replay(data, policy, pairs, mode)
        self.assertTrue(actual["restored"])
        self.assertTrue(actual["hit"].all())
        self.assertFalse(actual["wrongHit"].any())
        summary = decision.summarize(actual, policy)
        np.testing.assert_allclose(summary["gain"], [[0, 0], [1, 1]])
        self.assertFalse(summary["screen"])
        self.assertFalse(summary["secondaryPass"])
        np.testing.assert_array_equal(summary["interval"], 0)

    def test_reselect(self):
        a = np.ones((10000, 24), int)
        a[::2, :12] = 2
        a[::2, 12:] = 0
        d = np.array([[1] * 12 + [-1] * 12, [-1] * 12 + [1] * 12], float)
        np.testing.assert_array_equal(decision.resample(d, a), [-1, 0])
