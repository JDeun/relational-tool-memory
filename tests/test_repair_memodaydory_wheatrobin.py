import unittest

import numpy as np
import rtm_repair_memodaydory_wheatrobin as h


class Select(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(h.shortlist([])["cheap"], 0)
        self.assertEqual(h.shortlist([[2, 1, 0, 1]])["cheap"], 2)
        self.assertEqual(h.shortlist([[2, 1, 0, 0]])["cheap"], 2)

    def test_paired(self):
        x = h.shortlist([[0, 1, 1, 4], [3, 1, 1, 4]])
        self.assertEqual(x["minimum"], 1)
        self.assertEqual(x["cheap"], 0)
        self.assertAlmostEqual(x["limit"][0], 3.0)
        y = h.shortlist([[10, 9, 11, 13], [20, 19, 21, 23]])
        self.assertEqual(y["minimum"], 1)
        self.assertEqual(y["cheap"], 1)

    def test_lookup(self):
        p = {
            "threshold": 0.4,
            "calibration": {
                "routes": {"memory": [3, 2], "minimum": [3, 2]},
                "frequency": [6, 0, 18, 0],
            },
        }
        w = np.array([0.25] * 4)
        self.assertEqual(h.choose(w, p, "memory"), "hh")
        self.assertEqual(h.choose(np.array([0.1, 0.5, 0.3, 0.1]), p, "external"), "he")
        self.assertEqual(h.choose(w, p, "random", 0.25), "he")
        self.assertEqual(h.choose(w, p, "random", 0), "ee")
        self.assertTrue(h.matches(p, "minimum"))
        self.assertFalse(h.matches(p, "matched"))
        self.assertEqual(len(set(h.ARMS)), 34)

    def test_by_group(self):
        p = h.policies(
            np.arange(32).reshape(4, 4, 2),
            [-1, 1, 1, -1],
            {"soft": "down", "rules": {"loss": "up", "pair": "down"}},
        )
        self.assertEqual(p["routes"]["twoway"], [1, 2])
        self.assertEqual(p["routes"]["assigned"], [2, 1])
        self.assertEqual(p["frequency"], [4, 0, 0, 0])

    def test_loo(self):
        seq = np.array(
            [[2.0, 0.8, 3.0, 4.0], [1.0, 2.5, 4.0, 2.0], [3.0, 2.0, 3.0, 1.0]]
        )
        a = h.shortlist(seq)
        d = seq - seq[:, [a["minimum"]]]
        jack = (d.sum(0) - d) / 2
        np.testing.assert_allclose(
            a["limit"], 3 * np.sqrt(2 / 3 * ((jack - jack.mean(0)) ** 2).sum(0))
        )

    def test_dose(self):
        q = h.strategy([])
        self.assertEqual((q["winner"], q["smooth"]), (0, 0))
        q = h.strategy([{"wins": [1, 2, 2], "loss": [1.0, 2.0, 0.0]}])
        self.assertEqual((q["winner"], q["smooth"]), (1, 2))
        p = {"amounts": {"pool": q, "by": [q, h.strategy([])]}}
        self.assertEqual(h.dose("memory", p, 1), 1)
        self.assertEqual(h.dose("memory", p, 2), 0)
        self.assertEqual(h.dose("continuous", p, 1), 2)
        self.assertEqual(h.dose("quarter", p, 1), 0)

    def test_unchanged(self):
        z = np.ones(4)
        w = np.full(4, 0.25)
        for mode in h.MODES:
            np.testing.assert_allclose(
                h.base.next_odds(np.zeros(3), (z, w, 0.2, (1, 1.0), mode)), 0.0
            )
