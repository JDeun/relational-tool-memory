import unittest

import numpy as np
from rtm_repair_memodaypacked_data import layout, texts
from rtm_repair_memodaypacked_extra import compute
from rtm_repair_memodaypacked_policy import check
from rtm_repair_memodaypriority_data import sample


class PackedTest(unittest.TestCase):
    def setUp(self):
        x = sample(4, 911, 2)
        self.ep = compute(
            {
                "history": x["history"][1],
                "actions": x["actions"],
                "observed": x["observed"][1],
            },
            np.array([1.1, 0.6]),
        )
        self.r = {
            k: np.zeros((6, 4, 64, 4))
            for k in ("score", "pred", "early", "mid", "tokens")
        }
        self.r.update(
            {
                "scores": np.zeros((2, 5, 64, 2, 2), np.float32),
                "gate": np.zeros((2, 5, 64), bool),
                "shift": np.zeros((2, 5, 64)),
                "diagnostic": np.zeros((3, 64)),
                "positions": np.zeros(64),
                "general": np.zeros((24, 4)),
                "order": self.ep["order"],
                "setupOrder": self.ep["setupOrder"],
            }
        )

    def test_layout(self):
        rows = np.array([str(i) for i in range(704)]).reshape(32, 2, 11)
        t, _ = layout()
        panel = texts(rows, set())
        np.testing.assert_array_equal(t, panel["reports"].astype(int) % 11 % 2)
        with self.assertRaises(ValueError):
            texts(rows, {"300"})

    def test_exact_restore(self):
        out = check(self.r, self.ep)
        self.assertEqual(out["ownChanges"], 0)
        self.r["diagnostic"][2, 6] = 1e-8
        with self.assertRaises(AssertionError):
            check(self.r, self.ep)

    def test_late_offset(self):
        self.r["scores"][1, 0, 0, :, 0] = 2
        self.r["gate"][1, 0, 0] = True
        self.r["shift"][1, 0, 0] = -0.5
        with self.assertRaises(AssertionError):
            check(self.r, self.ep)
        self.r["score"][[2, 5], :, 0, :] = -0.5
        check(self.r, self.ep)
