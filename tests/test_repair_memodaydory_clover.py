import unittest

import rtm_repair_memodaydory_clover as c


class TestEdits(unittest.TestCase):
    def test_sign_and_action(self):
        changes = c.actions(["0234"], ["1243"], [0])
        self.assertEqual(changes["rules"], 3)
        self.assertEqual(changes["actions"], 2)
        self.assertEqual(changes["signs"], 3)
        self.assertEqual(changes["same_action_signs"], 1)
        self.assertEqual(changes["histories_changed"], 1)

    def test_paired_subset(self):
        data = {
            "predictions": {
                k: {m: ["02", "34"] for m in c.COMMON} for k in ("weighted", "edited")
            },
            "guesses": {"weighted": [[0, 0], [1, 1]], "edited": [[1, 0], [1, 1]]},
        }
        self.assertEqual(c.impact(data, [0])["hypotheses"], 1)
        self.assertEqual(c.impact(data, [1])["hypotheses"], 0)
        self.assertEqual(c.impact(data, [0, 1])["methods"]["mix"]["rules"], 0)

    def test_incomplete_pair(self):
        with self.assertRaises(ValueError):
            c.actions(["0"], ["01"], [0])
