import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_walnut as w


class Walnut(unittest.TestCase):
    def setUp(self):
        self.row = (-1, 1, -1, -1, 1, 1, 1, -1, 1, -1)
        self.correct = w.unpack(self.row, "0+3-2")
        self.wrong = w.unpack(self.row, "1-3")

    def test_decode(self):
        self.assertEqual(self.correct, ("03", 2, (True, True, True)))
        self.assertEqual(self.wrong, ("1", 3, (True, False, False)))
        self.assertEqual(w.unpack(self.row, "1"), ("", 1, (False, False, True)))

    def test_invalid(self):
        for trace in ("", "-", "4", "1+2", "0+0+2", "5+2", "0-1", "0+2-2", "0+1-2+1"):
            with self.assertRaises(ValueError):
                w.unpack(self.row, trace)

    def test_paired_omissions(self):
        s = w.Score()
        gain = w.event(self.correct, self.wrong)
        loss = w.event(self.wrong, self.correct)
        s.record(2, -1, gain)
        s.record(2, -1, gain)
        s.record(3, 1, loss)
        v = s.finish()
        self.assertEqual((v["loo_event"], v["loo_block"]), (0, -1))
        self.assertEqual((v["n"], v["hit"], v["joint"], v["calls"]), (3, 7, 2, 5))
        self.assertEqual(v["qhit"], [3, 2, 2])
        self.assertEqual(v["net"], F(123, 192))
        self.assertEqual((v["fixed"], v["lost"]), (4, 2))
        self.assertEqual(v["by_r"]["-1"]["joint_fixed"], 2)
        self.assertEqual(v["by_r"]["1"]["joint_lost"], 1)

    def test_all_losses(self):
        s = w.Score()
        for i in range(3):
            s.record(i, -1, w.event(self.wrong, self.correct))
        v = s.finish()
        self.assertEqual((v["loo_event"], v["loo_block"]), (-2, -2))
        self.assertIsNone(v["by_r"]["1"]["net"])

    def test_actions_only(self):
        item = w.event(self.correct, w.unpack(self.row, "0+2"))
        self.assertEqual(
            (item["first_diff"], item["action_diff"], item["answer_diff"]), (0, 1, 0)
        )
        self.assertEqual(item["fixed"] + item["lost"], 0)

    def test_bad_calibration(self):
        sample = {"q": "1/2", "test": [self.row] * 32, "calibration": [self.row] * 15}
        with self.assertRaisesRegex(ValueError, "calibration count"):
            w.grade(
                {"device": 1, "port": 0, "blocks": [sample]},
                {"device": 1, "blocks": [{"positive": 0}]},
            )
