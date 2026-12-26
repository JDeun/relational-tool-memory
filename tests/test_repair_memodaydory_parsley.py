"""Hand-computed paired event scores for PARSLEY."""

import unittest

import rtm_repair_memodaydory_parsley as parsley


class ParsleyTest(unittest.TestCase):
    def test_pairing_and_call_cost(self):
        blocks = [
            {"device": 9, "q": "1/4", "answers": [0, 2]},
            {"device": 9, "q": "3/4", "answers": [1, 3]},
        ]
        records = [
            {
                "device": 9,
                "q": "3/4",
                "predictions": {"mid": [[6, 1], [0, 1]], "other": [[0, 0], [0, 3]]},
            },
            {
                "device": 9,
                "q": "1/4",
                "predictions": {"mid": [[1, 0], [2, 2]], "other": [[0, 0], [0, 0]]},
            },
        ]
        result = parsley.grade(records, blocks)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["conditions"][0]["policies"]["mid"]["net"], 63 / 128)
        mid, other = (result["aggregate"][name] for name in ("mid", "other"))
        self.assertEqual((mid["correct"], mid["called"]), (3, 3))
        self.assertEqual(mid["net"], 189 / 256)
        self.assertEqual((mid["mid_fixed"], mid["mid_lost"]), (0, 0))
        self.assertEqual((other["mid_fixed"], other["mid_lost"]), (2, 1))
        self.assertEqual((other["joint"], other["calls"], other["net"]), (0.5, 0, 0.5))

    def test_reject_missing_prediction(self):
        with self.assertRaises(ValueError):
            parsley.counts({"mid": [[0, 0]], "other": []}, [0])

    def test_duplicate_condition_is_not_another_event(self):
        block = {"device": 9, "q": "3/4", "answers": [1]}
        with self.assertRaises(ValueError):
            parsley.grade([], [block, block])
