import unittest

import numpy as np
import rtm_repair_memodayanchorvote_data as data
import rtm_repair_memodayanchorvote_extra as extra
import rtm_repair_memodayanchorvote_policy as policy
import rtm_repair_memodayanchorvote_score as score
import rtm_repair_memodayanchorvote_verify as verify


class AnchorVoteTest(unittest.TestCase):
    def test_frozen_inputs_match_source_and_capture(self):
        import json

        prior = data.read(9064)
        _, rebuilt = data.report()
        self.assertEqual(set(prior), set(rebuilt))
        for key in prior:
            np.testing.assert_array_equal(prior[key], rebuilt[key], err_msg=key)
        capture = json.loads(data.file(9066, "qwen").read_text())
        self.assertEqual(capture["sources"], [data.PINS[9064], data.PINS[9065]])

    def test_fixed_width(self):
        plan = extra.assignment()
        for phase, i in np.ndindex(4, 64):
            row = plan["pools"][phase, i]
            self.assertIn(plan["address"][phase, i], row)
            self.assertEqual(len(set(row)), 32)
            absent = phase == 2 and plan["address"][phase, i] != i
            self.assertEqual(i not in row, absent)
            self.assertEqual(i + 64 in row, absent)

    def test_abstaining_has_no_gain(self):
        obs = data.read(9064)
        plan = extra.assignment()
        obs["oldrefs"] = np.zeros((64, 2))
        raw = {
            "chosen": np.full((4, 3, 64, 4), -1),
            "pairs": obs["oldpairs"],
            "refs": np.zeros((64, 2)),
            "states": np.zeros((64, 4, 1024)),
            "scores": np.ones((4, 3, 64, 4)),
            "latency": np.ones((4, 4, 32)),
            "general": np.zeros((24, 4)),
            "checks": np.zeros((2, 2)),
            "used": np.full(24, -1),
        }
        pol = policy.policy(obs, plan, raw)
        truth = data.labels()
        out = score.grade(plan, raw, pol, truth)
        result = verify.check(obs, plan, raw, pol, out, truth)
        self.assertTrue(result["absolute"])
        self.assertFalse(result["retrieval"])
        self.assertFalse(result["unique"])
        i = int(np.flatnonzero(plan["address"][1] != np.arange(64))[0])
        raw["chosen"][2, 0, i, 0] = i
        with self.assertRaises(ValueError):
            policy.policy(obs, plan, raw)
