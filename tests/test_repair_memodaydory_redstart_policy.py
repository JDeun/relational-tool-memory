import unittest

import rtm_repair_memodaydory_redstart_policy as r


class Hand(unittest.TestCase):
    def setUp(self):
        self.audit = [[0, int(i < 6)] for i in range(16)]
        self.triples = [
            [k, k ^ int(i < 6), k ^ int(i < 2)] for k in (0, 1) for i in range(16)
        ]
        self.pairs = [[k, s] for k, z, s in self.triples]
        self.ctx = r.belief(self.audit, self.pairs, self.triples)
        self.values = {
            "word": [0, 1, 0, 1],
            "small": [[0, 1, 0, 1], [1, 0, 0, 1]],
            "unknown": [True, True, True],
            "lin4": [1, 1, 1, 0],
            "l0": [1, 0, 1, 0],
            "removed": [[0, 1, 0, 1]] * 2,
            "position": [0.25, 0.75],
        }

    def test_conditioning(self):
        self.assertEqual(self.ctx.marginal, (1 / 8, 7 / 8))
        self.assertEqual(self.ctx.conditional[0], (0.5 / 11, 4.5 / 7))
        self.assertEqual(self.ctx.conditional[1], (2.5 / 7, 10.5 / 11))
        self.assertEqual(self.ctx.mixed[1][0], (2.5 / 7 + 1 / 8) / 2)
        self.assertRaises(
            ValueError, r.belief, self.audit, self.pairs, self.triples[::-1]
        )

    def test_write_is_frozen_after_passive(self):
        out, scores, masks = r.compile_one("alwaysS", self.values, self.ctx, 1, 0)
        self.assertEqual(out["route"], [[1, 1], [2, 2]])
        self.assertEqual(out["action"], [1, 1])
        self.assertEqual(out["post"], out["bits"])
        self.assertEqual(masks, [1, 1])
        self.assertEqual(len(scores), 7)
        self.assertEqual(scores[0], 3 / 8)
        self.assertEqual(scores[1], 0.5)
        self.assertNotEqual(scores[2], scores[3])
        inv, probabilities, _ = r.compile_one("alwaysS", self.values, self.ctx, 1, 1)
        self.assertEqual(probabilities, scores)
        self.assertEqual(inv["base"], 1 - out["base"])

    def test_fallback_and_word(self):
        self.values["small"][0] = [0.25, 0.26, 0.8, 0.49]
        self.assertEqual(r.read("full", self.values, 0), ((0.25, 0, 1, 0), 1, 13))
        self.values["unknown"] = [False, True, False]
        self.assertEqual(r.read("full", self.values, 0), ((0, 0, 0, 1), 1, 21))
        self.values["unknown"] = [False] * 3
        self.assertEqual(r.read("internal", self.values, 0), ((0, 1, 0, 1), 0, 16))
        self.assertEqual(r.read("allSmall", self.values, 1), ((1, 0, 0, 1), 2, 1))

    def test_controls(self):
        self.assertEqual(
            r.read("position", self.values, 1), ((0, 1, 0.25, 0.75), 3, 48)
        )
        self.assertEqual(r.read("hybrid", self.values, 1), ((1, 0, 1, 0), 3, 12))
        self.assertEqual(r.read("opposite", self.values, 1)[1], 1)
        self.assertRaises(
            ValueError, r.compile_one, "offNext", self.values, self.ctx, 1, 0
        )
        out, scores, _ = r.compile_one("offNext", self.values, self.ctx, 1, 0, [3, 0])
        self.assertEqual(out["action"], [3, 0])
        self.assertEqual(scores[4], scores[5])
        self.assertEqual(scores[5], scores[6])
        self.assertEqual(out["route"], [[3, 3], [3, 3]])
