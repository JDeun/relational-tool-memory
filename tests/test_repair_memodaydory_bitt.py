"""Small hand examples for BITT. No grid evaluation."""

import unittest

import rtm_repair_memodaydory_bitt as bitt


class BittTests(unittest.TestCase):
    def test_s_conditioned_state_and_copy(self):
        self.assertEqual(bitt.posterior((0,)), (3, 1, 1, 3))
        args = (0, 1), (1, 1, 0), (1, 1)
        self.assertEqual(bitt.emission(*args, 0), {"C0": 6, "C1": 6, "D": 6})
        self.assertEqual(bitt.emission(*args, 1), {"C0": 3, "C1": 7, "D": 6})
        self.assertEqual(bitt.emission(*args, 2), {"C0": 0, "C1": 8, "D": 6})

    def test_flip_and_requested_modes(self):
        self.assertEqual(bitt.answers((0, 1), (1, 1, 0)), [3, 2, 0, 2])
        self.assertEqual(bitt.answers((1,), (0, 0)), [0, 0, 1, 0])
        self.assertEqual(bitt.answers((0,), (0, 1)), [0, 1, 1, 1])

    def test_integer_elimination(self):
        rows = [[0, 3, 1, 1], [2, 1, 0, 0], [2, 4, 1, 1], [0, 0, 0, 0]]
        self.assertEqual(bitt.rank(rows), 2)
        self.assertEqual(bitt.rank(rows + [[2, 4, 1, 2]]), 3)

    def test_balanced_utility_and_strictness(self):
        self.assertEqual(bitt.strict_action((5, 4, 0, 4)), 1)
        self.assertIsNone(bitt.strict_action((4, 3, 0, 3)))
        self.assertIsNone(bitt.strict_action((0, 0)))

    def test_one_probe_restores_unknown_r(self):
        # G=0, R is fair, S=0 and C=R. A fresh D carries no information.
        before, probes = bitt.matrices((0,), (0,), 2, (2, 2, 0, 0))
        self.assertEqual(
            bitt.ranks(before, probes), {"before": 2, "C0": 3, "D": 2, "all": 3}
        )
        self.assertEqual(before[1], [0, 32, 32, 16])
        self.assertEqual(probes["C0"][1][1], [0, 16, 16, 16])
        self.assertEqual(probes["D"][1][1], [0, 8, 8, 4])
        first, second = (5, 3, 0, 0), (2, 0, 0, 6)
        key = bitt.apply(before, first)
        self.assertEqual(key, bitt.apply(before, second))
        bucket = {key: [first, second]}
        self.assertIsNone(bitt.collision(bucket, probes["D"]))
        example = bitt.collision(bucket, probes["C0"])
        self.assertEqual(example["value"], 1)
        self.assertEqual([row["action"] for row in example["pair"]], [0, 1])


if __name__ == "__main__":
    unittest.main()
