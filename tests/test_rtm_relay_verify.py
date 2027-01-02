import unittest

from rtm_relay_verify import METHODS, check, delta, hits, paired, passes, stats, truth


class Scoring(unittest.TestCase):
    def test_truth(self):
        self.assertEqual(truth([2, 0, 3, 1, 2, 0]), (2, 3))
        self.assertEqual(hits(11, (2, 3)), (True, True, True))
        self.assertEqual(hits(11, (2, 2)), (True, False, False))

    def test_threshold(self):
        d = delta([True, False, True], [False, True, False])
        self.assertEqual((d["gain"], d["loss"], d["worst"]), (2, 1, 0))

    def test_trace(self):
        t = [0, 1, 2, 3, 1, 2]
        check([2, 2, 1, 6, -1, -1, 1, 1], t)
        check([0, 0, 0, 1] * 2, t)
        for record in [
            [-1, -1, 1, 1] * 2,
            [0, 1, 2, 2] * 2,
            [3, 3, 0, 0, 4, 1, 0, 0],
            [3, 3, 1, 0, -1, -1, 1, 0],
        ]:
            with self.assertRaises(AssertionError):
                check(record, t)

    def test_cost(self):
        s = stats([[0, 0, 0, 1, -1, -1, 0, 0], [0, 0, 0, 1] * 2], [(0, 0), (0, 1)])
        self.assertEqual(s["ask"], 1)
        self.assertEqual(s["fixed"], [2, 1, 1])
        self.assertEqual(s["utility"], 0.96)

    def test_joint_and_marginal(self):
        def gate(n):
            q = paired([[0, 0, 0, 1]] * n, [[0, 0, 0, 4]] * n, [(0, 1)] * n)
            return {k: {"versus": {"hits": q}} for k in METHODS}

        self.assertTrue(passes(gate(2)))
        self.assertFalse(passes(gate(1)))
