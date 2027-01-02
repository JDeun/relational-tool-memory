import unittest

import rtm_repair_memodaydory_towline as t


class TowlineTest(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(t.terminal([1, 1]), (32, 0))
        self.assertEqual(t.terminal([1] * 4), (48, 0))
        self.assertEqual(t.choices([3, 5, 4], 2), (3, (0, 1)))

    def test_value(self):
        for v in ([3, 1, 2, 5], [0, 1], [5, 4], [1, 0, 0, 1]):
            gain, i = t.terminal(v)
            self.assertEqual(gain, t.payoff(v, i))
            self.assertEqual(gain, max(t.payoff(v, j) for j in range(len(v))))

    def test_separate_stages(self):
        w = [(2, 2), (2, 0), (0, 2), (1, 1), (1, 1)]
        values, actions = t.returns(w)
        self.assertEqual(values, [64, 128, 64])
        self.assertEqual(actions, [[0], [0, 1], [0, 0]])
        self.assertEqual(t.choices(values, 4), (124, (1,)))

    def test_means(self):
        cases = [((0, 1, 1, 0), ((4, 3), (1, 1))), ((1, 0, 0, 1), ((4, 3), (3, 0)))]
        ids, z = next(t.pools(cases, ()))
        self.assertEqual(ids, [0, 1])
        self.assertEqual(z, [(8, 6), (4, 1)])
        self.assertEqual(len(list(t.pools(cases, (3,)))), 2)
