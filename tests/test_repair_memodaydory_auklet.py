import unittest

import rtm_repair_memodaydory_auklet as u


class Feedback(unittest.TestCase):
    def test_likelihood(self):
        table = u.mass(0.25, (0.42, -0.7), (0.315, 0.525), (0, 0.75))
        for t in table:
            self.assertAlmostEqual(sum(x[1] for x in t.values()), 1)
            self.assertAlmostEqual(sum(x[0] for x in t.values()), 0.4725)

    def test_forced(self):
        table = u.mass(0.75, (0.75, 0.75), (0.5625, -0.5625), (0, 0.75))
        self.assertEqual(u.action(table, False), 1)
        self.assertEqual(u.action(table, True), 2)

    def test_no_info(self):
        self.assertEqual(u.learn(1, 1, 1, 0), 1)
        self.assertLess(u.learn(1, 1, 1, 1 / 256), 1)
        self.assertEqual(u.sigmoid(-5000), 0)

    def test_access(self):
        d = u.world(358511, 5)
        self.assertEqual(d.words.shape, (20, 9))
        with self.assertRaises(ValueError):
            d.check(0, 0)

    def test_online(self):
        calls = []

        def check(i, a):
            calls.append((i, a))
            return 1

        v = u.plan(
            [[[0.75, 0.75], [0.5625, -0.5625]]] * 2, [[0, 0.75]] * 2, check, "explore"
        )
        self.assertEqual(calls, [(0, 2), (1, 2)])
        self.assertGreater(v[1, 2], v[0, 2])

    def test_same(self):
        self.assertAlmostEqual(u.sigmoid(0.4) + u.sigmoid(-0.4), 1)
