import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_shoveler as s


class Hand(unittest.TestCase):
    def test_posterior(self):
        self.assertEqual(s.weights(0, 1, 6), (60, 60))
        self.assertEqual(s.weights(1, 0, 4), (40, 72))
        self.assertEqual(sum(m for _, m in s.latent((0, 1, 0, 1), 1, 4)), 16**4)

    def test_exact_opposition(self):
        for error in (1, 15):
            obs = (0, 1, 0, 1)
            w = (1, 1)
            total = 2 * 16**5
            hit, maps = s.decisions(w, 0, obs, 0, 0, error)
            self.assertEqual(
                [Q(h, total) for h in hit], [Q(1, 2), Q(15, 16), Q(1, 2), Q(1, 2)]
            )
            self.assertEqual(s.pick(hit, total), 1)
            self.assertEqual(maps[1], (0, 1) if error == 1 else (1, 0))
            bad = s.decisions(w, 0, obs, 0, 0, 16 - error)[1]
            cells = s.enumerate_joint(w, 0, s.latent(obs, 0, 0), error)
            self.assertEqual(Q(s.evaluate(cells, 1, bad[1]), total), Q(1, 16))
            s.verify(cells, hit, maps, total)

    def test_constant_ending(self):
        hit, maps = s.decisions((3, 1), 1, (0, 1, 1, 1), 4, 0, 6)
        self.assertEqual(hit, [4 * 16**5] * 4)
        self.assertEqual(s.pick(hit, 4 * 16**5), 0)
        self.assertEqual(maps[0][0], 0)

    def test_known_a(self):
        obs = (0, 1, 0, 1)
        hit, rules = s.decisions((1, 0), 0, obs, 4, 0, 10)
        self.assertEqual(Q(hit[0], 16**5), Q(3, 4))
        self.assertEqual(Q(hit[2], 16**5), Q(7, 8))
        self.assertEqual(s.pick(hit, 16**5), 2)
        s.verify(
            s.enumerate_joint((1, 0), 0, s.latent(obs, 4, 0), 10), hit, rules, 16**5
        )

    def test_tie_and_cost(self):
        self.assertEqual(s.pick([32, 33, 33, 33], 64), 0)
        self.assertEqual(s.pick([32, 33, 33, 33], 64, paid=False), 1)
        self.assertEqual(s.pick([48, 40, 45, 45], 64, always=True), 2)

    def test_noisy_endpoints(self):
        obs = (1, 0, 1, 0)
        w = (40, 72)
        hit, maps = s.decisions(w, 1, obs, 2, 1, 6)
        cells = s.enumerate_joint(w, 1, s.latent(obs, 2, 1), 6)
        s.verify(cells, hit, maps, 112 * 16**5)
