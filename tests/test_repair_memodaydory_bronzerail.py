import unittest

import numpy as np
import rtm_repair_memodaydory_bronzerail as m


class Donor(unittest.TestCase):
    def test_leader(self):
        self.assertEqual(len(set(m.ARMS)), 33)
        for j in (1, 2, 3):
            for t in range(7):
                self.assertEqual(
                    m.rules("memory", j, t) + m.rules("recent", j, t), 0.25
                )
                self.assertEqual(m.rules("early", j, t) + m.rules("late", j, t), 0.25)
                self.assertEqual(m.rules("start", j, t) + m.rules("later", j, t), 0.25)
                self.assertEqual(m.rules("external", j, t), m.rules("memory", j, t))
                self.assertEqual(m.rules("longhigh", j, t), 3 * m.rules("memory", j, t))

    def test_capped(self):
        p = np.array([0.15, 0.4, 0.2, 0.25])
        s = m.base.encode(p)
        out = []
        for other in [False, True]:
            out.append(m.decode(m.transition(s, (np.ones(4), p, 1, 0.25, True, other))))
        np.testing.assert_allclose(out[0], p + [0.05, -0.05, 0, 0])
        np.testing.assert_allclose(out[1], p + [0.05, 0, 0, -0.05])

    def test_pair(self):
        plan = m.schedule(np.random.default_rng(138499985))
        self.assertEqual(len(plan), 9)
        self.assertEqual(plan[5], plan[6])
        self.assertEqual(plan[7], plan[8])

    def test_equal_rule(self):
        t = np.log(np.array([2.0, 1.0, 1.0]))
        pi = np.full(4, 0.25)
        u = np.array([1.0, 0.9, 1.2, 1.1])
        q = m.transition(t, (u, pi, 1, 0.25, False, False))
        np.testing.assert_allclose(
            q, m.base.next_odds(t, (u, pi, 0.2, (1, 1.0), "memory"))
        )
        self.assertEqual(m.rules("memory", 2, 0), 0.0)
