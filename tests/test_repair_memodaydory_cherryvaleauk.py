import unittest

import numpy as np
import rtm_repair_memodaydory_cherryvaleauk as x


class Match(unittest.TestCase):
    def test_terminal(self):
        rng = np.random.default_rng(264566001)
        state = rng.dirichlet(np.ones(36)).reshape(3, 3, 2, 2)
        tabs = rng.random((3, 2, 2, 4))
        tabs[1] = tabs[0]
        pool = np.vstack([np.eye(4), np.eye(4)])
        answers = [
            x.policy(t)(state, [0] * 23, None, tabs, (1, 0, 1), pool)[0]
            for t in ("memory", "analytic", "greedy", "no_floor", "full")
        ]
        self.assertEqual(len(set(answers)), 1)

    def test_equal(self):
        t = np.ones((3, 2, 2, 4)) / 8
        pool = np.vstack([np.eye(4), np.eye(4)])
        self.assertEqual(
            x.policy("greedy")(x.u.start(), [], None, t, (0, 1, 1), pool)[0], 0
        )
