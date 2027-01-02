import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_dustmeregull as m


class Pulse(unittest.TestCase):
    def test_once(self):
        rng = np.random.default_rng(262966001)
        state = rng.dirichlet(np.ones(36)).reshape(3, 3, 2, 2)
        tabs = np.ones((3, 2, 2, 4)) / 8
        pool = np.vstack([np.eye(4)] * 2)

        def run(t):
            fn = m.intervention(t)
            return [fn(state, [0] * n, None, tabs, (0, 1, 0), pool) for n in range(6)]

        with patch.object(
            m.w,
            "choose",
            side_effect=lambda st, *_: (
                int(np.max(abs(st - m.c.product(st))) < 1e-9),
                {},
            ),
        ):
            left, right = run("memory"), run("analytic")
            self.assertEqual([i for i, _ in left], [0, 1, 2, 0, 1, 2])
            self.assertEqual([i for i, _ in right], [1, 1, 2, 0, 1, 2])
            self.assertEqual(sum(d["pulse"] for _, d in left), 1)

    def test_cuts(self):
        np.testing.assert_allclose(m.u.start(), m.u.compress(m.u.expanded(), 0))
