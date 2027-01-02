import functools
import operator
import unittest

import numpy as np
from rtm_overlap_prior import Direct, bind, components, schedule, signature, support


class PriorTest(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(
            sorted(
                functools.reduce(
                    operator.iadd, [support(t) for t in ("train", "A", "B")], []
                )
            ),
            list(range(64)),
        )
        for t in ("train", "A", "B"):
            for v in schedule(t).values():
                self.assertEqual(sum(v), 512)
                self.assertTrue(min(v) > 0)

    def test_binding(self):
        rows = [(x, i, int(i == v)) for x, v in [("f", 2), ("q", 7)] for i in range(7)]
        self.assertEqual(bind(("f", "q"), reversed(rows)), 23)
        self.assertEqual(bind(("q", "f"), rows), 58)
        with self.assertRaises(ValueError):
            bind(("f", "q"), rows[:-1])
        with self.assertRaises(ValueError):
            signature([1] * 7)

    def test_estimation_finds_unseen_step(self):
        x = np.arange(1, 9)
        fit = Direct({i: components(i, 4) @ x for i in support("train")})
        self.assertEqual(fit.step, 4)
        np.testing.assert_allclose(fit.coef, x)
        for m in ("program", "uniform", "stale", "marginal"):
            self.assertGreater(fit.prior(6, m).min(), 0)
