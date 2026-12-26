import unittest

import numpy as np
import rtm_repair_memoupdate_policy as p
from test_repair_memoaudit_policy import example as previous


def example():
    z = previous()
    mass = p.prior_counts()
    plan, gap = p.rule(mass)
    return dict(
        z,
        mass=mass,
        plan=plan,
        advantage=gap,
        groups=p.groups(),
        options=np.array(p.OPTIONS),
    )


class PlanTest(unittest.TestCase):
    def test_symmetry(self):
        z = example()
        plan = z["plan"]
        reverse = plan.swapaxes(0, 1).swapaxes(2, 3)
        np.testing.assert_array_equal(plan, np.array([0, 2, 1])[reverse])
        self.assertFalse(plan[..., 4].any())
        np.testing.assert_array_equal(plan[0, 4, 0, 2], [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(plan[2, 2, 1, 1], 0)
        self.assertTrue((abs(z["advantage"]) <= 0.3000001).all())

    def test_folds(self):
        g = p.groups()
        self.assertTrue(all(len(set(row)) == 6 for row in g))
        np.testing.assert_array_equal(np.bincount(g.flatten()), 6)
        np.testing.assert_array_equal(np.bincount(g[:, :4].flatten()), 4)

    def test_switch(self):
        z = example()
        plan = z["plan"]
        self.assertTrue(((plan[..., 0] != plan[..., 1]) & (plan[..., 1] != 0)).any())
        self.assertTrue(((plan[..., 0] != plan[..., 2]) & (plan[..., 2] != 0)).any())
