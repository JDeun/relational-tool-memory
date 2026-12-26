import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tanager as t


class Parity(unittest.TestCase):
    def test_nonzero_third_moment(self):
        rho = Q(1, 3)
        law = t.prior(rho)
        self.assertEqual(law[(1, 1, 1)], Q(1, 6))
        self.assertEqual(law[(1, 1, -1)], Q(1, 12))
        self.assertEqual(t.marginals(rho)["BC"], [Q(1, 4)] * 4)
        with self.assertRaises(ValueError):
            t.prior(2)

    def test_third_sign_inferred_from_pair(self):
        m = (Q(1, 2), Q(-1, 3), Q(0))
        self.assertEqual(t.posterior(m, Q(1, 2)), (*m[:2], Q(-1, 12)))

    def test_known_truth_no_probe(self):
        fixed = {(1, -1, -1): Q(1)}
        self.assertEqual(t.plan(fixed, Q(0)), (None, {None: (1, -1, -1)}, 1))

    def test_uniform_ties(self):
        joint = dict.fromkeys(t.TRUTHS, Q(1, 8))
        self.assertEqual(t.predict(joint), (1, 1, 1))
        self.assertEqual(t.mode(joint), (1, 1, 1))
        ask, choices, net = t.plan(joint, Q(0))
        self.assertEqual(ask, 0)
        self.assertEqual(choices[-1], (-1, 1, 1))
        self.assertEqual(net, Q(7, 12))
        self.assertIsNone(t.plan(joint, Q(1, 12))[0])

    def test_joint_and_count_evidence(self):
        joint = t.evidence(Q(1, 2), (2, 2, 0))
        self.assertEqual(
            t.means(joint), t.posterior((Q(1, 2), Q(1, 2), Q(-1, 4)), Q(1, 2))
        )
        for i in range(3):
            a = t.branch(joint, i, 1)
            b = t.branch(joint, i, -1)
            for truth, p in joint.items():
                self.assertEqual(a[truth] + b[truth], p)
