import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sturgeon as m


class SignTransfer(unittest.TestCase):
    def setUp(self):
        self.p = (Q(1, 3), Q(1, 3), Q(1, 6), Q(1, 6))

    def test_product_preserves_marginals(self):
        p = (Q(2, 5), Q(1, 5), Q(1, 10), Q(3, 10))
        q = m.drop_correlation(p)
        self.assertEqual(m.marginals(p), m.marginals(q))
        self.assertEqual(q[0] * q[1], q[2] * q[3])
        self.assertNotEqual(p, q)

    def test_unprobed_sign(self):
        # E[AB]=1/3, E[B | observed A noisy] = observed / 4.
        for w in (-1, 1):
            row = m.transfer(self.p, w)
            self.assertEqual(row["+"]["other_positive"], "5/8")
            self.assertEqual(row["-"]["other_positive"], "3/8")
            self.assertEqual(row["-"]["other_choice"], -1)
            self.assertEqual(
                m.transfer(m.drop_correlation(self.p), w)["-"]["other_positive"], "1/2"
            )

    def test_reflect_unequal_depth(self):
        point = (Q(1), Q(), Q(), Q())
        opposite = (Q(), Q(1), Q(), Q())
        node = m.lamp.inspect(point, 1, lambda p: m.lamp.stop(p, m.HALF))
        # One extra check only after a negative reply.
        extra = m.lamp.fixed(point, (-1,), m.HALF)
        node = node._replace(children=(extra, node.children[1]), count=Q(9, 8))
        self.assertEqual(m.reflect(m.reflect(node)), node)
        self.assertEqual(m.evaluate(node, point), m.Value(Q(1), Q(9, 8)))
        self.assertEqual(m.evaluate(m.reflect(node), opposite), m.evaluate(node, point))
        self.assertEqual(m.evaluate(node, opposite), m.Value(Q(), Q(15, 8)))

    def test_coin_before_probing(self):
        a, b = m.Value(Q(3, 4), Q(1)), m.Value(Q(1, 4), Q(2))
        self.assertEqual(m.average(a, b).net(Q(1, 6)), Q(1, 4))

    def test_pair(self):
        tree = m.lamp.fixed(self.p, (1, -1), m.HALF)
        self.assertEqual(m.evaluate(tree, self.p), m.Value(Q(7, 8), Q(2)))
