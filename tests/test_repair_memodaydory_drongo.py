import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_drongo as d


class Ranks(unittest.TestCase):
    def test_independent_rounding(self):
        a, b = (0,) * 6, (0, 1, 1, 0, 0, 0)
        options = d.candidates(a, [(Q(1, 3), a), (Q(2, 3), b)])
        self.assertEqual(len(options), 6)
        counts = {(r[1].count(0), r[2].count(0)) for r in options}
        self.assertEqual(counts, {(0, 0), (1, 3), (1, 4), (2, 3), (2, 4), (5, 10)})

    def test_no_mixture(self):
        a = (1,) * 6
        self.assertEqual(d.candidates(a, [(Q(1), a)]), [d.fixed(a)])

    def test_noisy_rank(self):
        # At k=1, two of five ranks use A. For fair reports these are
        # exactly two of 32 sequences. The latent channel here is always A.
        rule = list(d.fixed((1,) * 6))
        rule[1] = (0, 0, 1, 1, 1)
        hit, requests = d.ordered(Q(1), Q(1, 2), Q(1, 2), rule)
        self.assertEqual(hit, Q(17, 32))
        self.assertEqual(requests, 0)

    def test_one_request_on_conflict(self):
        device = (Q(1, 2), Q(1), Q(1))
        rule = d.fixed((3,) * 6)
        table = [d.c.row(*device, k) for k in range(6)]
        result = d.assess(device, [table, table], (1, 1), rule)
        self.assertEqual(result["same"]["hit"], 1)
        self.assertEqual(result["shift"]["requests"], Q(1, 2))
        self.assertEqual(result["worst"], d.c.FEE / 2)
