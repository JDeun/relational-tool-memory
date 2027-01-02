import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_jayhawk as j
import rtm_repair_memodaydory_ravenwing as r


class Suffix(unittest.TestCase):
    def test_compare(self):
        for k in range(2, 5):
            obs = j.costs(k, 4, 2)
            rows = []
            for seq in product(range(k), repeat=4):
                s = r.kept(seq, k, True)
                n = [sum(i == t for i, _ in s) for t in range(4)]
                rows.append(
                    (
                        r.formula(seq, k, False),
                        len(s),
                        sum(min(a, 2) for a in n),
                        sum(a > 2 for a in n),
                    )
                )
            self.assertEqual(
                list(map(Q, obs["mean"])),
                [Q(sum(v), len(rows)) for v in zip(*rows, strict=True)],
            )
            self.assertEqual(obs["max"], list(map(max, zip(*rows, strict=True)))[:3])
