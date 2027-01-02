import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_poplar as p
import torch


class Poplar(unittest.TestCase):
    def test_structure(self):
        a = [["401...."]]
        b = [["423...."]]
        self.assertEqual(p.mismatch(a, b), 1)
        self.assertEqual(p.mismatch(a, b, True), 0)
        self.assertEqual(p.mismatch(a, [["523...."]], True), 1)

    def test_lookup(self):
        z = p.f.ROOTS[0]
        z2 = p.f.observe(z, 0, 1)
        decisions = [{z: (1, 0), z2: (0, 2)}, {z: (3, 1), z2: (0, 1)}]
        act, ans = p.pair_lookup(
            decisions, torch.tensor([1, 0]), torch.tensor([z, z2], dtype=p.DT)
        )
        self.assertEqual(act.tolist(), [3, 0])
        self.assertEqual(ans.tolist(), [1, 2])

    def test_leaf(self):
        stack = p.a.t.make(1745996)
        params = [v * 0 for v in p.e.parameters(1745997)]
        params[-1][6] = 1
        params[-1][0] = 3
        d = [{z: (0, 3) for z in p.f.ROOTS}]
        for mode, guess in [
            ("matrix", "1"),
            ("matrix_exact", "1"),
            ("v_act_pair_ans", "3"),
            ("pair_act_v_ans", "1"),
        ]:
            trees, _ = p.branch(stack, params, mode, [F(1, 2)], d)
            self.assertEqual(trees, [[guess + "......"] * 8])

    def test_follow(self):
        stack = p.a.t.make(1745996)
        params = [v * 0 for v in p.e.parameters(1745997)]
        params[-1][6] = 1
        d = {z: (1, 3) for z in p.f.ROOTS}
        d.update({p.f.observe(z, 0, s): (0, 2) for z in p.f.ROOTS for s in (-1, 1)})
        trees, _ = p.branch(stack, params, "pair_act_v_ans", [F(1, 2)], [d])
        self.assertEqual(trees, [["411...."] * 8])
