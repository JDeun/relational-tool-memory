import unittest

import rtm_repair_memodaydory_mullet as m
import torch


class Test(unittest.TestCase):
    def test_random_budget(self):
        w = m.t.World(918211, 6, 4, (0.2,), 0.65)
        for n in (0, 1, 14, 24):
            self.assertEqual(int(m.controls(w, n, 98121).count_nonzero()), n)
        with self.assertRaises(ValueError):
            m.controls(w, 25, 112)

    def test_random_selection(self):
        w = m.t.World(918212, 4, 6, (0.32,), 0.65)
        log = m.controls(w, 17, 98122)
        w._z *= -1
        torch.testing.assert_close(m.controls(w, 17, 98122), -log)

    def test_teacher_equivalence(self):
        w = m.t.World(918213, 5, 7, (0.1,), 0.67)
        a = torch.zeros((7, 5))
        f = m.t.Native(a, a, a, a)
        h = torch.tensor([0.03, 0.17], dtype=m.DT)
        r, z = m.rollout(None, f, w, h, 0.67, None, "teacher", True)
        q = m.t.play(w, None, None, h, 0.67, m.COST, None, "teacher")
        torch.testing.assert_close(r, q)
        self.assertTrue(torch.equal(r.take, z != 0))

    def test_center(self):
        t = m.t
        t.b.t.setup()
        stack = t.b.t.make(918214)
        step = t.ordinary(stack, 918215, 4, 2, 24).at(0)
        x = torch.ones((4, 7), dtype=m.DT)
        fit = (torch.ones((7, 8), dtype=m.DT), torch.arange(9, dtype=m.DT))
        clean = m.standard(stack.nets[1], step)
        y = m.score(stack.nets[1], step, clean, x, fit, "removed", True)
        torch.testing.assert_close(y, torch.full_like(y, 8.0))
        a = m.score(stack.nets[1], step, clean, x, fit, "internal", True)
        b = m.score(stack.nets[1], step, clean, x, fit, "folded", True)
        torch.testing.assert_close(a, b)
