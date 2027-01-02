import unittest

import rtm_repair_memodaydory_aquila as a
import torch


class TestUpdates(unittest.TestCase):
    def test_unused(self):
        b = torch.zeros(2, 4, 3, 2)
        c = b.clone()
        c[:, 2] = 1
        self.assertEqual(a.unseen_changes(b, c, 4), 0)
        self.assertEqual(a.unseen_changes(b, c, 2), 1)
        c[:, 3] = 2
        self.assertEqual(a.unseen_changes(b, c, 7), 1)

    def test_count(self):
        self.assertEqual(
            a.angles([(True, 0), (False, 1)], [(False, 1), (False, 2)]), (1, 2)
        )

    def test_sign(self):
        m = [1, 68, 80]
        self.assertEqual(a.s.encode(64, m), 6)
        self.assertEqual(a.s.encode(1, m), 1)

    def test_tie(self):
        values = {
            k: {"net": int(k in ("matrix", "exact"))}
            for k in (
                "matrix",
                "exact",
                "linear",
                "nonlinear",
                "table",
                "output",
                "latest_known",
            )
        }
        self.assertFalse(a.comparison(values, "net")["strict"])

    def test_repeat(self):
        ids = torch.tensor([0, 4])
        x = a.y.signs(ids)
        ctx = a.y.u.context(19, x)
        t = torch.arange(24, dtype=torch.double) / 31
        w = a.y.write(ctx[1], x, t)
        ref = w.clone()
        state = ids.clone()
        for m in (6, 1, 6, 1):
            state = a.y.correct(ctx[1], w, state, m, t)
        self.assertTrue(torch.equal(ref, w))
        self.assertTrue(torch.equal(state, ids))
