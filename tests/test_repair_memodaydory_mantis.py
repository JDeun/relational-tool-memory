import math
import unittest

import rtm_repair_memodaydory_mantis as m
import torch


class Column(unittest.TestCase):
    def test_reverse_noncommuting(self):
        # First update sets x to 2; the second adds a multiple of (1,1).
        # From (+/-1, +/-3, 0) and unit query x, this yields 3/4 or 9/4.
        q = torch.tensor([[1.0, 0.0, 0.0]] * 2, dtype=m.DT)
        k = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]] * 2, dtype=m.DT)
        b = torch.tensor([[1.0, 0.25]] * 2, dtype=m.DT)
        v = torch.tensor([[2.0, 0.0]] * 2, dtype=m.DT)
        u = torch.tensor([1.0, 3.0, 0.0], dtype=m.DT)
        raw = m.reverse(q, q[:, 1], b, k, v, u, torch.tensor([True, False]))
        self.assertEqual(raw.tolist(), [0.75, 2.25])

    def test_zero_gate(self):
        q = torch.eye(3, dtype=m.DT)
        u = torch.tensor([1.0, 2.0, 3.0], dtype=m.DT)
        k = torch.ones(3, 1, 3, dtype=m.DT)
        raw = m.reverse(
            q,
            torch.full_like(u, math.log(0.5)),
            torch.zeros(3, 1, dtype=m.DT),
            k,
            torch.ones(3, 1, dtype=m.DT),
            u,
            torch.tensor([True, False, True]),
        )
        torch.testing.assert_close(raw, torch.tensor([0.5, -1.0, 1.5], dtype=m.DT))

    def test_layout(self):
        full = torch.arange(24).reshape(1, 4, 3, 2)
        cells = m.remaining(full)
        self.assertEqual(cells[0, 0].tolist(), [1, 3, 5])
        self.assertEqual(cells[0, -1].tolist(), [19, 21, 23])
        full.fill_(-1)
        self.assertEqual(int(cells.min()), 1)
        self.assertEqual(cells.numel(), 21)

    def test_feedback(self):
        stack = m.t.make(358621)
        signs = torch.tensor([-1.0, 1.0], dtype=m.DT)
        u = torch.tensor([0.01, 0.02, -0.03], dtype=m.DT)
        ref = m.initial(stack, signs, u, "physical")
        folded = m.initial(stack, signs, u, "compact")
        self.assertEqual(m.storage(folded)["layer2_without_tail_bytes_per_row"], 169)
        self.assertEqual(m.storage(ref)["layer2_without_tail_bytes_per_row"], 192)

        def gate(h):
            return torch.where(
                h[:, 0] > 0, -torch.ones_like(signs), torch.ones_like(signs)
            )

        for i in (2, 7, 4):
            token = torch.tensor([i, i])
            out = m.step(stack, ref, token, u, gate, "physical")
            reduced = m.step(stack, folded, token, u, gate, "compact")
            self.assertEqual(out.m.tolist(), reduced.m.tolist())
            self.assertLess(
                max(v.max().item() for v in m.differences(out, reduced, u).values()),
                1e-10,
            )
            torch.testing.assert_close(
                out.saved[1].state[:, 0, :, 0], out.m[:, None] * u
            )
            ref, folded = out.saved, reduced.saved
            self.assertEqual(folded[1].cells.untyped_storage().nbytes(), 2 * 21 * 8)
            self.assertEqual(folded[1].positive.dtype, torch.bool)

    def test_post_read_only(self):
        stack = m.t.make(358622)
        signs = torch.ones(2, dtype=m.DT)
        u = torch.tensor([0.03, -0.01, 0.02], dtype=m.DT)
        ref = m.initial(stack, signs, u, "physical")
        token = torch.tensor([5, 6])
        plus = m.step(stack, ref, token, u, lambda _: signs, "physical")
        minus = m.step(stack, ref, token, u, lambda _: -signs, "physical")
        self.assertTrue(torch.equal(plus.h4, minus.h4))
        self.assertTrue(torch.equal(plus.h3, minus.h3))
        self.assertFalse(torch.equal(plus.saved[1].state, minus.saved[1].state))
        self.assertTrue(
            torch.equal(
                m.remaining(plus.saved[1].state), m.remaining(minus.saved[1].state)
            )
        )
