"""Synthetic grouped-head replay of a single evidence write inside the loop."""

import math
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_pair as pair
    from rtm_repair_memodaydory_model import Dory, recurrent, unit
    from rtm_repair_memodaydory_pulse_model import Pulse
    from test_repair_memodaydory_compact import toy


def explicit(net, tokens, marks, event, arm):
    """Independent dense prefill, transporting full key-by-value matrices."""
    original = net.gdp
    calls, diagnostic = [], []

    def gdp(q, k, v, log_g, beta):
        calls.append(True)
        out = recurrent(q, k, v, log_g, beta)
        if len(calls) != 2:  # toy has one GDP in each of prefix, loop and suffix
            return out
        _, _, groups, dim = q.shape
        copies = v.size(-2) // groups
        eye = torch.eye(dim, dtype=q.dtype)
        for row, (last, selected, other) in enumerate(marks.tolist()):
            at = event[row]
            a = k[row, selected, -1]
            b = torch.nn.functional.normalize(k[row, other, -1], dim=-1)
            proj = eye - b.unsqueeze(-1) * b.unsqueeze(-2)
            if arm != 5:
                a = (proj @ a.unsqueeze(-1)).squeeze(-1)
            direction = torch.nn.functional.normalize(a, dim=-1)
            lhs = direction.repeat_interleave(copies, dim=0)
            rhs = v[row, selected, -1] - v[row, other, -1]
            cap = 0.05 * math.sqrt(dim) * out[row, at].norm(dim=-1)
            length = torch.minimum(cap, rhs.norm(dim=-1))
            rhs = torch.nn.functional.normalize(rhs, dim=-1) * length[:, None]
            edit = lhs.unsqueeze(-1) * rhs.unsqueeze(-2)
            if arm == 10:
                edit = -edit
            ratio = edit.flatten(1).norm(dim=-1) / cap
            changes = torch.zeros_like(out[row])
            for t in range(at, last + 1):
                if t > at:
                    edit = log_g[row, t].exp()[:, None, None] * edit
                    if arm <= 7:
                        for j in range(k.size(2)):
                            key = unit(k[row, t, j]).repeat_interleave(copies, dim=0)
                            outer = key.unsqueeze(-1) * key.unsqueeze(-2)
                            step = eye - beta[row, t, j, :, None, None] * outer
                            edit = step @ edit
                            if arm == 7:
                                edit = proj.repeat_interleave(copies, dim=0) @ edit
                if arm != 8 or t == last:
                    query = unit(q[row, t]).repeat_interleave(copies, dim=0)
                    delta = (query.unsqueeze(-2) @ edit).squeeze(-2)
                    changes[t] = delta / math.sqrt(dim)
            out[row] += changes
            diagnostic.append(
                [
                    ratio.max(),
                    changes[last].norm(),
                    changes[at].norm(),
                    changes.norm(),
                    at,
                ]
            )
        return out

    net.gdp = gdp
    try:
        score = pair.apply(net, tokens, marks, "base", None)
        return score, score.new_tensor(diagnostic)
    finally:
        net.gdp = original


@unittest.skipIf(torch is None, "requires torch")
class PulseModel(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.tokens = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, 7, 8, 0, 0],
                [1, 2, 3, 4, 9, 6, 7, 8, 0, 0],
                [1, 8, 6, 7, 4, 3, 2, 9, 5, 0],
                [1, 8, 6, 7, 4, 3, 6, 9, 5, 0],
            ]
        )
        self.event = [4, 4, 6, 6]
        self.marks = torch.tensor([[7, 1, 2], [7, 2, 1], [8, 2, 4], [8, 4, 2]])
        cfg, weights, self.params = toy(torch.float32)
        self.net = Pulse(cfg, weights)
        self.dense = Dory(cfg, weights)

    def evaluate(self, arm):
        key = {1: "directX", 2: "directZ", 3: "directX", 4: "rtm", 11: "directX"}
        params = self.params.get(key.get(arm))
        score, diag = self.net.evaluate(self.tokens, self.marks, arm, params)
        self.assertEqual(score.shape, (4,))
        self.assertEqual(diag.shape, (4, 5))
        self.assertTrue(torch.isfinite(score).all() and torch.isfinite(diag).all())
        return score, diag

    def test_original_routes(self):
        for arm, name in enumerate(("base", "directX", "directZ", "strongX", "rtm")):
            with self.subTest(arm=arm):
                weights = self.params["directX" if arm == 3 else name]
                ref = pair.apply(self.dense, self.tokens, self.marks, name, weights)
                score, diag = self.evaluate(arm)
                torch.testing.assert_close(score, ref, atol=2e-5, rtol=0)
                self.assertFalse(diag.any())

    def test_grouped_heads_and_event(self):
        for arm in range(5, 11):
            with self.subTest(arm=arm):
                ref, expected = explicit(
                    self.dense, self.tokens, self.marks, self.event, arm
                )
                score, diag = self.evaluate(arm)
                torch.testing.assert_close(score, ref, atol=2e-5, rtol=0)
                torch.testing.assert_close(diag, expected, atol=1e-9, rtol=5e-5)
                self.assertEqual(diag[:, 4].tolist(), self.event)
                self.assertTrue(((diag[:, 0] > 0) & (diag[:, 0] <= 1.00001)).all())
                self.assertTrue((diag[:, 1] > 0).all())
                if arm == 8:
                    self.assertFalse(diag[:, 2].any())
                    torch.testing.assert_close(diag[:, 1], diag[:, 3])
                else:
                    self.assertTrue((diag[:, 2] > 0).all())
                    self.assertTrue((diag[:, 3] > diag[:, 1]).all())

    def test_retained_reverse_hybrid_and_reset(self):
        base, _ = self.evaluate(0)
        strong, _ = self.evaluate(3)
        final, end = self.evaluate(8)
        retained, full = self.evaluate(9)
        reverse, rev = self.evaluate(10)
        hybrid, both = self.evaluate(11)
        torch.testing.assert_close(end[:, 1], full[:, 1], atol=1e-10, rtol=1e-5)
        torch.testing.assert_close(rev, full)
        torch.testing.assert_close(both, full)
        torch.testing.assert_close(hybrid - retained, strong - base)
        for other in (base, reverse, final):
            self.assertFalse(torch.equal(retained, other))
        self.assertTrue(torch.equal(self.evaluate(0)[0], base))
        repeated, diag = self.evaluate(9)
        self.assertTrue(torch.equal(repeated, retained))
        self.assertTrue(torch.equal(diag, full))

    def test_reject_invalid_then_recover(self):
        reference, _ = self.evaluate(9)
        tok, marks = self.tokens, self.marks
        identical = tok.clone()
        identical[1] = identical[0]
        early = tok.clone()
        early[3, 4] += 1
        bad = marks.clone()
        bad[1, 1:] = marks[0, 1:]
        for ids, loc, arm in (
            (identical, marks, 9),
            (early, marks, 9),
            (tok, bad, 9),
            (tok, marks[:, [0, 2, 1]], 9),
            (tok, marks[:, :2], 9),
            (tok[:3], marks[:3], 9),
            (tok.float(), marks, 9),
            (tok, marks, -1),
            (tok, marks, 12),
            (tok, marks, 11),
        ):
            with self.assertRaises(ValueError):
                self.net.evaluate(ids, loc, arm, None)
        with self.assertRaises(ValueError):
            self.net.evaluate(tok, marks, 9, self.params["directX"])
        self.assertTrue(torch.equal(self.evaluate(9)[0], reference))
