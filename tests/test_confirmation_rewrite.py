import unittest

import torch

from research.runtime.rtm_reversible_cause_write import ReversibleCauseWrite


class TestReversibleCauseWrite(unittest.TestCase):
    def test_contradiction_and_return(self):
        a = torch.tensor([[0.5, 0.25, 0.25]], dtype=torch.float64)
        b = torch.zeros_like(a)
        saved = a.clone()
        m = ReversibleCauseWrite()
        v, g = m(a, a, b)
        self.assertTrue(torch.equal(v, b) and float(g) == 1.0)
        v, g = m(a, a, a)
        self.assertTrue(
            torch.equal(v, saved) and torch.equal(a, saved) and float(g) == 0.0
        )

    def test_equivariance(self):
        r, a, b = torch.rand((3, 32, 3), dtype=torch.float64) / 3
        m = ReversibleCauseWrite()
        out, g = m(r, a, b)
        changed, h = m(*(x.roll(1, -1) for x in (r, a, b)))
        self.assertTrue(torch.equal(g, h) and torch.equal(out.roll(1, -1), changed))
        torch.testing.assert_close(out, (1 - g) * r + g * b)
        torch.testing.assert_close(m(r[:1], a[:1], b[:1])[0], out[:1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            ReversibleCauseWrite.complete(torch.ones(3))
        with self.assertRaises(ValueError):
            ReversibleCauseWrite.complete(torch.tensor([float("nan"), 0.0, 1.0]))
