"""Swapping slots must preserve the logical gradient order and current query."""

import unittest

import rtm_age_audit_placement as a
import torch


class ExchangeTests(unittest.TestCase):
    def test_offset(self):
        model = object.__new__(a.Exchanged)
        model.basis = torch.eye(8, dtype=torch.float64)
        model.lengths = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        query = torch.ones(1, 4, dtype=torch.float64)
        mem = torch.arange(16, dtype=torch.float64).reshape(1, 2, 8).requires_grad_()
        out = model.offset(query, mem)
        ref = a.w.query.Query.offset(model, query, mem)
        torch.testing.assert_close(out[:, 0], ref[:, 1] / 2)
        torch.testing.assert_close(out[:, 1], ref[:, 0] * 2)
        torch.testing.assert_close(out[:, 2], ref[:, 2])
        gradient = torch.autograd.grad(out[:, 0].sum(), mem)[0]
        self.assertFalse(gradient[:, 0].any())
        torch.testing.assert_close(
            gradient[:, 1], torch.full_like(gradient[:, 1], 8**-0.5)
        )
