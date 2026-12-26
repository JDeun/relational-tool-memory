"""SWIVEL hand cases. No training sweep or registered fixtures."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_swivel as s


@unittest.skipIf(torch is None, "requires torch")
class Swivel(unittest.TestCase):
    def test_endpoints(self):
        tables = (*s.br.KNOWN, s.br.OR, s.br.ZERO)
        coef = s.coefficients(tables)
        a, b = (2 * torch.tensor(s.INPUTS, dtype=s.DTYPE) - 1).T
        score = s.combine(a[None, :, None], b[None, :, None], coef)
        self.assertEqual(
            s.decisions(score[0, :, :, 0]).tolist(), [list(t) for t in tables]
        )
        with self.assertRaises(ValueError):
            s.coefficients([[0, 0, 1, 2]])

    def test_independent_posterior(self):
        u = torch.tensor([[[0.5]]], dtype=s.DTYPE)
        v = torch.tensor([[[-0.5]]], dtype=s.DTYPE)
        z = s.combine(u, v, s.coefficients(s.br.KNOWN))
        self.assertEqual(((z.flatten() + 1) / 2).tolist(), [0.75, 0.25, 0.625, 0.1875])

    def test_hold_non_selected_inputs(self):
        x = s.commands(torch.Generator().manual_seed(778), 3)
        self.assertTrue(torch.equal(x[:, 0, 0], x[:, 1, 0]))
        self.assertTrue(torch.equal(x[:, 0, 1], x[:, 2, 1]))
        self.assertTrue(torch.equal(x[:, 0, :, 2], x[:, 3, :, 2]))
        self.assertTrue((x[:, 0, :, 1, 0] != x[:, 3, :, 1, 0]).all())

    def test_retained(self):
        table = torch.tensor(s.br.KNOWN)
        x = table.clone()
        x[2:] = 0
        self.assertTrue(
            torch.equal(s.retain(x[None], s.coefficients(s.br.KNOWN))[0], table)
        )
        self.assertEqual(
            s.decisions(torch.tensor([-1.0, 0.0, 1.0])).tolist(), [0, 0, 1]
        )

    def test_marker_agrees(self):
        x = s.commands(torch.Generator().manual_seed(177), 2)
        adapter = s.Adapter(2)
        state = x[:, :, :, 1:3], torch.zeros(8, dtype=s.DTYPE)
        coef = s.coefficients(s.br.KNOWN)
        base = adapter.read(None, state, coef)
        self.assertTrue(s.compare(base, adapter.read(None, state, coef)))
        self.assertEqual(base.score.shape, (2, 4, 4))
        self.assertTrue(torch.equal(base.before[:, 0, 0], base.before[:, 0, 1]))
        self.assertTrue(torch.equal(base.after[:, 1, 1], base.after[:, 1, 3]))
