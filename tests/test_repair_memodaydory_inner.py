"""A full-state intervention and a transported edit must affect the same outputs."""

import unittest
from dataclasses import replace

import torch
from rtm_repair_memodaydory_delta import address
from rtm_repair_memodaydory_deltacheck import full
from rtm_repair_memodaydory_inner import Edit, Edited
from test_repair_memodaydory_compact import toy


class Explicit(Edited):
    calls = 0

    def _add(self, q, k, v, g, beta, base, u, w):
        self.calls += 1
        return full(q, k, v, g, beta, self._edit.when, u, w)


def fixture(dtype):
    cfg, weights, _ = toy(dtype)
    tokens = torch.tensor(
        [[1, 2, 3, 4, 5, 6], [1, 2, 3, 7, 8, 9], [1, 8, 5, 6, 1, 2], [1, 8, 5, 6, 4, 0]]
    )
    marks = torch.tensor([[5, 1, 2], [5, 1, 2], [5, 1, 2], [4, 1, 2]])
    value = torch.randn(
        4, 4, 2, dtype=dtype, generator=torch.Generator().manual_seed(731)
    )
    value[1] = value[0]
    edit = Edit(
        3,
        torch.tensor([2, 2, 4, 4]),
        torch.tensor([2] * 4),
        torch.tensor([1] * 4),
        value,
    )
    return cfg, weights, tokens, marks, edit


class Inner(unittest.TestCase):
    def test_shared_and_separate(self):
        for dtype, tol in ((torch.float32, 5e-5), (torch.float64, 1e-9)):
            cfg, w, tok, marks, edit = fixture(dtype)
            for loops in (1, 2):
                for chunk in (1, 2, 4):
                    net = Edited(cfg, w, chunk=chunk)
                    ref = Explicit(cfg, w, chunk=chunk)
                    clean = net.read(tok, marks, loops)
                    changed = net.read(tok, marks, loops, edit)
                    truth = ref.read(tok, marks, loops, edit)
                    self.assertEqual(ref.calls, 1)
                    torch.testing.assert_close(changed, truth, atol=tol, rtol=0)
                    before = torch.arange(6)[None, :] < edit.when[:, None]
                    self.assertTrue(torch.equal(changed[before], clean[before]))
                    self.assertFalse(torch.equal(changed, clean))
                    self.assertTrue(torch.equal(clean, net.read(tok, marks, loops)))

    def test_reject_future_and_ambiguous_prefix(self):
        cfg, w, tok, marks, edit = fixture(torch.float64)
        net = Edited(cfg, w)
        baseline = net.read(tok, marks, 1)
        bad = edit.value.clone()
        bad[1] *= -1
        for arg in (
            {"value": bad},
            {"when": torch.tensor([2, 4, 4, 4])},
            {"layer": 4},
            {"layer": 0},
            {"target": torch.tensor([3, 3, 1, 1])},
            {"when": torch.tensor([2, 2, 4, 5])},
        ):
            with self.assertRaises(ValueError):
                net.read(tok, marks, 1, replace(edit, **arg))
            self.assertTrue(torch.equal(net.read(tok, marks, 1), baseline))

    def test_projection(self):
        v = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        p = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        z = address(v, p, True)
        torch.testing.assert_close(
            z, torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        )
        self.assertTrue((address(v, p, False).norm(dim=1) > 0.99).all())
