"""Synthetic linearization and paired optimization checks."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_crossbody_tangent as reader
import rtm_repair_guard_fit as guard
import torch


class TangentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_nonlinear_tail_both_orders_and_no_global_gradients(self):
        rng = torch.Generator().manual_seed(318)
        x = torch.randn(5, 2, 7, generator=rng, requires_grad=True)
        weight = torch.nn.Parameter(
            torch.randn(7, 2, generator=rng, dtype=torch.double)
        )
        weight.grad = torch.ones_like(weight)
        slot = SimpleNamespace(
            x=x,
            norm=x.detach().norm(dim=-1),
            order=torch.tensor([1.0, -1.0]),
            read=lambda h: (h, torch.tanh(h.double() @ weight)),
        )
        with torch.no_grad():
            grad, zero = reader.tangent(slot)
            self.assertFalse(torch.is_grad_enabled())
            logits = torch.tanh(x.double() @ weight)
            expected = 0.5 * (
                logits[:, 0, 0] - logits[:, 0, 1] - logits[:, 1, 0] + logits[:, 1, 1]
            )
            # The sign on the reversed display cancels the subtraction in balance.
            local = (1 - logits.square())[:, :, None, :] * weight
            derivative = 0.05 * (
                (local[..., 0] - local[..., 1]) * slot.norm[..., None]
            ).sum(1)
        torch.testing.assert_close(zero, expected)
        torch.testing.assert_close(grad, derivative.float(), rtol=1e-6, atol=1e-7)
        self.assertEqual(grad.dtype, torch.float32)
        self.assertEqual(zero.dtype, torch.float64)
        self.assertFalse(grad.requires_grad or zero.requires_grad)
        self.assertIsNone(x.grad)
        torch.testing.assert_close(weight.grad, torch.ones_like(weight))
        torch.testing.assert_close(
            reader.margin(zero, grad, torch.zeros_like(grad)), zero
        )

    def test_same_as_guard_training_for_an_affine_tail(self):
        rng = np.random.default_rng(717)
        v = {
            "part": np.array([[0.4, 0.3], [-0.4, -0.3], [0.1, -0.6], [-0.1, 0.6]]),
            "reverse": np.array([1, 0, 3, 2]),
        }
        signs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        z = {
            "ids": (rng.integers(4, size=(2, 1024, 1, 2)) ^ signs).reshape(2, 4096, 2),
            "row": rng.integers(48, size=(2, 1024)).repeat(4, axis=1),
            "target": np.tile([0.2, 0.9, 0.1, 0.8], (2, 1024)),
        }
        features = torch.tensor(rng.normal(size=(96, 2, 6)))
        base = torch.tensor(rng.normal(size=96))
        score = torch.tensor(rng.normal(size=96))
        g = torch.tensor(rng.normal(size=(96, 11)), dtype=torch.float32)

        def read(ix):
            def emit(h):
                response = (h.double() * g[ix, None].double()).sum(-1)
                b = base[ix, None] * torch.tensor([1.0, -1.0])
                return h, torch.stack((response + b, torch.zeros_like(b)), -1)

            # Identity scaling gives exactly +u and -u on the two displays.
            return SimpleNamespace(
                x=torch.zeros(len(ix), 2, 11),
                norm=torch.full((len(ix), 2), 10.0),
                order=torch.tensor([1.0, -1.0]),
                read=emit,
            )

        grad, initial = reader.tangent(read(np.arange(96)))
        torch.testing.assert_close(grad, g)
        torch.testing.assert_close(initial, base)
        with torch.random.fork_rng(devices=[]):
            ref, _, history, _ = guard.fit(
                217, read, features, base, score, v, z, 1, 11
            )
        frozen = [t.requires_grad_() for t in (grad, features, base, score)]
        before = torch.get_rng_state()
        with torch.no_grad():
            matrix, loss = reader.fit(*frozen, v, z, 1, 217)
        torch.testing.assert_close(torch.get_rng_state(), before)
        self.assertTrue(all(t.grad is None for t in frozen))
        self.assertFalse(matrix.requires_grad)
        self.assertEqual(matrix.dtype, torch.float32)
        self.assertEqual(matrix.shape, (16, 11))
        self.assertEqual(loss.shape, (128, 3))
        expected = np.column_stack(
            [history[k][:, 0] for k in ("loss", "actionLoss", "literalLoss")]
        )
        np.testing.assert_allclose(loss, expected, atol=1e-9, rtol=0)
        torch.testing.assert_close(matrix, ref, atol=1e-7, rtol=0)
        z["row"][1, 0] = 48
        with self.assertRaises(ValueError):
            reader.fit(*frozen, v, z, 1, 217)

    def test_bad_slot(self):
        with self.assertRaises(ValueError):
            reader.tangent(SimpleNamespace(x=torch.zeros(4, 1, 3)))
