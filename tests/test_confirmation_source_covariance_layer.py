import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_layer as layer
import torch


class MockReader:
    def __init__(self):
        self.calls = []

    def features(self, z, kind):
        self.calls.append((z.shape, kind))
        scale = {"hidden": 1.0, "preMLP": 2.0, "coefficients": 3.0}[kind]
        a, b = z.unbind(-1)
        return scale * torch.cat((a * b, a.square() * b), dim=1)


def direct_step(c, q, base, y, writer, head, kind):
    """Independent NumPy direct reads and analytic gradients of both writers."""
    a = 1.5 * np.tanh(8 * (c @ writer[0]))
    b = 1.5 * np.tanh(4 * (q @ writer[1]))[:, None, :]
    first, second = np.split(head, 2)
    if kind == "product":
        h = np.concatenate((a * b, (a * b) ** 2), -1)
        da = b * (first + 2 * a * b * second)
        db = a * (first + 2 * a * b * second)
    else:
        plus, minus, t = np.tanh(a + b), np.tanh(a - b), np.tanh(b)
        h = np.concatenate((plus - t, minus + t), -1)
        da = (1 - plus**2) * first + (1 - minus**2) * second
        db = (t**2 - plus**2) * first + (minus**2 - t**2) * second
    logits = np.log(base) + h @ head
    probs = np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True))
    ce = -np.log(probs[np.arange(len(y)), y]).mean()
    residual = (probs - np.eye(3)[y]) / len(y)
    dh = np.einsum("nc,nck->k", residual, h)
    da = residual[..., None] * da * 1.5 * (1 - (a / 1.5) ** 2)
    db = residual[..., None] * db * 1.5 * (1 - (b / 1.5) ** 2)
    dw = np.stack((8 * np.einsum("nci,ncj->ij", c, da), 4 * q.T @ db.sum(axis=1)))
    return logits, h, ce, dw, dh


class CovarianceLayer(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = np.random.default_rng(39)
        c = rng.normal(size=(13, 3, 16))
        self.c = torch.tensor((c - c.mean(axis=1, keepdims=True)) / 15)
        q = rng.normal(size=(13, 16))
        self.query = torch.tensor(q / np.linalg.norm(q, axis=1, keepdims=True))
        self.base = torch.tensor(rng.dirichlet([1.0, 1.5, 2.0], size=13))
        self.y = torch.tensor(rng.integers(3, size=13))
        self.batch = rng.integers(13, size=(48, 32))
        self.params = layer.initialize(92)
        self.reader = MockReader()

    def test_seed_and_parameter_count(self):
        before = torch.get_rng_state()
        w, head = layer.initialize(np.int64(92))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(all(isinstance(p, torch.nn.Parameter) for p in (w, head)))
        self.assertEqual(w.numel() + head.numel(), 272)
        rng = torch.Generator().manual_seed(92)
        self.assertTrue(
            torch.equal(
                w, torch.randn(2, 16, 8, generator=rng, dtype=torch.float64) / 4
            )
        )
        self.assertTrue(
            torch.equal(
                head, torch.randn(16, generator=rng, dtype=torch.float64) * 0.01
            )
        )

    def test_zero_covariance_and_fixed_reader_off(self):
        for kind in (*layer.METHODS, "off"):
            logits, z, h = layer.forward(
                self.reader,
                torch.zeros_like(self.c),
                self.query,
                self.base,
                self.params,
                kind,
            )
            self.assertTrue(torch.equal(logits, self.base.log()))
            self.assertEqual(torch.count_nonzero(z[..., 0]).item(), 0)
            self.assertEqual(torch.count_nonzero(h).item(), 0)
        self.assertEqual(
            self.reader.calls, [((39, 8, 2), kind) for kind in layer.METHODS[:3]]
        )
        args = (self.reader, self.c, self.query, self.base, self.params)
        off, writes, h = layer.forward(*args, "off")
        full, original, _ = layer.forward(*args, "hidden")
        self.assertTrue(torch.equal(writes, original))
        self.assertTrue(torch.equal(off, self.base.log()))
        self.assertFalse(torch.equal(full, off))
        self.assertEqual(torch.count_nonzero(h).item(), 0)

    def test_class_permutation_and_query_sharing(self):
        order = [2, 0, 1]
        for kind in (*layer.METHODS, "off"):
            values = layer.forward(
                self.reader, self.c, self.query, self.base, self.params, kind
            )
            permuted = layer.forward(
                self.reader,
                self.c[:, order],
                self.query,
                self.base[:, order],
                self.params,
                kind,
            )
            logits, z, h = values
            self.assertEqual(logits.shape, (13, 3))
            self.assertEqual(z.shape, (13, 3, 8, 2))
            self.assertEqual(h.shape, (13, 3, 16))
            self.assertTrue(torch.equal(z[:, 0, :, 1], z[:, 2, :, 1]))
            self.assertLessEqual(z.abs().max().item(), 0.15)
            for x, p in zip(values, permuted, strict=True):
                torch.testing.assert_close(x[:, order], p, rtol=0, atol=1e-14)

    def test_direct_values_and_analytic_gradients(self):
        for kind in ("product", "mlp"):
            logits, _, h = layer.forward(
                None, self.c, self.query, self.base, self.params, kind
            )
            ce = torch.nn.functional.cross_entropy(logits, self.y)
            dw, dh = torch.autograd.grad(ce, self.params)
            expected = direct_step(
                self.c.numpy(),
                self.query.numpy(),
                self.base.numpy(),
                self.y.numpy(),
                *(p.detach().numpy() for p in self.params),
                kind,
            )
            for value, ref in zip((logits, h, ce, dw, dh), expected, strict=True):
                np.testing.assert_allclose(
                    value.detach().numpy(), ref, rtol=0, atol=1e-13
                )

    def test_gradients_through_mock_live_reader(self):
        for kind in layer.METHODS[:3]:

            def evaluate(c, q, w, h, read_kind=kind):
                return layer.forward(
                    self.reader, c, q, self.base[:1], (w, h), read_kind
                )[0]

            args = (
                self.c[:1].clone().requires_grad_(),
                self.query[:1].clone().requires_grad_(),
                *self.params,
            )
            self.assertTrue(torch.autograd.gradcheck(evaluate, args, fast_mode=True))

    def test_adam_fixed_batches_and_preclip_norm(self):
        # Repeat one label to force clipping, then compare with a manual Adam replay.
        self.batch[0] = 0
        writer, head = (p.detach().numpy().copy() for p in self.params)
        m, v = np.zeros((2, 272))
        history = []
        for step, idx in enumerate(self.batch, 1):
            _, _, ce, dw, dh = direct_step(
                self.c.numpy()[idx],
                self.query.numpy()[idx],
                self.base.numpy()[idx],
                self.y.numpy()[idx],
                writer,
                head,
                "product",
            )
            gradient = np.r_[dw.ravel(), dh]
            norm = np.linalg.norm(gradient)
            history.append((ce, norm))
            gradient *= min(1, 1 / (norm + 1e-6))
            m = 0.9 * m + 0.1 * gradient
            v = 0.999 * v + 0.001 * gradient**2
            update = (
                0.02 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
            )
            writer -= update[:256].reshape(writer.shape)
            head -= update[256:]
        with torch.no_grad():
            params, observed = layer.fit(
                None, self.c, self.query, self.base, self.y, self.batch, 92, "product"
            )
        self.assertGreater(max(item[1] for item in history), 1)
        self.assertEqual(observed.shape, (48, 2))
        self.assertTrue(all(not p.requires_grad for p in params))
        np.testing.assert_allclose(observed, history, rtol=0, atol=1e-10)
        np.testing.assert_allclose(params[0].numpy(), writer, rtol=0, atol=1e-10)
        np.testing.assert_allclose(params[1].numpy(), head, rtol=0, atol=1e-10)

    def test_validation(self):
        for c, q, base in (
            (self.c.float(), self.query, self.base),
            (self.c[:, :2], self.query, self.base),
            (self.c, self.query[:-1], self.base),
            (self.c, self.query, self.base * 0),
            (self.c, self.query, self.base + 1),
            (self.c, self.query * np.nan, self.base),
        ):
            with self.assertRaises(ValueError):
                layer.forward(None, c, q, base, self.params, "product")
        args = (None, self.c, self.query, self.base)
        with self.assertRaises(ValueError):
            layer.forward(*args, self.params, "unknown")
        for batch in (
            self.batch[:, :31],
            self.batch.astype(float),
            self.batch + len(self.c),
        ):
            with self.assertRaises(ValueError):
                layer.fit(*args, self.y, batch, 92, "product")
        with self.assertRaises(ValueError):
            layer.fit(*args, self.y + 3, self.batch, 92, "mlp")
        with self.assertRaises(ValueError):
            layer.fit(*args, self.y, self.batch, 92, "off")
