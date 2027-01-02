"""CPU checks for cross-body layouts and seven readers on a shared history."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_crossbody_run as run
import torch


def load(n, suffix):
    file = run.io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{suffix}.json"
    return run.io.load(file, run.PINS[n])


class CrossbodyRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_reconstruct_prior_features_from_replaced_displays_and_defer(self):
        tickets = load(6619, "span-data")
        coefs = load(6465, "routing-probe")
        task = load(6633, "span-paired")["raw"][:, 0, 1]
        for j, name in enumerate(("qwen", "gemma")):
            span = load(6620 + j, "span-" + name)
            guard = load(6645 + j, "guard-apply-" + name)
            scale = torch.from_numpy(load(6568 + j, "tied-apply-" + name)["scale"])
            coef = coefs["coef_" + name]
            # Use only the archived training prefixes to fit both intent scores.
            states = span["middle_mean"]
            query = np.resize(states[120:], (1752, states.shape[1]))
            strength, eligibility = run.intent(states, query)
            np.testing.assert_allclose(eligibility[:120], task[j], rtol=0, atol=1e-10)
            # Only the 48 anchor displays may come from the old packet.
            # Put the literal displays last and insert dummy general controls.
            old, packet = {}, {}
            for key in run.FIELDS:
                x = span[key]
                old[key] = np.full_like(x, np.nan)
                old[key][96:144] = x[96:144]
                packet[key] = np.concatenate(
                    [
                        x[:96],
                        np.full_like(x[:96], np.nan),
                        span["literal_" + key],
                        np.full_like(x[:48], np.nan),
                        x[144:240],
                    ]
                )
            for r, role in enumerate(("action", "literal")):
                with self.subTest(model=name, role=role):
                    held, features, base = run.layout(
                        tickets, packet, old, coef, scale, 2 * r
                    )
                    for key in run.old.old.FIELDS:
                        ref = span[key][:96] if not r else span["literal_" + key]
                        np.testing.assert_array_equal(
                            held[key], ref.reshape(48, 2, ref.shape[-1])
                        )
                    np.testing.assert_array_equal(base.numpy(), guard[role + "_base"])
                    expected = guard[role + "_features"]
                    np.testing.assert_allclose(
                        features.numpy(), expected[..., :6], rtol=0, atol=1e-10
                    )
                    gate = strength[48 * r : 48 * (r + 1)]
                    np.testing.assert_allclose(
                        np.repeat(gate[:, None], 2, 1),
                        expected[..., 6],
                        rtol=0,
                        atol=1e-10,
                    )

    def test_intent_uses_training_only_and_never_other_queries(self):
        rng = np.random.default_rng(6675)
        a = rng.normal(size=(240, 6)).astype(np.float32)
        q = rng.normal(size=(1752, 6)).astype(np.float32)
        reference = run.intent(a, q)
        x = np.vstack([a[:120], q]).astype(float)
        x -= x[:120].mean(0)
        x /= np.sqrt((x**2).sum(1, keepdims=True))
        design = np.column_stack([x, np.ones(len(x))])
        penalty = np.column_stack([np.eye(6) * np.sqrt(0.1), np.zeros(6)])
        for scores, n in zip(reference, (48, 96), strict=True):
            target = np.r_[np.ones(n), -np.ones(120 - n), np.zeros(6)]
            beta = np.linalg.lstsq(
                np.vstack([design[:120], penalty]), target, rcond=None
            )[0]
            np.testing.assert_allclose(scores, design[120:] @ beta, rtol=0, atol=1e-11)
        a[120:] = np.nan
        q[1:] *= -10
        actual = run.intent(a, q)
        for prev, now in zip(reference, actual, strict=True):
            self.assertAlmostEqual(prev[0], now[0], places=12)
        self.assertRaises(ValueError, run.intent, a, q[:-1])
        q[-1, 0] = np.nan
        self.assertRaises(ValueError, run.intent, a, q)

    @staticmethod
    def inputs():
        rng = torch.Generator().manual_seed(6676)

        def rand(*shape):
            return torch.randn(*shape, generator=rng)

        base = rand(48).double()
        order = torch.tensor([1.0, -1.0])
        # Only the first coordinate is nonzero at rest. Give each display
        # a different scale so a swapped display or shared norm is detectable.
        at_rest = torch.zeros(48, 2, 7)
        at_rest[:, :, 0] = torch.tensor([5.0, 15.0])
        g = rand(48, 7)
        g[:, 0] = 0

        def read(values):
            shift = (values.double() * g[:, None, :]).sum(-1)
            y = base[:, None] * order + shift
            return values, torch.stack([y, torch.zeros_like(y)], -1)

        slot = SimpleNamespace(
            x=at_rest, norm=at_rest.norm(dim=-1), order=order, read=read
        )
        features = rand(48, 2, 6).double()
        score = rand(48).double()
        bank = rand(48, 128, 2, 2).double().transpose(0, 1)
        bank[0] = 0
        x = run.prior.fit.encode(features, bank, base, score)
        empty = run.prior.fit.encode(features, torch.zeros_like(bank[0]), base, score)
        matrix = rand(16, 7)
        other = -matrix / 16
        heads = (
            lambda t: 0.3 * t[..., :1] - 0.125,
            lambda t: torch.tanh(t[..., 3:4] + t[..., 7:8]),
        )
        return slot, base, x, g, matrix, heads, other, empty

    def test_affine_reader_alignment_history_axes_and_write_bound(self):
        self.assertEqual(
            run.HEADS,
            ("off", "internal", "linear", "tanh", "tangent", "tangentFit", "empty"),
        )
        args = self.inputs()
        slot, base, x, grad, w, heads, other, empty = args
        derivative, zero = run.direct.tangent(slot)
        torch.testing.assert_close(derivative, grad)
        torch.testing.assert_close(zero, base)
        output, timing = run.evaluate(*args)
        self.assertEqual(output.shape, (7, 48, 4, 2, 16))
        self.assertTrue(np.all(np.asarray(timing) >= 0))
        self.assertAlmostEqual(timing[-1], 0.1, places=6)
        self.assertLessEqual(timing[-1], 0.10001)
        flat = output.reshape(7, 48, 128).transpose(0, 2, 1)

        def linearized(t, matrix):
            h = t.numpy() @ matrix.numpy()
            h /= np.maximum(1.0, np.linalg.norm(h, axis=-1, keepdims=True))
            return base.numpy() + (h.astype(float) * grad.numpy()).sum(-1)

        np.testing.assert_array_equal(flat[0], np.broadcast_to(base.numpy(), (128, 48)))
        np.testing.assert_allclose(flat[1], linearized(x, w), atol=2e-6, rtol=0)
        np.testing.assert_allclose(flat[1], flat[4], atol=1e-6, rtol=0)
        np.testing.assert_allclose(flat[5], linearized(x, other), atol=2e-6, rtol=0)
        for k, head in enumerate(heads):
            np.testing.assert_array_equal(
                flat[2 + k], base.numpy() + head(x).numpy()[..., 0]
            )
        # Zero evidence retains the two base channels. It is distinct from off.
        np.testing.assert_array_equal(x[0].numpy(), empty.numpy())
        np.testing.assert_allclose(
            flat[6], np.broadcast_to(flat[1, 0], (128, 48)), atol=1e-6, rtol=0
        )
        self.assertGreater(np.abs(flat[0] - flat[6]).max(), 0.01)
        off, _ = run.evaluate(
            slot, base, x, grad, torch.zeros_like(w), heads, other, empty
        )
        for k in (1, 4, 6):
            np.testing.assert_array_equal(off[k], off[0])

    def test_nonfinite_or_oversized_write_rejected(self):
        args = self.inputs()
        with patch.object(run.old, "bounded", side_effect=lambda x: x):
            self.assertRaises(ValueError, run.evaluate, *args)
        args[2][2, 8, 3] = torch.nan
        self.assertRaises(ValueError, run.evaluate, *args)
