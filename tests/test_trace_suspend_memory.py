import unittest

import numpy as np
import rtm_trace_suspend_feed as feed
import rtm_trace_suspend_memory as model
import rtm_trace_suspend_reference as ref
import torch


class TransitionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(97)
        self.keys = rng.integers(0, 2, (4, 24, 3))
        self.counts = rng.multinomial(8, [0.42, 0.38, 0.2], size=(4, 24))[..., :2]
        self.x = torch.from_numpy(
            feed.pack(self.keys, self.counts).reshape(-1, feed.WIDTH)
        )

    def test_formula(self):
        m = model.Transition()
        for forget in (False, True):
            x, d, state = m(self.x, forget=forget)
            h, t = ref.reference(
                self.keys,
                self.counts,
                [0.92, 0.025, 0.02, 0.035],
                0.15,
                1.0,
                forget=forget,
            )
            if forget:
                h[..., 6:] = h[..., 6:].mean(-1, keepdims=True)
            np.testing.assert_allclose(
                d.detach().numpy(), t.flatten(), rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                state.detach().numpy(), h.reshape(-1, 12), rtol=0, atol=1e-12
            )
            self.assertEqual(x.shape, (96, 52))
            np.testing.assert_array_equal(self.x[:, :36], x[:, :36].detach())

    def test_waking_only(self):
        m = model.Transition()
        x, _, _ = m(self.x)
        a, d, b = m(self.x, forget=True, hide=False)
        prior, direct = ref.reference(
            self.keys, self.counts, [0.92, 0.025, 0.02, 0.035], 0.15, 1.0, forget=True
        )
        np.testing.assert_allclose(
            prior, b.detach().numpy().reshape(-1, 24, 12), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            direct, d.detach().numpy().reshape(-1, 24), rtol=0, atol=1e-12
        )
        self.assertTrue(
            torch.equal(x.reshape(-1, 24, 52)[:, :2], a.reshape(-1, 24, 52)[:, :2])
        )
        self.assertFalse(torch.equal(x, a))
        self.assertFalse(torch.equal(m(self.x, forget=True)[0], a))
        self.assertFalse(torch.equal(m(self.x, hide=True)[0], x))

    def test_learns(self):
        for readout in (None, torch.nn.Linear(52, 1)):
            net = model.Learner(readout)
            result = net(self.x)
            (result**2).mean().backward()
            for v in net.parameters():
                self.assertTrue(torch.isfinite(v.grad).all())
                self.assertGreater(v.grad.abs().sum().item(), 1e-9)

    def test_future_mask(self):
        x = feed.pack(self.keys, self.counts)
        self.counts[:, 14:] = [0, 8]
        y = feed.pack(self.keys, self.counts)
        np.testing.assert_array_equal(x[:, :15], y[:, :15])
        self.assertFalse(np.array_equal(x[:, 15], y[:, 15]))
