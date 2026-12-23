"""Check fitted attenuation using synthetic inputs and a frozen nonlinear tail."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memodayblind_layer as flow
    import rtm_repair_memodaytune_layer as tune


class ToyTail:
    @staticmethod
    def project(h):
        return h[..., :4]

    @staticmethod
    def replay(h, skip, aux):
        return (h + skip).tanh() + aux

    @staticmethod
    def external(h, delta):
        return (h + delta)[..., :4]


@unittest.skipIf(torch is None, "Requires torch")
class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(39)
        self.x = torch.randn(3, 7, 4, 11, requires_grad=True)
        self.state = torch.randn(3, 7, 16, requires_grad=True)
        self.signal = torch.rand(3, 7, requires_grad=True)
        self.ids = torch.randint(6, (3, 7))
        self.y = torch.randint(4, (3, 7))
        self.rec = {
            k: torch.randn(6, 8, requires_grad=True)
            for k in ("h", "skip", "aux", "final")
        }
        self.args = (
            ToyTail(),
            self.rec,
            self.x,
            self.state,
            self.signal,
            self.ids,
            self.y,
            75,
        )

    def test_order_features_and_gradients(self):
        gate = tune.Gate()
        self.assertEqual(gate.hidden[-1].bias.item(), -2.0)
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 625)
        strength = gate(self.x, self.state, self.signal)
        self.assertEqual(strength.shape, (3, 7))
        self.assertTrue(((strength > 0) & (strength < 1)).all())
        i, t = 1, 3
        local = self.x[i, t]
        features = torch.cat(
            [
                *(row[:3] for row in local),
                local[0, 3:],
                self.state[i, t],
                self.signal[i, t, None],
            ]
        )
        expected = gate.hidden(features).sigmoid()[0]
        torch.testing.assert_close(strength[i, t], expected)
        strength[i, t].backward()
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in gate.parameters()))
        self.assertFalse(self.x.grad[i, t, 1:, 3:].any())
        for x in (self.x, self.state, self.signal):
            affected = x.grad.reshape(3, 7, -1).abs().sum(-1) > 0
            self.assertEqual(affected.sum().item(), 1)
            self.assertTrue(affected[i, t])

    def test_train_full_schedule_under_no_grad(self):
        net = flow.Reader(8, "full").eval().requires_grad_(False)
        original = {k: v.clone() for k, v in net.state_dict().items()}
        torch.manual_seed(75)
        baseline = tune.Gate()
        with torch.no_grad():
            batch = torch.randint(
                21, (384, 256), generator=torch.Generator().manual_seed(75)
            )[0]
            strength = baseline(self.x, self.state, self.signal)
            prior = (1 - strength[..., None]) * self.state
            slots = torch.cat((self.x, prior.unsqueeze(-2).expand(-1, -1, 4, -1)), -1)
            codes = net.encode(slots).flatten(2).reshape(21, 16)
            subset = flow.pick(self.rec, self.ids.flatten()[batch])
            logits, _ = flow.read(net, self.args[0], subset, codes[batch], net.path)
            initial = torch.nn.functional.cross_entropy(logits, self.y.flatten()[batch])
            gate, loss = tune.fit(net, *self.args)
        torch.testing.assert_close(loss[0], initial)
        self.assertEqual(loss.shape, (384,))
        self.assertFalse(loss.requires_grad)
        self.assertTrue(torch.isfinite(loss).all())
        self.assertFalse(gate.training)
        self.assertTrue(all(not p.requires_grad for p in gate.parameters()))
        self.assertFalse(torch.equal(gate.hidden[0].weight, baseline.hidden[0].weight))
        torch.testing.assert_close(original, net.state_dict(), atol=0, rtol=0)
        for x in (
            *net.parameters(),
            *self.rec.values(),
            self.x,
            self.state,
            self.signal,
        ):
            self.assertIsNone(x.grad)

    def test_other_paths_and_repeatability(self):
        with patch.object(tune, "STEPS", 4):
            for arm in ("external", "direct"):
                net = flow.Reader(8, arm).eval().requires_grad_(False)
                first, y = tune.fit(net, *self.args)
                second, z = tune.fit(net, *self.args)
                torch.testing.assert_close(y, z, atol=0, rtol=0)
                torch.testing.assert_close(
                    first.state_dict(), second.state_dict(), atol=0, rtol=0
                )
        with self.assertRaises(ValueError):
            tune.fit(flow.Reader(8, "full"), *self.args)


if __name__ == "__main__":
    unittest.main()
