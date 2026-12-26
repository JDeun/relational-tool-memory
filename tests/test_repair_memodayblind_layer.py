"""Synthetic causal and training controls for the history masks."""

import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import rtm_repair_memodayblind_layer as layer
    import rtm_repair_memodayflow_layer as flow


class Tail:
    width = 9

    @staticmethod
    def replay(h, skip, aux):
        return torch.tanh(h + skip) + aux

    @staticmethod
    def project(h):
        return h[:, :4]

    def external(self, final, delta):
        return self.project(final + delta)


@unittest.skipIf(torch is None, "Requires torch")
class HistoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(36)
        self.x = torch.randn(3, 6, 4, 11)
        self.previous = torch.randint(4, (3, 6))
        self.previous[:, 0] = -1

    def test_masks_affect_only_recurrent_input(self):
        x, previous = self.x, self.previous
        saved = x.clone()
        changed = x.clone()
        changed[0, 2, :, 2:] += 2
        revised = previous.clone()
        revised[0, 3] = (revised[0, 3] + 1) % 4
        for arm in layer.ARMS:
            with self.subTest(arm=arm):
                net = layer.Reader(9, arm)
                code, state = net.encode_order(x, previous)
                other, after = net.encode_order(changed, previous)
                _, feedback = net.encode_order(x, revised)
                self.assertEqual(code.shape, (18, 16))
                self.assertEqual(state.shape, (3, 6, 16))
                self.assertFalse(torch.equal(code[2], other[2]))
                self.assertTrue(torch.equal(state[:, :3], after[:, :3]))
                self.assertTrue(torch.equal(state[:, :3], feedback[:, :3]))
                self.assertTrue(torch.equal(state[1:], after[1:]))
                self.assertTrue(torch.equal(state[1:], feedback[1:]))
                self.assertEqual(
                    torch.equal(state, after), arm in ("outcomeOnly", "neither")
                )
                self.assertEqual(
                    torch.equal(state, feedback), arm in ("probeOnly", "neither")
                )
                baseline = x.clone()
                baseline[0, 2, :, 0] += 1
                self.assertFalse(torch.equal(state, net.history(baseline, previous)))
                prefix, _ = net.encode_order(x[:, :3], previous[:, :3])
                torch.testing.assert_close(
                    prefix.reshape(3, 3, 16), code.reshape(3, 6, 16)[:, :3]
                )
                torch.testing.assert_close(x, saved)

    def test_reset_and_same_initialization(self):
        torch.manual_seed(90)
        original = flow.Flow(9)
        for i, arm in enumerate(layer.ARMS):
            torch.manual_seed(90)
            net = layer.Reader(9, i)
            self.assertEqual(net.arm, arm)
            self.assertEqual(net.path, layer.PATHS[i])
            torch.testing.assert_close(original.state_dict(), net.state_dict())
            code, state = net.encode_order(self.x, self.previous, "reset")
            self.assertFalse(state.any())
            torch.testing.assert_close(
                code, original.encode_order(self.x, self.previous, "reset")[0]
            )
        for arm in (-1, 6, "unknown"):
            with self.assertRaises(ValueError):
                layer.Reader(9, arm)

    def test_short_fit_matches_original(self):
        tail = Tail()
        rec = {k: torch.randn(5, tail.width) for k in ("h", "skip", "aux", "final")}
        ids = torch.randint(5, self.previous.shape)
        y = torch.randint(4, self.previous.shape)
        training = self.x, self.previous, ids, y
        with (
            patch.object(layer, "STEPS", 3),
            patch.object(flow, "STEPS", 3),
            patch.object(flow, "SEED", 69),
            torch.no_grad(),
        ):
            original, losses = flow.fit("internal", tail, rec, training)
            for arm in layer.ARMS:
                net, loss = layer.fit(arm, tail, rec, training, 69)
                self.assertFalse(net.training)
                self.assertFalse(any(p.requires_grad for p in net.parameters()))
                self.assertEqual(loss.shape, (3,))
                self.assertTrue(torch.isfinite(loss).all())
                if arm == "full":
                    torch.testing.assert_close(loss, losses, rtol=0, atol=0)
                    torch.testing.assert_close(
                        original.state_dict(), net.state_dict(), rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
