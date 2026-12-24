"""Paired source effects, including physical injection on a small frozen network."""

import unittest
from unittest.mock import patch

try:
    import rtm_repair_memodaydory_core as c
    import torch
    from rtm_repair_memodaydory_pair import ARMS, apply, enhance
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class PairMath(unittest.TestCase):
    def test_symmetric_transform(self):
        x = torch.tensor(
            [[3.0, 4.0, 1.0], [1.0, -2.0, 1.0], [7.0, 3.0, 1.0], [7.0, 3.0, 1.0]]
        )
        y = enhance(x)
        torch.testing.assert_close(y[::2] + y[1::2], x[::2] + x[1::2])
        torch.testing.assert_close(y[::2] - y[1::2], 2 * (x[::2] - x[1::2]))
        torch.testing.assert_close(y[-2:], x[-2:])
        torch.testing.assert_close(enhance(x.flip(0)), y.flip(0))
        with self.assertRaises(ValueError):
            enhance(x[:-1])

    def test_writes_and_direct_have_same_input(self):
        class Fake:
            def __init__(self):
                self.w = {"lm_head.weight": torch.tensor([[1.0, 0.0], [0.0, 0.0]])}
                self.x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 4.0]]] * 2)

            def encode(self, ids):
                return self.x

            def finish(self, original, k, state, after=None):
                self.last = state
                return state

        net = Fake()
        original = net.x.clone()
        loc = torch.tensor([[2, 0, 1], [2, 1, 0]])
        tiny = torch.tensor([[0.0], [0.0], [0.02], [0.0], [0.0]])
        basis = torch.tensor([[1.0, 0.0]])
        with patch.object(c, "YN", (0, 1)):
            scores = {
                name: apply(
                    net, None, loc, name, None if name == "base" else (tiny, basis)
                )
                for name in ARMS
            }
            for a, b in (
                ("rtm", "strongRTM"),
                ("directX", "strongX"),
                ("directZ", "strongZ"),
            ):
                torch.testing.assert_close(scores[b], 2 * scores[a])
                torch.testing.assert_close(scores[b], scores["strongX"])
            capped = apply(net, None, loc, "strongRTM", (tiny * 1000, basis))
            torch.testing.assert_close(capped, torch.tensor([0.2, -0.2]))
            torch.testing.assert_close(net.last[:, :2], original[:, :2])
            torch.testing.assert_close(net.x, original)
            self.assertEqual(scores["base"].count_nonzero(), 0)
