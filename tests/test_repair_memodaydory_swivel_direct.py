"""Single-marker direct control on hand inputs and an independent tiny fixture."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_model import Dory, recurrent
    from rtm_repair_memodaydory_swivel_direct import endpoint
    from rtm_repair_memodaydory_wake import fixture


@unittest.skipIf(torch is None, "requires torch")
class SwivelDirect(unittest.TestCase):
    def setUp(self):
        cfg, weights, _ = fixture(31872941, rows=1, length=1)
        self.net = Dory(cfg, weights, recurrent)
        self.x = torch.arange(-4, 4, dtype=torch.float64).reshape(1, 1, 8) / 8

    def test_values_and_derivative(self):
        x = torch.cat((self.x, self.x.flip(-1), self.x * 1e-5), dim=0).requires_grad_()
        ref = self.net.layer(self.net.layer(x, 3), 4)
        got = endpoint(self.net, x)
        torch.testing.assert_close(got, ref, rtol=0, atol=1e-10)
        weight = self.x.flip(-1)
        actual, expected = [
            torch.autograd.grad((a * weight).sum(), x)[0] for a in (got, ref)
        ]
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    def test_first_token_has_no_history(self):
        y = self.net.layer(self.x, 3)
        self.net.w["model.layers.4.mixer.conv1d.weight"][:, 0, -1] = 0
        torch.testing.assert_close(endpoint(self.net, self.x), y, atol=0, rtol=0)

    def test_zero_and_invalid_inputs(self):
        zero = torch.zeros_like(self.x)
        torch.testing.assert_close(endpoint(self.net, zero), zero, atol=0, rtol=0)
        for bad in (self.x.squeeze(1), self.x.expand(1, 2, 8), self.x.float()):
            with self.assertRaises(ValueError):
                endpoint(self.net, bad)
