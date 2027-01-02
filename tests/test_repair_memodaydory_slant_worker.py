"""Toy vectors only, no frozen artifacts."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_duet_fit import Writer
    from rtm_repair_memodaydory_slant_worker import bits, direct, evaluate, group


@unittest.skipIf(torch is None, "requires torch")
class Transfer(unittest.TestCase):
    def test_weights(self):
        torch.manual_seed(512)
        writer = Writer()
        v = torch.randn(1, 2, 7, dtype=torch.float64)
        v[0, :, 0] = torch.tensor([-1.0, 1.0])
        v[..., 6] = 1
        out = writer(v)
        for idx in ([0, 0, 1, 1], [1, 0, 1, 1], [0, 0, 1, 0]):
            torch.testing.assert_close(group(writer, v[:, idx]), out)
        with self.assertRaises(ValueError):
            group(writer, v[:, 0:1])

    def test_prob(self):
        a = bits(np.array([0.25, 0.75] * 512), True)
        self.assertEqual(a["defer"], "1" * 1024)
        self.assertEqual(a["bits"], "01" * 512)
        self.assertEqual(direct(1, [[0, 0, 0], [0, 1, 0], [1, 0, 0]]), 0.25)

    def test_frozen_toy(self):
        torch.manual_seed(501)
        raw = {}
        for kind, n in (("chosen", 9), ("memory", 64)):
            name = "991001_" + kind + "_"
            raw[name + "read"] = np.ones(n)
            raw.update({name + k: v.numpy() for k, v in Writer().state_dict().items()})

        def rand(*s):
            return torch.randn(*s, dtype=torch.float64)

        data = {
            "x": rand(1024, 9),
            "down": rand(9, 64),
            "scale": torch.ones(64, dtype=torch.float64),
            "z": rand(1024, 64),
            "bias": rand(9),
        }
        row = {
            "x": 1,
            "chosen": 17,
            "past": [[0, 0, 1], [0, 1, 1], [1, 0, 0]],
            "probes": [[[17, 0, 0], [17, 1, 1]], [[31, 0, 0], [31, 1, 1]]],
        }
        pred, detail = evaluate(data, [row] * 512, raw, 991001)
        self.assertEqual(pred["balanced"], pred["restored"])
        self.assertEqual(pred["withdrawn"]["defer"], "1" * 1024)
        self.assertEqual(pred["posterior"]["bits"], "1" * 1024)
        self.assertEqual(pred["prior"]["bits"], "0" * 1024)
        np.testing.assert_allclose(detail["folded"], detail["balanced"], atol=1e-9)
