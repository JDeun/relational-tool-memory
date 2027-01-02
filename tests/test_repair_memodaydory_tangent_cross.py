"""Fresh synthetic panels for matched intervention and postprocessing."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_tangent_cross as cross


@unittest.skipIf(torch is None, "requires torch")
class MatchedControls(unittest.TestCase):
    def test_small_fixture(self):
        rng = torch.Generator().manual_seed(65)

        def sample(*dimensions):
            return torch.randn(*dimensions, dtype=torch.float64, generator=rng)

        params = {
            "q": cross.fit.basis(334),
            "heads": sample(3, 9) * 0.07,
            "relation": sample(9),
            "vector": sample(8),
            "coef": sample(8) * 0.08,
        }
        with patch.object(cross.fit, "SIZE", 24):
            trace = cross.capture_case(params, 44, 0)
            serial = cross.capture_case(params, 44, 0, serial=True)
        for k, x in serial.items():
            torch.testing.assert_close(x, trace[k], atol=1e-9, rtol=1e-9)
        self.assertTrue((trace["a"] != 0).any())
        self.assertTrue(
            cross.replay.verify(
                *(trace[k].numpy() for k in ("base", "a", "projection")),
                params["coef"].numpy(),
                trace["bits"].numpy(),
                trace["exits"].numpy(),
            )
        )

    def test_fixed_head_data(self):
        t = torch.float64
        h = torch.ones((1, 2, 8), dtype=t)
        coef = torch.zeros(8, dtype=t)
        coef[0] = 0.12
        base = torch.zeros((5, 1, 2, 3), dtype=t)
        base[..., 1] = -0.05
        a = torch.tensor([[0.8, -0.8]], dtype=t)
        bits, exits = cross.cross(base, h, a, h, torch.ones((3, 9), dtype=t), coef)
        self.assertEqual(bits[0, 4, 0].tolist(), [True, False])
        self.assertEqual(exits[1, 4, 0].tolist(), [46, 46])
        self.assertEqual(exits[1, 3, 0].tolist(), [51, 51])
        base[3, 0, 0, 0] = 0.5
        with self.assertRaises(ValueError):
            cross.cross(base, h, a, h, torch.ones((3, 9), dtype=t), coef)

    def test_recheck_removes_every_correction(self):
        bits = np.zeros((5, 5, 2, 2), bool)
        exits = np.full(bits.shape, 51, np.int8)
        bits[1, 4] = True
        exits[1, 4] = 46
        b, e = cross.checked(bits, exits, np.arange(16) < 11)
        self.assertFalse(b.any())
        self.assertTrue((e == 51).all())
        b, e = cross.checked(bits, exits, np.arange(16) < 12)
        self.assertTrue(b[1, 4].all())
        self.assertTrue((e[1, 4] == 46).all())

    def test_guardrail_required_in_every_environment(self):
        cases = []
        for _ in range(2):
            cases.append(
                {
                    "stable": {
                        "winAll": True,
                        "lessWorkDirect": True,
                        "leaveOneOutDirect": True,
                    },
                    "cases": [
                        {
                            "hits": np.ones((5, 5), int).tolist(),
                            "checkedHits": np.ones((5, 5), int).tolist(),
                        }
                        for _ in range(6)
                    ],
                }
            )
        self.assertTrue(cross.verdict(cases)["passed"])
        cases[1]["cases"][5]["checkedHits"][1][4] = 0
        self.assertFalse(cross.verdict(cases)["passed"])
