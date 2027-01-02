import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_tangent_repeat as repeat


@unittest.skipIf(torch is None, "requires torch")
class PairedConfirmation(unittest.TestCase):
    def test_two_wins_per_pair_are_not_two_independent_votes(self):
        self.assertFalse(repeat.check_exact(np.full(7, 2))["pass"])
        self.assertTrue(repeat.check_exact(np.full(8, 2))["pass"])
        self.assertFalse(repeat.check_exact(np.full(10, -2))["pass"])
        for x in [[0, 0], [-2, 1, -1, 2, 0, 0], [1, -2, 0, 2, 2]]:
            self.assertEqual(repeat.check_exact(np.array(x))["observed"], sum(x))

    def test_blocks(self):
        y = np.ones((3, 2, 2), bool)
        z = np.zeros((3, 3, 2, 2), bool)
        z[:, 1, 0] = True
        z[:, 2, 1] = True
        t = np.full(z.shape, 51, np.int8)
        t[1, 1] = 46
        result = repeat.compare(z, t, y, y)
        self.assertEqual(result["hits"], [0, 6, 6])
        self.assertEqual(result["both"], [0, 3, 3])
        self.assertEqual(result["work"], [108, 88, 108])
        self.assertEqual(result["comparisons"][0]["blockWTL"], [3, 0, 0])
        self.assertEqual(result["comparisons"][1]["blockWTL"], [0, 3, 0])
        self.assertFalse(result["success"])
        with self.assertRaisesRegex(ValueError, "support"):
            repeat.compare(z, t, ~y, y)

    def test_independent_replay(self):
        f = repeat.cross.fit
        rng = torch.Generator().manual_seed(991)
        params = {
            k: torch.randn(shape, dtype=torch.float64, generator=rng) * 0.15
            for k, shape in (
                ("heads", (3, 9)),
                ("relation", (9,)),
                ("vector", (8,)),
                ("coef", (8,)),
            )
        }
        params["q"] = f.basis(95)
        with patch.object(f, "SIZE", 30):
            x = repeat.replay(params, 96, False)
            z = repeat.replay(params, 96, True)
        for k in x:
            self.assertTrue(np.array_equal(x[k], z[k]))
        self.assertEqual(x["bits"].shape, (3, 30, 2))
