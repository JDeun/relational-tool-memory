"""GAFF hand checks. Neither a registered seed nor a model is needed."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_gaff_cases as g

TRUTH = [0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1]


@unittest.skipIf(torch is None, "requires torch")
class GaffCases(unittest.TestCase):
    def test_actuator(self):
        calls = g.observations()
        self.assertEqual(calls.dtype, torch.float64)
        self.assertEqual(calls.shape, (16, 6))
        self.assertEqual(calls[7].tolist(), [-1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
        self.assertEqual((calls[:, -1] > 0).int().tolist(), TRUTH)

    def test_fixed_hand_backgrounds(self):
        noise = torch.zeros(2, 3, 3, 8, dtype=torch.float64)
        raw = g._render(noise, noise.new_tensor([1, -1]))
        self.assertEqual(raw.shape, (32, 3, 3, 8))
        self.assertEqual(raw[:, :, 0].count_nonzero().item(), 0)
        self.assertEqual(
            raw[7, :, 1:, 0].tolist(), [[-0.22, -0.22], [0.22, -0.22], [0.22, 0.22]]
        )
        self.assertTrue(torch.equal(raw[:16, :, :, 0], raw[16:, :, :, 0]))
        self.assertTrue(torch.equal(raw[:16, :, :, 1], -raw[16:, :, :, 1]))
        self.assertTrue(torch.equal(raw[7, 1:], raw[15, 1:]))
        self.assertEqual(raw[:, :, :, 2:].count_nonzero().item(), 0)

    def test_constants(self):
        r = g.grade({"internal": [0] * 16, "perfect": TRUTH})
        self.assertEqual(r["arms"]["perfect"]["bothCorrect"], 8)
        self.assertEqual(r["arms"]["perfect"]["perfect"], 1)
        z = r["arms"]["internal"]
        self.assertEqual((z["ordinaryHits"], z["forceHits"]), (4, 4))
        self.assertEqual((z["falseConstants"], z["matchedHold"]), (4, 4))
        self.assertEqual((z["correctOverrides"], z["wrongOverrides"]), (2, 2))
        self.assertEqual(z["inconsistentOverrides"], 0)

    def test_leave_one_background(self):
        partial = TRUTH.copy()
        partial[2] = 1
        r = g.grade({"internal": TRUTH + partial, "other": [0] * 16 + TRUTH})
        self.assertEqual(r["arms"]["internal"]["inconsistentOverrides"], 1)
        self.assertEqual(
            r["comparisons"]["other"],
            {
                "fixed": 8,
                "lost": 1,
                "delta": 7,
                "worstLeaveOneOut": -1,
                "bothCorrectDelta": 5,
                "perfectDelta": 0,
            },
        )

    def test_unpaired(self):
        for value in ([], [0] * 15, [0] * 15 + [2]):
            with self.assertRaises(ValueError):
                g.grade({"internal": value})
        with self.assertRaises(ValueError):
            g.grade({"internal": TRUTH, "other": TRUTH * 2})
