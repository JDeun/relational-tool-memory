import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_ternary_phase_trust import ElapsedPhaseTrust
    from research.runtime.rtm_validated_phase_trust import ValidatedPhaseTrust


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestValidatedTrust(unittest.TestCase):
    def setUp(self):
        self.cuts = torch.full((3, 2), 0.25, dtype=torch.float64)
        self.table = self.cuts.new_zeros(24, 9)
        self.clock = self.cuts.new_tensor(
            [
                [1, 0, 0, 0, 0, 0.1, 0, 0],
                [1, 0, 0, 0, 0, 0.1, 0, 2],
                [1, 1, 1, 1, 1, -0.1, 0, 3],
            ]
        )
        self.initial = self.cuts.new_tensor([[0, 0], [0, 0], [0.6, -0.7]])
        self.current = self.cuts.new_tensor([[1, -1], [1, -1], [-0.5, 0.8]])

    def test_selected_cells_and_fallback(self):
        self.table[0, 4] = 1
        self.table[23, 2] = 0.25
        gate = ValidatedPhaseTrust(self.cuts, self.table)
        self.table.fill_(1)
        base = ElapsedPhaseTrust(self.cuts)
        p = base.probabilities(self.clock, self.initial, self.current)
        fixed = torch.zeros_like(p[0])
        fixed[5] = 1
        expected = torch.stack((p[0], fixed, 0.25 * p[2] + 0.75 * fixed))
        y = gate.probabilities(self.clock, self.initial, self.current)
        torch.testing.assert_close(y, expected, rtol=0, atol=1e-15)
        alternatives = self.cuts.new_tensor([[0.1, 0.2, 0.3, 0.4, 0.5]]).repeat(3, 1)
        retained = self.cuts.new_full((3,), 0.9)
        value = gate(self.clock, self.initial, self.current, retained, alternatives)
        torch.testing.assert_close(
            value, (torch.cat((retained[:, None], alternatives), -1) * expected).sum(-1)
        )
        value.sum().backward()
        self.assertEqual(gate.logits.grad[12, 4].count_nonzero(), 0)
        self.assertGreater(gate.logits.grad[0, 4].abs().sum(), 0)

    def test_clock_and_correction_restore(self):
        self.table[0, 4] = 1
        self.table[23, 2] = 1
        gate = ValidatedPhaseTrust(self.cuts, self.table)

        def read(current):
            return gate.probabilities(self.clock, self.initial, current)

        before = read(self.current)
        alt = read(-self.current)
        self.assertTrue(torch.equal(before[:2], alt[:2]))
        self.assertFalse(torch.equal(before[2], alt[2]))
        clone = ValidatedPhaseTrust(self.cuts, self.table * 0)
        clone.load_state_dict(gate.state_dict())
        self.assertTrue(
            torch.equal(
                before, clone.probabilities(self.clock, self.initial, self.current)
            )
        )
        self.assertTrue(torch.equal(before, read(self.current)))

    def test_reject_malformed_trust(self):
        for bad in (
            self.table.T,
            self.table - 0.1,
            self.table + 1.1,
            self.table + float("nan"),
        ):
            with self.assertRaises(ValueError):
                ValidatedPhaseTrust(self.cuts, bad)
