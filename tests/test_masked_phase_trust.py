import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_masked_phase_trust import MaskedPhaseTrust
    from research.runtime.rtm_three_stage_trust import ThreeStageTrust


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestMaskedPhaseTrust(unittest.TestCase):
    def setUp(self):
        self.common = torch.tensor(
            [
                [1, 0, 0, 0, 1, 0.2, 0, 0],
                [1, 0, 1, 0, 1, 0.2, 0, 2],
                [1, 0, 1, 1, 1, 0.2, 0, 2],
            ],
            dtype=torch.float64,
        )
        self.cuts = self.common.new_full((3, 2), 0.05)
        self.first = self.common.new_tensor([[0.6, -0.5]]).repeat(3, 1)
        self.fresh = self.common.new_tensor([[0.2, -0.9]]).repeat(3, 1)

    def test_all_masks_and_clock(self):
        for mask in range(8):
            layer = MaskedPhaseTrust(self.cuts, mask=mask)
            state, basis = layer.encode(self.common, self.first, self.fresh)
            self.assertEqual(state.tolist(), [0, 16, 20])
            expected = [
                code if mask & (1 << k) else 4 for k, code in enumerate([6, 6, 2])
            ]
            self.assertEqual(basis.argmax(-1).tolist(), expected)
            _, changed = layer.encode(self.common, self.first, -self.fresh)
            self.assertTrue(torch.equal(basis[:2], changed[:2]))
            self.assertEqual(torch.equal(basis[2], changed[2]), not bool(mask & 4))
            _, restored = layer.encode(self.common, self.first, self.fresh)
            self.assertTrue(torch.equal(basis, restored))

    def test_no_gradient_through_unused_codes(self):
        g = MaskedPhaseTrust(self.cuts, mask=6)
        g.probabilities(self.common, self.first, self.fresh)[:, 0].sum().backward()
        self.assertEqual(
            (g.logits.grad.abs().sum(-1) > 0).nonzero().tolist(),
            [[0, 4], [16, 6], [20, 2]],
        )

    def test_checkpoint_and_original_equivalence(self):
        full = ThreeStageTrust(self.cuts)
        g = MaskedPhaseTrust(self.cuts, mask=7)
        with torch.no_grad():
            g.logits.copy_(torch.arange(g.logits.numel()).reshape_as(g.logits) % 7)
            full.logits.copy_(g.logits)
        other = MaskedPhaseTrust(self.cuts, mask=0)
        other.load_state_dict(g.state_dict())

        def predict(layer):
            return layer.probabilities(self.common, self.first, self.fresh)

        self.assertTrue(torch.equal(predict(full), predict(other)))
        self.assertEqual(other.enabled.tolist(), [True] * 3)

    def test_invalid_mask(self):
        for bad in (-1, 8, 0.5, True):
            with self.assertRaises(ValueError):
                MaskedPhaseTrust(self.cuts, mask=bad)
