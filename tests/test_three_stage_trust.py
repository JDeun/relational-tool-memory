import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_three_stage_trust import ThreeStageTrust


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestThreeStageTrust(unittest.TestCase):
    def test_refresh_restore_and_middle_choice(self):
        x = torch.tensor(
            [
                [1, 0, 0, 0, 1, 0.2, 0, 0],
                [1, 0, 1, 0, 1, 0.2, 0, 2],
                [1, 0, 1, 1, 1, 0.2, 0, 2],
            ],
            dtype=torch.float64,
        )
        g = ThreeStageTrust(x.new_full((3, 2), 0.05))
        a = x.new_tensor([[0.6, -0.5]]).repeat(3, 1)
        b = x.new_tensor([[0.2, -0.9]]).repeat(3, 1)
        with torch.no_grad():
            g.logits.zero_()
            g.logits[0, 6, 2] = 5
            g.logits[16, 6, 3] = 5
            g.logits[20, 2, 4] = 5
        p = g.probabilities(x, a, b)
        self.assertEqual(p.argmax(-1).tolist(), [2, 3, 4])
        q = g.probabilities(x, a, -b)
        self.assertTrue(torch.equal(p[:2], q[:2]))
        self.assertFalse(torch.equal(p[2], q[2]))
        self.assertTrue(torch.equal(p, g.probabilities(x, a, b)))
        p[:, 0].sum().backward()
        self.assertGreater(g.logits.grad[16, 6].abs().sum(), 0)
