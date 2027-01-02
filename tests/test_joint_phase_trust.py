import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_joint_phase_trust import JointPhaseTrust, SignPhaseTrust


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestJointTrust(unittest.TestCase):
    def test_zero_and_tie(self):
        x = torch.tensor(
            [[0.0, 0.0], [0.0, 0.5], [-0.5, 0.0], [0.5, -0.5]], dtype=torch.float64
        )
        z = SignPhaseTrust.basis(x)
        expected = x.new_tensor(
            [[1, 0, 0, 0, 0], [0, 0, 0.5, 0, 0.5], [0, 0.5, 0.5, 0, 0], [0, 0, 0, 1, 0]]
        )
        torch.testing.assert_close(z, expected)
        for cls in (JointPhaseTrust, SignPhaseTrust):
            basis = cls.basis(x)
            self.assertTrue(torch.equal(basis[0], expected[0]))
            torch.testing.assert_close(basis.sum(-1), torch.ones_like(x[:, 0]))
            self.assertEqual(cls().logits.numel(), 360)

    def test_decision_and_refresh(self):
        common = torch.tensor(
            [[1, 0, 0, 0, 0, 0.2, 0], [1, 0, 1, 1, 1, 0.2, 0.1]], dtype=torch.float64
        )
        x = common.new_tensor([[0.1, -0.1], [0.1, 0.2]])
        for cls in (JointPhaseTrust, SignPhaseTrust):
            gate = cls()
            with torch.no_grad():
                gate.logits[:, 0, 0] = 5
            old = gate.probabilities(common, x, x)
            alt = gate.probabilities(common, x, -x)
            self.assertTrue(torch.equal(old[0], alt[0]))
            self.assertGreater(old[1, 0].item(), alt[1, 0].item())
            old[:, 0].sum().backward()
            self.assertGreater(gate.logits.grad.abs().sum().item(), 0)
            self.assertTrue(torch.equal(old, gate.probabilities(common, x, x)))
