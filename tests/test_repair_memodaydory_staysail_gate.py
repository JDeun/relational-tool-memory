"""Small hand-constructed checks of STAYSAIL's latent selector."""

import math
import unittest

import rtm_repair_memodaydory_staysail_gate as gate
import torch


class GateTests(unittest.TestCase):
    def test_paths(self):
        i, j, bias, weights = gate._paths()
        self.assertEqual(len(i), 80)
        self.assertEqual(
            list(zip(i.tolist(), j.tolist(), strict=True)),
            [(a, b) for a in range(19) for b in range(19) if 1 <= b - a <= 5],
        )
        self.assertEqual(weights[0, 6].item(), 0)
        self.assertEqual(weights[0, 1].item(), 1)
        self.assertAlmostEqual(weights[0, 5].item(), math.exp(-2.8))
        self.assertEqual(bias[4].item(), -2.8)

    def test_soft_is_joint_marginal(self):
        i, j, bias, weights = gate._paths()
        x = torch.zeros((1, 19, 8), dtype=torch.float64)
        x[0, :, 0] = torch.arange(19)
        x[0, 3, 1] = 1
        scores = torch.zeros((1, 2, 4, 19), dtype=torch.float64)
        scores[0, 0, 0, 1] = 3
        scores[0, 0, 2, 3] = 2
        scores[0, 1, 1, 15] = 4
        scores[0, 1, 3, 11] = 4
        value, edit = gate._soft(x, scores, weights)
        for k, s in enumerate(scores[0]):
            joint = s[:2, i] + s[2, j] + bias
            torch.testing.assert_close(value[0, k], joint.softmax(-1) @ x[0, j])
            torch.testing.assert_close(edit[0, k], s[3].softmax(-1) @ x[0])

    def test_argmax_and_same_head(self):
        x = torch.zeros((1, 19, 8), dtype=torch.float64)
        x[0, 1, 0] = x[0, 10, 1] = 10
        x[0, 3, 2] = x[0, 11, 2] = x[0, 7, 3] = 10
        x[0, 0, 2] = 40  # A value before every possible marker is invalid.
        x[0, 3, 4], x[0, 11, 4], x[0, 7, 5] = 1, -1, 2
        theta = torch.zeros((1, 113), dtype=torch.float64)
        theta[0, :32].view(4, 8)[:, :4] = torch.eye(4)
        w = theta[0, 32:].view(9, 9)
        w[0, 0], w[0, 5], w[6, 5] = 2, 3, 4
        result = gate._read(x, theta, gate._paths())
        self.assertEqual(result.marker_pos.tolist(), [[1, 10]])
        self.assertEqual(result.value_pos.tolist(), [[3, 11]])
        self.assertEqual(result.edit_pos.tolist(), [7])
        self.assertEqual(result.hard_logits.tolist(), [[13, -9]])
        expected = 2 + (3 + 4 * result.edit[:, 5:6]) * result.value[:, :, 4]
        torch.testing.assert_close(result.logits, expected)

    def test_ties(self):
        result = gate._read(
            torch.zeros((1, 19, 8), dtype=torch.float64),
            torch.zeros((1, 113), dtype=torch.float64),
            gate._paths(),
        )
        self.assertEqual(result.marker_pos.tolist(), [[0, 0]])
        self.assertEqual(result.value_pos.tolist(), [[1, 1]])
        self.assertEqual(result.edit_pos.tolist(), [0])

    @torch.inference_mode()
    def test_tools_workspace_and_validation(self):
        x = torch.zeros((5, 20, 8), dtype=torch.float64)
        x[:, 3, 0] = 1
        x[:, 9, 1] = 1
        x[:, 15, 2] = 0.25
        tools = torch.tensor([9, 3, 9, 3])
        y = torch.ones((4, 2), dtype=torch.float64)
        original = gate.fit(x, y, tools)
        x[:, 19] = 9999
        workspace = gate.fit(x, y, tools)
        y[[0, 2]] = -1
        changed = gate.fit(x, y, tools)
        shapes = [(5, 2, 8), (5, 8), (5, 2), (5, 2), (5,), (5, 2), (5, 2)]
        for index, (a, b, c, shape) in enumerate(
            zip(original, workspace, changed, shapes, strict=True)
        ):
            self.assertEqual(tuple(a.shape), shape)
            self.assertEqual(
                a.dtype, torch.long if index in (2, 3, 4) else torch.float64
            )
            self.assertFalse(a.requires_grad)
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a[[0, 2]], c[[0, 2]]))
        self.assertFalse(torch.equal(original.logits[-1], changed.logits[-1]))
        with self.assertRaises(ValueError):
            gate.fit(x, y, tools * 0)


if __name__ == "__main__":
    unittest.main()
