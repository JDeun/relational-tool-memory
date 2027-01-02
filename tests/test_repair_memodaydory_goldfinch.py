import unittest

import rtm_repair_memodaydory_goldfinch as f
import torch


class HiddenWrite(unittest.TestCase):
    def setUp(self):
        self.z = torch.zeros((2, 4, 3, 2), dtype=torch.double)
        self.q = torch.zeros((2, 4, 3), dtype=torch.double)
        self.q[:, 3] = torch.tensor([0.5, 0.25, 0.5])
        self.s = torch.tensor([-1, 1])

    def test_minimum_norm(self):
        new, cost = f.edit(self.z, 21, self.s, self.q, "orthogonal")
        self.assertEqual(cost["exceptions"], 0)
        self.assertEqual(cost["changed_coordinates"], 6)
        a = f.t.A
        self.assertEqual(new[1, 3, :, 1].tolist(), [-a / 4, a, -a / 4])
        self.assertEqual(float(self.z.abs().max()), 0)
        self.assertEqual(float((new * self.q[..., None]).sum(-2).abs().max()), 0)
        # An additional orthogonal direction leaves the same read at higher cost.
        alternative = new.clone()
        alternative[:, 3, 0, 1] += a
        alternative[:, 3, 2, 1] -= a
        self.assertGreater(float(alternative.square().sum()), cost["edit_sq"])

    def test_zero_denominator(self):
        self.q[:, 3, 0] = 0
        self.q[:, 3, 2] = 0
        expected, _ = f.edit(self.z, 21, self.s, self.q, "overwrite")
        for mode, count in (("orthogonal", 2), ("regularized", 0)):
            actual, cost = f.edit(self.z, 21, self.s, self.q, mode)
            self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(cost["exceptions"], count)

    def test_regularization(self):
        z, cost = f.edit(self.z, 21, self.s, self.q, "regularized")
        exact, high = f.edit(self.z, 21, self.s, self.q, "orthogonal")
        self.assertLess(cost["edit_sq"], high["edit_sq"])
        self.assertTrue(torch.equal(z[:, 3, 1, 1], exact[:, 3, 1, 1]))
        change = (z * self.q[..., None]).sum(-2)[1, 3, 1]
        self.assertAlmostEqual(float(change), f.t.A * 0.25 / 33)

    def test_future_query(self):
        edited, _ = f.edit(self.z, 21, self.s, self.q, "orthogonal")
        later = self.q.clone()
        later[:, 3, 1] = 0
        r = (edited * later[..., None]).sum(-2)
        zero = torch.zeros_like(r)
        clean = f.Frame(self.s, zero, zero, zero, zero, {})
        delayed = f.Frame(self.s, r, r, r, r, {})
        report = f.deviation(delayed, clean)
        self.assertEqual(report["local_raw_failures"], 0)
        self.assertEqual(report["base_raw_failures"], 2)
        self.assertEqual(report["output_local_ok_base_failed"], 2)

    def test_overwrite_matches_existing_method(self):
        self.z[:, 3, 1, 1] = 10
        new, cost = f.edit(self.z, 21, self.s, self.q, "overwrite")
        expected, _ = f.t.edit(self.z, 21, self.s, False)
        self.assertTrue(torch.equal(new, expected))
        self.assertEqual(cost["changed_coordinates"], 2)
