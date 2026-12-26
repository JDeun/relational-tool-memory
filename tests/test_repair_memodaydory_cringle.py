"""Manual vector identities, without the generated trials."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_cringle as cr


@unittest.skipIf(torch is None, "torch")
class Cringle(unittest.TestCase):
    def test_joint_selection(self):
        s = torch.tensor([[[9.0, 11.0], [8.0, 1.0], [1.0, 4.0]]])
        self.assertEqual(cr.locations(s).tolist(), [[1, 0]])
        with self.assertRaises(ValueError):
            cr.locations(s[:, :1])

    def test_edit_reverse(self):
        x = torch.arange(16, dtype=torch.float64).reshape(2, 4, 2)
        idx = torch.tensor([[3, 1], [0, 2]])
        d = x.new_tensor([0.0, 1.0])
        mask = torch.tensor([True, False])
        y = cr.edit(x, idx, d, mask)
        self.assertTrue(torch.equal(y[0, 3], x.new_tensor([6.0, 3.0])))
        self.assertTrue(torch.equal(y[1], x[1]))
        self.assertTrue(torch.equal(x.mean(1), y.mean(1)))
        self.assertTrue(torch.equal(cr.edit(y, idx, d, mask), x))
        with self.assertRaises(ValueError):
            cr.edit(x, idx * 0, d, mask)

    def test_shifted_context(self):
        x = torch.eye(3)[None]
        keys = cr.keys(x)
        self.assertTrue(torch.equal(keys[:, 1:, :3], x[:, :-1]))
        self.assertTrue(torch.equal(keys[:, 0, :3], torch.zeros(1, 3)))
