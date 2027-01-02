import unittest

import rtm_repair_memodaydory_bowerbird as z
import torch


class Checks(unittest.TestCase):
    def test_menu(self):
        prob = torch.full((1, 4, 2), 0.5, dtype=z.g.D)
        mean = torch.zeros_like(prob)
        mean[0, 1] = torch.tensor([-1, 1])
        yes = torch.ones(1, dtype=z.g.D)
        self.assertEqual(z.decide(prob, mean, yes, yes, "write").item(), 0)
        self.assertEqual(z.decide(prob, mean, -yes, yes, "write").item(), 1)
        self.assertEqual(z.decide(prob, mean, yes, yes, "source").item(), 1)

    def test_purchase(self):
        tool = z.Tool(torch.tensor([[0, 1, 0, 0], [0, 0, 0, 1]]))
        self.assertEqual(tool(torch.tensor([1, 3])).tolist(), [1, 1])
        with self.assertRaises(ValueError):
            tool(torch.tensor([4, 0]))

    def test_truth(self):
        axis = torch.eye(8, dtype=z.g.D)[0]
        x, tool, ans = z.world(4401699, 12, axis, 0, True)
        self.assertTrue(
            torch.equal(tool(torch.ones(24, dtype=torch.long)).bool(), ans.correction)
        )
        self.assertTrue(torch.equal(tool(torch.full((24,), 2)).bool(), ans.switch))
        self.assertTrue((ans.conflict.view(-1, 2).sum(1) == 1).all())
        self.assertTrue(torch.equal(x.history[::2], x.history[1::2]))

    def test_posterior(self):
        axis = torch.eye(8, dtype=z.g.D)[0]
        prob, mean, alloc = z.calibrate(4401698, axis, 0, n=17)
        self.assertEqual(sum(alloc), 17)
        self.assertTrue((mean.abs() <= 1).all())
        torch.testing.assert_close(prob.sum(-1), torch.ones_like(mean[:, :, 0]))
