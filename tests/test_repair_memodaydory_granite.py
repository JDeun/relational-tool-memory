import unittest

import rtm_repair_memodaydory_granite as g
import torch


class TestGranite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g.f.u.setup()
        cls.net = g.prepare(27, 3)

    def test_off(self):
        y = g.run(self.net, 2, torch.zeros(3, dtype=torch.bool), None)
        self.assertEqual(y.counts["project"], 9)
        self.assertEqual(y.counts["output"], 9)
        self.assertEqual(y.counts["reverse"], 0)
        self.assertEqual(y.counts["stored_elements"], 3 * 3 * (3 * 48 + 24))

    def test_route(self):
        def effect(idx):
            self.assertEqual(idx.tolist(), [1])
            return torch.zeros((1, 4, 2), dtype=torch.float64)

        for site in g.SITES:
            y = g.run(
                self.net, site, torch.tensor([False, True, False]), effect, "matrix"
            )
            self.assertEqual(y.counts["temporary_elements"], 24)
            self.assertEqual(y.counts["reverse"], (4 - site) // 2)
            self.assertEqual(y.counts["advance"], 9)
            self.assertEqual(y.counts["mlp"], 6 + (4 - site) // 2)

    def test_mask(self):
        with self.assertRaises(ValueError):
            g.run(self.net, 4, torch.ones(3), None)

    def test_invalid_site(self):
        with self.assertRaises(ValueError):
            g.run(self.net, 3, torch.ones(3, dtype=torch.bool), None)

    def test_zero(self):
        mask = torch.ones(3, dtype=torch.bool)
        y = g.run(
            self.net, 4, mask, lambda i: torch.zeros((3, 4, 2), dtype=torch.float64)
        )
        x = g.run(self.net, 0, ~mask, None)
        self.assertEqual(g.diff(x.hidden, y.hidden)["rows"], 0)
        self.assertEqual(g.cache_error(x.stored, y.stored), 0)
