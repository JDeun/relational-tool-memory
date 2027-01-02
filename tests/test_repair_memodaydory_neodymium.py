import unittest

import rtm_repair_memodaydory_neodymium as nd
import torch


class Neodymium(unittest.TestCase):
    def test_compare(self):
        a = torch.zeros(3, 2, dtype=nd.DT)
        b = a.clone()
        b[0, 1] = nd.TOL / 2
        self.assertEqual(nd.changed(a, b), [0, 0])
        self.assertEqual(nd.changed(a > 0, b > 0), [0, 1])

    def test_repair(self):
        w = nd.ta.initialize(1734795, "site4")
        r = nd.inspect(1734795, w, n=8, old=1, m=3)
        self.assertEqual(r["stages"][2]["bits"], [0] * 4)
        self.assertEqual(r["stages"][3]["scores"], r["stages"][1]["scores"])
        self.assertEqual(r["stages"][1]["scores"][3], 0)

    def test_zero(self):
        r = nd.inspect(1734796, torch.zeros(51, dtype=nd.DT), n=4, old=1, m=3)
        for stage in r["stages"]:
            self.assertEqual(stage["scores"], [0] * 4)
            self.assertEqual(stage["write_rows"], [0] * 4)
