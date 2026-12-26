import unittest

import rtm_repair_memodaydory_topsail as x
import torch


class TopsailTest(unittest.TestCase):
    def test_persistent(self):
        cases = x.c.Cases(
            torch.arange(2),
            torch.arange(2),
            torch.zeros((2, 2, 2), dtype=torch.long),
            torch.tensor([2, 0]),
        )
        changed = x.shock(cases, 4, torch.tensor([3, 4]))
        self.assertEqual(changed.target.tolist(), [3, 0])
        self.assertEqual(changed.probes.sum((1, 2)).tolist(), [4, 0])
        self.assertEqual(cases.probes.sum(), 0)

    def test_wiring(self):
        token = {j: {k: (k, j) for k in x.METHODS} for j in (0, 4, 7)}
        trial = x.comparisons(token, 7)
        self.assertEqual(
            [trial[k][1] for k in ("matrix", "matrix_half", "matrix_blind")], [7, 4, 0]
        )

    def test_matched_direct(self):
        a = torch.tensor([[0.5, 0.0, 0.0, 0.0, 0.5, 0.0]], dtype=torch.double)
        plans = x.candidates({key: a for key in x.METHODS}, "F")
        cases = x.c.Cases(
            torch.zeros(16, dtype=torch.long),
            torch.zeros(16, dtype=torch.long),
            torch.zeros(16, 2, 2, dtype=torch.long),
            torch.zeros(16, dtype=torch.long),
        )
        result = x.grade(plans, "F", 4, a, cases)
        self.assertEqual(result["matrix"]["expected"][3], 329 / 512)
        self.assertEqual(result["population_Z"]["expected"][3], 0.5)
        d = dict(zip(x.FIELDS, result["matrix"]["sample"]))
        self.assertEqual(
            [d[k] for k in ("H", "checks", "firstE", "secondE")], [16, 32, 0, 16]
        )

    def test_event(self):
        self.assertEqual(len(set(x.FIELDS)), len(x.FIELDS))
        self.assertTrue(set(x.FIELDS).issubset(x.c.FIELDS))
