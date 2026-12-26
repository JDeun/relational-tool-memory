import unittest

import numpy as np
import rtm_repair_memodaycheckcost_measure as src
import rtm_repair_memodaycheckcost_score as score
import rtm_repair_memodaycheckcost_verify as audit


class ExactBudgetTests(unittest.TestCase):
    def test_full_enumeration(self):
        table = src.solve()
        exact = score.integrate(table)
        avg = exact.sum(1) / 2
        self.assertEqual(
            float(avg[0, 0]), table["loss"][~table["states"].any(1)].item()
        )
        self.assertEqual(float(avg[0, 1]), 10.5)
        self.assertEqual(float(avg[0, 2]), 14.0)
        times = np.zeros((9, 4, 2, 2), int)
        order = src.schedule()
        for j, row in enumerate(order):
            for i, a in enumerate(row):
                times[j, a] = 100 * (4 * j + i) + np.array([0, 40 - 5 * a])
        raw = {
            "ticks": times,
            "verified": np.full((9, 4), 1536),
            "order": order,
            "initial": np.array([1, 1]),
        }
        out = {
            "risk": exact.astype(float),
            "numerator": np.vectorize(lambda x: x.numerator)(exact),
            "denominator": np.vectorize(lambda x: x.denominator)(exact),
            "expected": avg.astype(float),
            "faster": True,
            "bound": True,
            "ms": np.repeat((40 - 5 * np.arange(4))[:, None], 2, 1) / 1e6,
        }
        self.assertTrue(audit.verify(raw, out)["reproduced"])
        raw["ticks"][3, 1, 0, 0] = 0
        with self.assertRaises(ValueError):
            audit.verify(raw, out)
