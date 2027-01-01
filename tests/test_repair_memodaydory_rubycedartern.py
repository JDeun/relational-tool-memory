import unittest

import numpy as np
import rtm_repair_memodaydory_rubycedartern as own


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(406366001, 406366002))
        self.assertEqual(z["acquisition"], "bit_brier")
        self.assertEqual(len(z["gold"]), 8)
        for i, records in enumerate(z["forecasts"]):
            self.assertIn(len(records), (1, 2))
            for j, key in enumerate(("reference", "cell", "time", "plan")):
                t, k, b = (
                    z["crossed"][key]["checks"][i][:3]
                    if j
                    else z["reference"]["checks"][i][:3]
                )
                trail = next(row for row in records if row[0] == t)
                self.assertEqual(k, trail[11 + j % 2])
                nxt = np.array(trail[9][1 + 2 * k + b])
                ref = np.array(z["update"][key]["ledger"][i][2]).sum((0, 1))
                np.testing.assert_allclose(nxt / nxt.sum(), ref, rtol=0.0, atol=1e-10)

    def test_scores(self):
        p = np.array(
            [
                [[0.45, 0.05], [0.3, 0.2]],
                [[0.36, 0.14], [0.07, 0.43]],
                [[0.8, 0.2], [0.0, 0.0]],
            ]
        )
        g = own.Future().scores(np.zeros(3), p)
        np.testing.assert_allclose(g, [0.045, 0.1682, 0.0], rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(
            own.Future().scores(np.zeros(3), p[:, ::-1]), g, rtol=0.0, atol=1e-12
        )
