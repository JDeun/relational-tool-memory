import unittest

import numpy as np
import rtm_repair_memodaydory_sandbirchauk as own


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(408166001, 408166002))
        self.assertEqual(z["acquisition"], "past_accuracy")
        self.assertEqual(len(z["gold"]), 8)
        for i, records in enumerate(z["forecasts"]):
            self.assertIn(len(records), (1, 2))
            for j, key in enumerate(
                ("reference", "cell", "time", "plan", "thin_old", "thin_new")
            ):
                t, k, b = (
                    z["crossed"][key]["checks"][i][:3]
                    if j
                    else z["reference"]["checks"][i][:3]
                )
                trail = next(row for row in records if row[0] == t)
                self.assertEqual(k, trail[11 + j % 2] if j < 4 else trail[13][6])
                nxt = np.array(trail[9][1 + 2 * k + b])
                ref = np.array(z["update"][key]["ledger"][i][2]).sum((0, 1))
                np.testing.assert_allclose(nxt / nxt.sum(), ref, rtol=0.0, atol=1e-10)
                spatial = np.asarray(trail[13][2][1 + 2 * k + b])
                L, R = map(np.asarray, z["update"][key]["ledger"][i][2:4])
                np.testing.assert_allclose(
                    spatial / spatial.sum(),
                    L.sum(0)[:, None, :] * R,
                    rtol=0.0,
                    atol=1e-10,
                )

    def test_query(self):
        x, tables, masks = self.example()
        thin = own.bit_only(x)
        p = own.translate(x, masks, tables)
        r = own.translate(thin, masks, tables)
        g, b = own.gains(p)
        np.testing.assert_allclose(g, [0.5, 0, 0])
        np.testing.assert_allclose(b, g)
        np.testing.assert_allclose(own.gains(r), np.zeros((2, 3)))
        np.testing.assert_allclose(x[1], thin[1])
        self.assertEqual(own.prefer(own.Future().scores(None, r), 2), 2)

    def example(self):
        x = np.zeros((3, 2, 2, 10, 2))
        for w in (0, 1):
            for i in (0, 1):
                for q, b in enumerate([w, i, 0]):
                    x[q, b, 0, w, i] = 0.25
        tables = np.stack([np.eye(4)[np.arange(20) // 2 % 2]] * 2)
        masks = np.zeros((2, 10), dtype=bool)
        return x, tables, masks
