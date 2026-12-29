import unittest
from itertools import permutations

import numpy as np
import rtm_repair_memodaydory_stonebranchjay as v


class TestLookup(unittest.TestCase):
    def test_exact(self):
        n = 6
        K = v.r.truth()
        arr, _ = v.triples(K, n)
        for z in range(1, n):
            raw = np.zeros_like(arr[0])
            count = 0
            for order in permutations([j for j in range(1, n) if j != z]):
                x = np.array((0, z, *order))
                count += 1
                for y in range(n):
                    key = x[[y, (y + 1) % n, (y - 1) % n]]
                    for i in range(3):
                        for j in range(3):
                            raw[key[i], key[j], :, x[y]] += [K[i, j], K[j, i]]
            np.testing.assert_allclose(raw / count, arr[z], atol=2e-12, rtol=0)

    def test_response(self):
        for k in v.a.CASES:
            old, x, y = v.weights(np.eye(7)[0], 8, *v.config(k))
            self.assertAlmostEqual(old.sum(), 1.0)
            self.assertAlmostEqual((x + y).sum(), 1.0)

    def test_noise(self):
        model = v.b.fit(162756001)
        tables = {n: v.triples(model[2].kernel, n) for n in (6, 8)}
        for k in v.a.CASES:
            row = v.trial(162756200 + k, k, model, tables, 128)
            if k < 6:
                self.assertEqual(row["tied"], 0)
