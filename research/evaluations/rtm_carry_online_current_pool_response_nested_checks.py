"""Check nested exclusion, first-stage reuse, and withheld records."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_current_pool_response_nested as study


class Nested(unittest.TestCase):
    def test_pairs(self):
        ids = []
        for i, j in itertools.permutations(range(5), 2):
            triple = study.inner_ids(i, j)
            self.assertEqual(set(triple), set(range(5)) - {i, j})
            ids.append(triple)
        self.assertEqual(len(set(ids)), 10)
        self.assertTrue(all(ids.count(k) == 2 for k in ids))
        with self.assertRaises(AssertionError):
            study.inner_ids(1, 1)

    def test_no_access(self):
        rng = np.random.default_rng(3030)
        features = [None]
        for i in range(4):
            x = rng.normal(size=(2, 2, 9, 4, 20))
            x[..., 0] = 1.0
            x[..., 1:3] = 0.0
            z = rng.normal(size=(2, 2, 9, 6, 4))
            z[..., 5, :] = 0
            d, r = rng.normal(size=(2, 2, 2, 9, 4))
            d[..., 1:] = 0
            features.append((x, z, d != 0, d, r))
        models = {}
        for i in range(1, 5):
            ids = study.inner_ids(0, i)
            subset = [v if j in ids else None for j, v in enumerate(features)]
            stats = [study.common_stats(v) if v is not None else None for v in subset]
            fit = study.base_fit(subset, stats, ids)
            self.assertNotIn(study.prev.TRIALS[i], fit["trained"])
            models[ids] = fit
        fit = study.second_fit(features, 0, models)
        self.assertNotIn(study.prev.TRIALS[0], fit["trained"])
        self.assertEqual(len(fit["inner"]), 4)
        self.assertLess(max(fit["errors"]), 1e-10)


if __name__ == "__main__":
    unittest.main()
