import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_redstart_fit as f


class Check(unittest.TestCase):
    def test_heads(self):
        # A hand fixture with arbitrary vectors and duplicated branch labels.
        n = 16
        X = np.arange(1, 19 * 3 * 4 + 1).reshape(19, 3, 4)
        x = np.cos(X)
        cache = {
            k: np.stack((x, x), 1)
            for k in ("small", "group", "removed", "fixed", "fold", "value", "output")
        }
        cache.update(
            tri=X.astype(np.int32),
            unknown=np.zeros((19, 3), bool),
            fields=np.stack([x] * 4),
        )
        for k in ("isolated", "masked", "position"):
            cache[k] = x[:, 2]
        with patch.object(f, "calibration", return_value=(0.5,) * 10):
            v = f.heads(
                cache,
                {"parts": [[j % 2, j // 2 % 2, 1, 0] for j in range(n)]},
                list(range(8)) * 2,
                {},
            )
        self.assertEqual(len(v["small"]), 3)
        self.assertEqual(v["small"], v["fold"])
        self.assertEqual(len(v["position"][0]), 2)
