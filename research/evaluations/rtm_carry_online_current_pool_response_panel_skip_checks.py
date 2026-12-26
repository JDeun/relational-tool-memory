"""Count actual inputs to the reader and check scatter order and empty batches."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_pool_response_panel_skip as bench
import torch


class Skip(unittest.TestCase):
    def test_skip(self):
        rng = np.random.default_rng(286301)
        x = torch.from_numpy(rng.normal(size=(411, 2, 2, 8)))
        w = {"internal": 2.0, "direct": 3.0}

        def read(reader, b, weight, kind):
            self.assertLessEqual(len(b), 256)
            reader.append(b)
            self.assertEqual(w[kind], weight)
            return weight * b[:, 0, :4]

        with patch.object(bench.fit.joint, "read", side_effect=read):
            for n in (0, 1, 183, 411):
                x[:, :, 1, 3] = 0
                x[torch.from_numpy(rng.permutation(len(x))[:n]), :, 1, 3] = 1
                for name in bench.ORDER:
                    calls = []
                    y, count = bench.execute(calls, w, x, name)
                    flag = (
                        x[:, 0, 1, 3].bool()
                        if name != "internal"
                        else torch.ones(len(x), dtype=torch.bool)
                    )
                    self.assertEqual(count, int(2 * flag.sum()))
                    self.assertEqual(sum(map(len, calls)), count)
                    if count:
                        self.assertTrue(
                            torch.equal(torch.cat(calls), x[flag].reshape(-1, 2, 8))
                        )
                    expected = x[:, :, 0, :4] * (3 if name == "gatedDirect" else 2)
                    expected[~flag] = 0
                    self.assertTrue(torch.equal(y, expected))

    def test_weighting(self):
        a = np.array([0.15, 0.7, 0.0, 0.2, 0.4, 0.6, 0.3, 0.1, 0.8])
        self.assertAlmostEqual(
            a[bench.MODES["weighted"]].mean(), float(a @ bench.prev.old.W)
        )
        np.testing.assert_array_equal(a[bench.MODES["equal"]], a)


if __name__ == "__main__":
    unittest.main()
