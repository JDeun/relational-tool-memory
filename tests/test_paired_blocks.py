import itertools
import unittest

import numpy as np
import rtm_carry_online_budget_paired_blocks as blocks


class TestBlocks(unittest.TestCase):
    def test_brute_force_equal_strata(self):
        rng = np.random.default_rng(91)
        for size in (1, 2):
            for _ in range(12):
                x = rng.normal(0.5, 1, (size, 4))
                row = blocks.sensitivity(x)
                values = {}
                for mask in itertools.product((False, True), repeat=x.size):
                    m = np.array(mask).reshape(x.shape)
                    if m.all(1).any():
                        continue
                    loss = np.mean(
                        [z[~idx].mean() for z, idx in zip(x, m, strict=True)]
                    )
                    values[sum(mask)] = min(values.get(sum(mask), np.inf), loss)
                self.assertAlmostEqual(row["oneMin"], values[1])
                self.assertEqual(
                    row["break"],
                    min(
                        (k for k, v in values.items() if v <= blocks.EPS), default=None
                    ),
                )

    def test_none_and_zero(self):
        self.assertIsNone(blocks.sensitivity(np.ones((2, 16)))["break"])
        self.assertEqual(blocks.sensitivity(np.zeros((1, 16)))["break"], 0)
