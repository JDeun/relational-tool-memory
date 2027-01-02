import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_validity as m


class Validity(unittest.TestCase):
    def test_axes(self):
        x = np.arange(3 * 256, dtype=float).reshape(3, 256, 1)
        grid = m.reshape(x)
        self.assertEqual(grid[2, 3, 1, 8, 0], 256 + 2 * 64 + 3 * 16 + 8)
        with self.assertRaises(ValueError):
            m.reshape(x[:, :-1])

    def test_conjunction_recovered_from_outer(self):
        rows, *_ = m.run.Validity("qwen").inputs(m.source.DEST)
        raw, outer, old, rel = m.raw_features(rows.numpy())
        z = outer.reshape(3, 256, 8, 8)
        posterior = 0.5 + 2 * z[..., 4:7, 1].sum(-1) - z[..., 0, 1]
        with np.load(m.source.DEST) as f:
            e, _, r, q = f["bits"]
            args = f["mass"], f["labels"], f["target"], e, r, q
            np.testing.assert_allclose(
                posterior,
                np.broadcast_to(f["target"].ravel(), posterior.shape),
                atol=1e-12,
                rtol=0,
            )
        results = m.evaluate(
            [m.reshape(x) for x in (outer, outer, outer, raw, raw, outer, old, rel)],
            args,
        )
        avg = m.summarize([results] * 5)
        self.assertTrue(all(m.assess(avg).values()))
        self.assertLess(avg["outer"]["excess"][0][1], 1e-4)
        self.assertLess(avg["exact"]["excess"][0][1], 1e-12)
        avg["hidden"]["flip"][1][1] = 0.49
        self.assertFalse(m.assess(avg)["increase"])
        avg["hidden"]["placeboError"] = 1e-7
        self.assertFalse(m.assess(avg)["placebo"])
