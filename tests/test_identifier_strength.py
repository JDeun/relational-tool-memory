import unittest

import numpy as np
import rtm_identifier_strength_plan as f
import rtm_identifier_strength_score as s


class TestSignedStrength(unittest.TestCase):
    def test_linear_limit_and_swap(self):
        rng = np.random.default_rng(645)
        z = rng.normal(size=(112, 5))
        a = np.array([0.0, 0.25, -0.4, 1.0, -1.0])
        v = a[:, None, None] * z
        base, actual = f.signed(v, z, 2.0, f.data.orders())
        np.testing.assert_allclose(actual, a[:, None] * base, atol=1e-12, rtol=0)
        with self.assertRaises(ArithmeticError):
            f.signed(v, z * 0, 2.0, f.data.orders())

    def test_integrated_cost(self):
        grid = f.history.grid()
        post = f.history.posterior(grid)
        y = np.tile([1.0, 1.0, 0.0, 0.0], 12)
        chosen = np.where(y == 1, 0.9, 0.1)
        p0 = np.broadcast_to(
            np.stack([chosen, 1 - chosen]), (len(f.ARMS), 2, 48)
        ).copy()
        p0[6] = 0.5
        base = np.log(chosen / (1 - chosen))
        logits = (1 - 2 * post["q"][:, None]) * base
        a = f.arrange(base, logits, p0, post["q"])
        p = {**post, "history": grid, **{k: np.stack([v, v]) for k, v in a.items()}}
        mask = p["mask"].reshape(-1, 2, 48)
        events = {
            "truth": np.array([[y, 1 - y], [1 - y, y]]),
            "reply": np.where(mask[:, :, None], np.arange(2)[:, None], 2),
        }
        v = s.score(p, events)
        self.assertFalse(v["adopt"].any())
        np.testing.assert_array_equal(v["mean"][:, 0], v["mean"][:, 2])
        np.testing.assert_allclose(v["mean"][:, 6], 0.25, atol=1e-12)
        np.testing.assert_allclose(v["checksPerPanel"][:, 0], 12, atol=1e-12)
        np.testing.assert_allclose(
            v["mean"][:, 1],
            0.25 * (0.04 + 0.01) + 0.75 * v["meanBefore"][:, 1],
            atol=1e-12,
        )
        np.testing.assert_array_equal(v["probGap"], 0.0)
