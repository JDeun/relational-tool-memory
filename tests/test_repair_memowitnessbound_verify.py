"""Synthetic tests of observable-information limits on endpoint selection."""

import unittest

import numpy as np
import rtm_repair_memowitnessbound_verify as p
from rtm_repair_memowitnesscal_verify import _scores


def study():
    action = np.zeros((13, 13, 13, 2, 3, 5), np.int8)
    i, j, k = np.indices((13, 13, 13))
    for s, n in enumerate((i, j)):
        action[:, :, :, s, :, 1] = (n > k)[..., None]
    action[..., 2, 0] = 1
    action[..., 2] = 1
    return {
        "action": action,
        "witness": np.zeros((64, 2, 2, 2, 2), np.int8),
        "endpoints": np.zeros((2, 3, 64, 2, 2, 2, 2, 2, 8), np.int8),
    }


class BoundTests(unittest.TestCase):
    def test_group_before_optimization(self):
        x = study()
        # Cooperating and inverted readers alternate by tool order.
        # Keeping is best on some rows and switching on the others, but
        # every audit-defined group has zero net gain at every count.
        for order, h, b in np.ndindex(2, 2, 2):
            old = 1 - 2 * (h ^ order)
            block = x["endpoints"][:, :, :, order, h, b, :, :, 0]
            block[..., 0] = old
            block[..., 1] = -old
        np.testing.assert_allclose(p._table(x), 0.5, atol=1e-12, rtol=0)
        # A witness distinguishing those groups changes the last bound,
        # and a sign-dependent calibrated rule benefits too.
        x["witness"][:, 0] = -1
        x["witness"][:, 1] = 1
        observed = _scores(x)
        t = p._table(x)
        np.testing.assert_allclose(t[..., 3], 0.5, atol=1e-12, rtol=0)
        self.assertTrue((t[:, 0, 4] >= t[:, 0, 1]).all())
        self.assertTrue((t[:, 0, 1] > 0.5).all())
        np.testing.assert_allclose(t[:, 1:], 0.5, atol=1e-12, rtol=0)
        p.verify(x, observed, {"table": t})
        t[0, 1, 4] = 0.6
        with self.assertRaises(AssertionError):
            p.verify(x, observed, {"table": t})

    def test_hidden_error_rates(self):
        from math import comb

        x = study()
        for h in (0, 1):
            block = x["endpoints"][:, :, :, :, h, :, :, :, 2]
            block[:] = 1 - 2 * h
            block[..., 0, 1] = 2 * h - 1
        t = p._table(x)

        # Given audit counts, switching replaces error e by error q
        # on the first slot only. Compare with direct posterior averaging.
        def law(e):
            return np.array(
                [comb(12, a) * e**a * (1 - e) ** (12 - a) for a in range(13)]
            )

        total = np.zeros((13, 13, 13))
        privileged = 0
        for e, f in (
            (0.25, 0.10),
            (0.10, 0.25),
            (0.45, 0.05),
            (0.05, 0.45),
            (0.2, 0.2),
        ):
            for q in (0, 0.1, 0.25, 0.45):
                total += (e - q) / 40 * np.einsum("i,j,k->ijk", law(e), law(f), law(q))
                privileged += max(0, e - q) / 40
        best = np.maximum(total, 0).sum()
        self.assertLess(best, privileged)
        np.testing.assert_allclose(t[:, 2, 3:], 0.79 + best, atol=1e-12, rtol=0)
        np.testing.assert_allclose(t[:, 2, 0], 0.79, atol=1e-12, rtol=0)

    def test_random_profiles_and_reject_invalid_rules(self):
        x = study()
        rng = np.random.default_rng(8013)
        for k in ("witness", "endpoints"):
            x[k][:] = rng.integers(-1, 2, x[k].shape)
        y = _scores(x)
        t = p._table(x)
        p.verify(x, y, {"table": t})
        y["summary"][0, 0, 0] += 0.01
        with self.assertRaises(AssertionError):
            p.verify(x, y, {"table": t})
        x["action"][0, 0, 0, 0, 0, 1] = 1
        with self.assertRaises(ValueError):
            p._table(x)
