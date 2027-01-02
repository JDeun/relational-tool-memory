"""Expiration changes a record only when another confirmation has arrived."""

import unittest

import numpy as np
import rtm_carry_transfer_expire_trial as trial

model = trial.model


class ExpiryChecks(unittest.TestCase):
    def test_routes(self):
        rng = np.random.default_rng(205901)
        a, b = rng.normal(size=(2, 12, 11))
        b[:, :7] = a[:, :7]
        w = rng.normal(size=(3, 12))
        added = np.arange(12) % 2 == 0
        r = model.apply(a, b, w, added)
        np.testing.assert_allclose(r[1], w[0, 0] + a @ w[0, 1:])
        np.testing.assert_allclose(r[2], w[0, 0] + a[:, :7] @ w[0, 1:8])
        np.testing.assert_array_equal(r[0] + r[3], r[1] + r[2])
        np.testing.assert_array_equal(r[0, added], r[2, added])
        np.testing.assert_array_equal(r[0, ~added], r[1, ~added])
        np.testing.assert_array_equal(r[5, ~added], r[6, ~added])
        a[added, 7:] += 5
        b[added, 7:] -= 1
        after = model.apply(a, b, w, added)
        for i in (0, 2, 4, 5):
            np.testing.assert_array_equal(r[i], after[i])
        self.assertGreater(abs(r[1] - after[1]).max(), 0)

    def test_reset(self):
        doc = model.panel.read(model.features.PATH)
        groups, _, _ = model.groups(doc)
        slot = doc["slot"]
        np.testing.assert_array_equal(sum(groups.values()), (slot != 0).astype(int))
        count = (doc["steps"][:, :, None] <= np.arange(64)).sum(1)
        # A separate chronological reference uses a fresh dictionary per path.
        cast = np.zeros_like(slot, dtype=int)
        for i, j in np.ndindex(slot.shape[:2]):
            first = {}
            for t, s in enumerate(slot[i, j]):
                if not s:
                    continue
                if s not in first:
                    first[s] = count[i, t]
                    cast[i, j, t] = 1
                else:
                    cast[i, j, t] = 2 if count[i, t] == first[s] else 3
        for n, k in enumerate(("first", "same", "new"), 1):
            np.testing.assert_array_equal(cast == n, groups[k])
        self.assertEqual(int((cast == 3).sum()), 25023)
