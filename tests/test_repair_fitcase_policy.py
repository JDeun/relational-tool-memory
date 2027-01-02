import unittest

import numpy as np
import rtm_repair_fitcase_check as audit
import rtm_repair_fitcase_policy as p


class Choice(unittest.TestCase):
    def test_reversal(self):
        rng = np.random.default_rng(7291)
        data = p.io.load(p.a.DEST, p.PINS[7186])
        h = rng.normal(size=(128, 2, 5, 9)).astype("f")
        x, y = p.inputs(data, h)
        a, b = audit.features(data, h)
        np.testing.assert_allclose(x, a, atol=1e-10)
        np.testing.assert_allclose(y, b, atol=1e-10)
        xx, yy = p.inputs({**data, "receipt": -data["receipt"]}, h)
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_array_equal(y, -yy)
        test = [(data, h)]
        np.testing.assert_allclose(p.train(test), audit.fit(test), atol=1e-10)

    def test_unobserved_label_and_each_history_exchange(self):
        rng = np.random.default_rng(17291)
        data = p.io.load(p.a.DEST, p.PINS[7186])
        h = rng.normal(size=(128, 2, 5, 9)).astype("f")
        expected, part = p.inputs(data, h)
        # Exchange the two outputs of either historical input in storage.
        for v in (0, 1):
            perm = np.arange(4)
            perm[v], perm[2 + v] = 2 + v, v
            idx = data["index"].copy()
            idx[:, 2] = 1 - idx[:, 2]
            row = data["order"]
            relabeled = {
                **data,
                "index": idx,
                "order": row // 4 * 4 + perm[row % 4],
                "receipt": data["receipt"].reshape(16, 4)[:, perm].ravel(),
                "cross": data["cross"][:, :, perm],
                "gram": data["gram"][:, :, perm][:, :, :, perm],
            }
            x, y = p.inputs(relabeled, h)
            np.testing.assert_allclose(x, expected, atol=1e-12)
            np.testing.assert_allclose(y, part, atol=1e-12)

    def test_per_display(self):
        q = np.full((*p.prior.prev.PATH, 2), 0.8)
        u = np.tile([[0.8, 0.3], [0.7, 0.9]], (128, 1, 1))
        mag = np.tile([0.4, 0.6], (128, 2, 1))
        slot = np.arange(128) % 16
        a = p.route(u, mag, q, slot)
        self.assertTrue((a == [2, 1]).all())
        self.assertTrue((p.route(u, mag * 0, q, slot) == 3).all())
        self.assertFalse(p.route(u * 0.1, mag, q, slot).any())
        self.assertFalse(p.route(u, mag, q * 0.85, slot).any())
        with self.assertRaises(ValueError):
            p.route(u * 2, mag, q, slot)
