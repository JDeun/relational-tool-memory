import unittest

import numpy as np
import rtm_repair_ruleprobe_policy as p


class Freeze(unittest.TestCase):
    def test_blind(self):
        d = p.io.load(p.src.DEST, p.PINS[7339])
        rng = np.random.default_rng(7342)
        x = {
            "logits": rng.normal(size=(31, 128, 2, 2)),
            "hidden": rng.normal(size=(128, 2, 5, 4)).astype(np.float32),
        }
        r = p.bank(d, x)
        self.assertEqual(r.shape, (4, 2, 128, 251))
        d["index"][:, 2] ^= 1
        for key in ("historyExample", "query", "example", "observed", "chosen"):
            d.pop(key)
        np.testing.assert_array_equal(p.bank(d, x), r)
        for k in (6, 87, 168):
            np.testing.assert_array_equal(r[..., 0], r[..., k])
        x["logits"][1:] *= -1
        np.testing.assert_array_equal(p.bank(d, x)[..., 6:], r[..., 6:])
        with self.assertRaises(ValueError):
            p.checks(d, {"logits": np.zeros(3)})
