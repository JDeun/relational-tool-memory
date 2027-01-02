import unittest

import numpy as np
import rtm_repair_rulefresh_policy as p


class Freeze(unittest.TestCase):
    def test_budgets(self):
        d = p.io.load(p.src.DEST, p.PINS[7354])
        f = p.plans(
            {k: d[k] for k in ("historyExample", "receipt", "observed", "probes")}
        )
        self.assertEqual(f["state"].shape, (16, 4, 2, 136, 5))
        np.testing.assert_array_equal(f["state"][..., :4], f["original"])

    def test_blind(self):
        d = p.io.load(p.src.DEST, p.PINS[7354])
        rng = np.random.default_rng(7357)
        x = {
            "logits": rng.normal(size=(31, 128, 2, 2)),
            "hidden": rng.normal(size=(128, 2, 5, 4)).astype(np.float32),
        }
        first = p.bank(d, x)
        self.assertEqual(first.shape, (2, 4, 2, 128, 251))
        d["index"][:, 2] ^= 1
        d["observed"][:] = ""
        d["score"][1:] = np.nan
        np.testing.assert_array_equal(first, p.bank(d, x))
        x["logits"][1:] *= -1
        np.testing.assert_array_equal(first[..., 6:], p.bank(d, x)[..., 6:])
        np.testing.assert_array_equal(first[:, :, 0, :, 6:], first[:, :, 1, :, 6:])
        np.testing.assert_array_equal(first[0, ..., 4:6], first[1, ..., 4:6])
        x["logits"] = x["logits"][:30]
        with self.assertRaises(ValueError):
            p.bank(d, x)
