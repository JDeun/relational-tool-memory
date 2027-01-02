import unittest

import numpy as np
import rtm_repair_keycopy_policy as p


class Selection(unittest.TestCase):
    def test_unused(self):
        r = np.random.default_rng(7402)
        cal = np.array(list(np.ndindex(8, 2, 2, 2)))
        x = {"hidden": r.normal(size=(320, 8)), "logits": r.normal(size=(25, 320, 2))}
        result = p.fit(cal, x)
        self.assertEqual(result["votes"].shape, (160, 2, 9))
        np.testing.assert_array_equal(
            result["votes"][:, 0, 6:], -result["votes"][:, 1, 6:]
        )
        x["logits"][23:] *= -1
        other = p.fit(cal, x)
        np.testing.assert_array_equal(
            other["votes"][:, :, :5], result["votes"][:, :, :5]
        )
        x["logits"][:, 64:] *= -1
        x["hidden"][64:] *= -1
        changed = p.fit(cal, x)
        for k in ("calibration", "selected", "alpha"):
            np.testing.assert_array_equal(changed[k], result[k])

    def test_missing(self):
        with self.assertRaises(ValueError):
            p.fit(None, {"logits": np.zeros((23, 320, 2))})
