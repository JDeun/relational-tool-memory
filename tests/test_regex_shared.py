import unittest

import numpy as np
import rtm_regex_shared as s


class SharedBudget(unittest.TestCase):
    def test_value_by_brute_actions(self):
        with np.load(s.DEST.with_suffix(".npz")) as v:
            c2, c3 = v["c2"], v["c3"]
            w = v["prior"]
            est = v["estimates"]
            q0 = est[:, :, None, :, 1]
            q1 = est[:, :, None, :, 2]

            def risk(prob, c):
                return np.minimum.reduce([prob * a + (1 - prob) * b for a, b in c.T])

            l = risk((1 - w) * q0 + w * q1, c3)
            for i, n in enumerate((1, 4, 16)):
                a = risk(q0, c2) + (n - 1) * risk(q0, c3)
                b = risk(q1, c2) + (n - 1) * risk(q1, c3)
                margin = n * l - ((1 - w) * a + w * b)
                np.testing.assert_allclose(
                    v["value"][:, :, :, i], margin, rtol=0, atol=1e-12
                )
                np.testing.assert_array_equal(
                    v["verify"][:, :, :, i, 2], margin > 0.02 + 1e-12
                )
            checks = v["verify"]
            self.assertTrue((checks[..., 2, :] <= checks[..., 3, :]).all())
            self.assertFalse(checks[..., 0, :].any())
            self.assertTrue(checks[..., 1, :].all())
            np.testing.assert_array_equal(v["first"][~checks], v["later"][~checks])
            for key in ("first", "later"):
                a = v[key][~checks]
                np.testing.assert_array_equal(a[:, 0], a[:, 1])

    def test_no_overdraft_and_observations(self):
        with (
            np.load(s.DEST.with_suffix(".npz")) as v,
            np.load(s.regex.DEST.with_suffix(".npz")) as dev,
        ):
            probes, replies = v["queries"], v["replies"]
            self.assertEqual(probes.shape, (3, 8, 8, 2))
            for a, old, k in np.ndindex(3, 8, 8):
                seen = {}
                for j, b in zip(probes[a, old, k], replies[a, old, k], strict=True):
                    if j >= 0:
                        self.assertEqual(b, dev["signatures"][k, j])
                        seen[int(j)] = int(b)
                self.assertLessEqual(len(seen) + 1, 3)
                p = s.regex.update(dev["signatures"], dev["weights"][a, old], seen)
                np.testing.assert_allclose(p, v["posterior"][a, old, k], atol=1e-12)
