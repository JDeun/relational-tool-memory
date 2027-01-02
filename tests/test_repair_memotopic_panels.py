"""Cross-panel checks for reported service counts, comparisons and gate failures."""

import unittest

import numpy as np
from test_repair_memofield_results import get


class ServicePanels(unittest.TestCase):
    def test_original(self):
        d, y, z = get(8086), get(8089), get(8090)
        r = get(8093)
        for name in ("complete", "rate", "pass", "both", "internal"):
            np.testing.assert_array_equal(z[name], get(8091)[name])
        np.testing.assert_array_equal(
            z["complete"].sum(1)[:, [0, 1, 2]], [[1, 0, 1], [16, 0, 2]]
        )
        np.testing.assert_array_equal(z["complete"].sum(1)[:, 8:].max(1), [19, 18])
        np.testing.assert_array_equal(r["realized"], z["complete"][:, :, [0, 2]])
        np.testing.assert_array_equal(r["retrieved"][:, :, 1].sum(1), [17, 16])
        np.testing.assert_array_equal(
            (r["retrieved"][:, :, 1] & r["realized"][:, :, 0]).sum(1), [0, 15]
        )
        mask = d["mode"][256:] >= 2
        for model, sevens in enumerate((101, 68)):
            actions = y["pred"][model, mask, 0]
            np.testing.assert_array_equal(actions[:, 0], d["target"][256:][mask, 0])
            self.assertEqual((actions[:, 1] == 7).sum(), sevens)
        z2 = get(8096)
        np.testing.assert_array_equal(z2["base"][:, :, 0], z["complete"][:, :, 0])
        np.testing.assert_array_equal(z2["full"][:, :, 0, 0].sum(1), [8, 21])
        np.testing.assert_array_equal(z2["partial"][:, :, 0, 0].sum(1), [2, 19])
        self.assertFalse(z2["pass"].any())

    def test_joint(self):
        x, y = get(8101), get(8102)
        for n, old in ((8099, 8087), (8100, 8088)):
            src, capture = get(old), get(n)
            for field in ("scale", "sim"):
                np.testing.assert_array_equal(capture[field][:256], src[field][:256])
            for j, arm in enumerate(("slot", "external")):
                np.testing.assert_array_equal(
                    capture["weights"][j], src[arm + "_router"]
                )
            scores = capture["logits"].astype(float)
            np.testing.assert_array_equal(
                x["score"][n - 8099, :, :, :6].reshape(128, 6),
                scores[:, :, 6] - scores[:, :, 5],
            )
        np.testing.assert_array_equal(y["counts"][:, 0], [[0, 0, 20], [20, 22, 31]])
        np.testing.assert_array_equal(y["counts"][:, 6:, 2].max(1), [30, 31])
        np.testing.assert_array_equal(
            x["amount"][1, :, :, 0, 2], x["amount"][1, :, :, 14, 2]
        )
        np.testing.assert_array_equal(y["fixed"].sum(1)[:, 0], [23, 32])
        np.testing.assert_array_equal(y["improved"], [False, True])
        self.assertFalse(y["internal"].any() or y["audit"].any())
