import unittest

import numpy as np
import rtm_repair_glass_policy as study


class ReadChannel(unittest.TestCase):
    def test_counterfactual(self):
        d, u, z = study.read.layer.rows(64).T
        raw = {}
        for name in ("split", "shared", "signal", "blank", "status", "route"):
            stride = {"blank": 8, "route": 8, "status": 4}.get(name, 1)
            raw[name + "Logits"] = np.column_stack([d, -d])[::stride]
            raw[name + "Plane"] = np.column_stack([u, u * z])[::stride]
        route = np.full((64, 2), "A. first\nB. second\nRequest: first")
        out, role, bits = study.predict(raw, route, np.array([-1, -0.5, 0, 0.5, 1]))
        self.assertEqual(out.shape, (15, 5, 2, 2, 2, 64, 2))
        for j in [1, 2, 3, 7, 8]:
            np.testing.assert_array_equal(out[j], out[0])
        for j in range(1, 14):
            np.testing.assert_array_equal(bits[j], bits[0])
        np.testing.assert_array_equal(bits[14], bits[0] * [1, -1])
        np.testing.assert_array_equal(role[9], role[0])
        np.testing.assert_array_equal(role[12], 0)
        np.testing.assert_array_equal(out[13], np.repeat(out[:1, 2], 5, axis=0))

    def test_guard(self):
        with self.assertRaises(ValueError):
            study.paired({"blankLogits": np.zeros((1024, 2))}, "blank")
        with self.assertRaises(ValueError):
            study.evidence({"sharedPlane": np.full((1024, 2), np.inf)}, "shared")
