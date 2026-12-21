import unittest

import numpy as np
import rtm_repair_transferpanel_policy as study


class SignedTransfer(unittest.TestCase):
    def setUp(self):
        d, u, z = study.base.read.layer.rows(64).T
        self.raw = {}
        for name in ("split", "shared", "signal", "blank", "status", "route"):
            stride = {"blank": 8, "route": 8, "status": 4}.get(name, 1)
            self.raw[name + "Logits"] = np.column_stack([d, -d])[::stride]
            self.raw[name + "Plane"] = np.column_stack([u, u * z])[::stride]
        self.route = np.full((64, 2), "A. first\nB. second\nRequest: first")

    def apply(self, weights):
        return study.predict(
            self.raw, self.route, np.array([-1, -0.5, 0, 0.5, 1]), weights
        )

    def test_identity(self):
        for arr in self.apply(np.eye(2)):
            np.testing.assert_array_equal(arr[1], arr[15])

    def test_recover_coordinates(self):
        transform = np.array([[0.0, 3.0], [-2.0, 0.0]])
        self.raw["sharedPlane"] = self.raw["sharedPlane"] @ transform + np.array(
            [70, 200]
        )
        choice, role, bits = self.apply(np.linalg.inv(transform))
        np.testing.assert_array_equal(role[1], role[15])
        self.assertTrue((bits[1] != bits[15]).any())
        np.testing.assert_array_equal(bits[8], bits[15])
        np.testing.assert_array_equal(choice[8], choice[15])

    def test_bad_weights(self):
        for w in (np.eye(3), np.full((2, 2), np.inf)):
            with self.assertRaises(ValueError):
                self.apply(w)
