import unittest

import numpy as np
import rtm_repair_casetransfer_score as s


class Choices(unittest.TestCase):
    def setUp(self):
        self.index = np.array(list(np.ndindex(8, 2, 2, 2)))
        self.gate = np.ones((5, 2, 2, 8), bool)
        self.rate = np.full((5, 5, 5, 2, 9, 64), 0.5)
        self.passed = np.ones(2, bool)

    def read(self):
        return s.compare(self.rate, self.index, self.passed, self.gate)

    def test_mixing(self):
        self.gate[:2, :, 0] = False
        self.rate[:, :, :2, :, 0, :] = 0
        self.rate[:, :, 2:, :, 0, :] = 1
        self.rate[..., 2, :] = 0.9
        out = self.read()
        np.testing.assert_allclose(out["gateDelta"], [[0.2, 0], [0.2, 0]], atol=1e-12)
        self.assertTrue(out["gateAccepted"][:, 0].all())
        self.assertFalse(out["gateAccepted"][:, 1].any())

    def test_not_a_control(self):
        self.rate[..., 0, :] = 0.55
        self.rate[..., 8, :] = 0.99
        self.assertTrue(self.read()["unique"])
        self.rate[..., 7, :] = 0.6
        self.assertFalse(self.read()["unique"])
        self.assertTrue(self.read()["useful"])

    def test_ticket_group(self):
        self.rate[..., 0, :] = 1
        self.gate[:, :, :, 5] = False
        a = self.read()["adaptive"]
        np.testing.assert_allclose(a[..., 0, 40:48], 0.5)
        np.testing.assert_allclose(a[..., 0, 48:], 1)

    def test_reject_lack_of_restoration(self):
        self.rate[..., 0, :] = 1
        self.passed[1] = False
        self.assertFalse(self.read()["useful"])
        self.assertFalse(self.read()["unique"])
