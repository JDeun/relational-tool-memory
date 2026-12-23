import unittest

import numpy as np
from rtm_repair_memodayservice_policy import check, reference


class ServicePolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = reference(
            {"seeds": np.array([101, 102]), "corrupt": np.zeros((16, 3), dtype=bool)}
        )
        cls.order = np.tile(np.arange(4), (16, 1))

    def sample(self):
        raw = {k: np.stack([v] * 4) for k, v in self.ref.items()}
        raw["order"] = self.order
        for k in ("pred", "early", "tokens"):
            raw[k] = np.ones((4, 16, 32), dtype=np.int64)
        for k in ("resident", "peakExtra", "firstMs", "observeMs", "routeMs"):
            raw[k] = np.ones((4, 16), dtype=np.int64)
        raw["resident"][2] = 0
        raw["firstMs"] *= 3
        return raw

    def test_trace(self):
        raw = self.sample()
        self.assertEqual(check(raw, self.order, self.ref)["choice"].shape, (4, 16, 8))
        raw["pred"][3, 1, 0] = 0
        with self.assertRaises(AssertionError):
            check(raw, self.order, self.ref)

    def test_reject_different_queries(self):
        raw = self.sample()
        raw["actions"][0, 0, 0] += 1
        with self.assertRaises(AssertionError):
            check(raw, self.order, self.ref)

    def test_reject_omitted_routing(self):
        raw = self.sample()
        raw["routeMs"][2, 0] = 4
        with self.assertRaises(ValueError):
            check(raw, self.order, self.ref)
