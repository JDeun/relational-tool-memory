import unittest

import numpy as np
import rtm_repair_memowitnesshold_run as r
import test_repair_memogatehold_run as fake
from rtm_repair_memofixedmix_data import flips


class Checks(unittest.TestCase):
    def test_pipeline(self):
        s = fake.GateChecks()
        s.setUp()
        d = dict(
            s.d,
            witness=(np.arange(1024).reshape(64, 2, 2, 2, 2) % 3 - 1).astype(np.int8),
            rows=np.arange(16),
            flip=flips(64),
        )
        raw = r.capture(s.tail, fake.tokenizer, d, s.weights, "cpu")
        self.assertLess(raw["restoreError"].max(), 1e-5)
        self.assertLess(raw["liveError"].max(), 1e-5)
        self.assertEqual(raw["control"].shape, (2, 3, 3, 2, 120, 4))
        self.assertEqual(raw["endpoint"].shape, (2, 3, 1024, 2, 9, 2))
        np.testing.assert_array_equal(
            raw["endpoint"][0, :, :, 0], raw["endpoint"][1, :, :, 0]
        )
