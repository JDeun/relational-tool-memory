import unittest

import numpy as np
import rtm_repair_memolive_data as p


class Export(unittest.TestCase):
    def test_no_cached_inputs(self):
        d = {
            "rows": np.array(list(np.ndindex(32, 2, 2))),
            "runs": np.ones(3),
            "general": np.arange(24),
            "operators": ["secret"],
            "testPhi": np.ones(8),
        }
        r = {"internal_" + k: np.arange(4) for k in p.WEIGHTS}
        z = p.challenge(d, [dict(r, logits=np.zeros(1), hidden=np.ones(3)), r])
        self.assertEqual(len(z), 10)
        for k in ("operators", "logits", "testPhi", "hidden"):
            self.assertNotIn(k, z)
        np.testing.assert_array_equal(z["assigned"][:, 0], np.arange(24))
        with self.assertRaises(ValueError):
            p.challenge(d, [r])
