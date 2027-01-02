import unittest

import numpy as np
import rtm_repair_memofrozen_score as s
import rtm_repair_memofrozen_verify as verify
from test_repair_memofrozen_policy import panel


class TransferTest(unittest.TestCase):
    def test_counts(self):
        d, r = panel()
        z = s.p.policy(d, r)
        y = s.evaluate(z)
        for k, v in verify.recount(z).items():
            np.testing.assert_allclose(v, y[k], atol=1e-12)
        z["votes"][0, 1, ...] = 2
        with self.assertRaises(ValueError):
            s.evaluate(z)

    def test_no_use(self):
        d, r = panel()
        d["slope"][:] = 0
        y = s.evaluate(s.p.policy(d, r))
        self.assertFalse(y["passed"].any())
        np.testing.assert_array_equal(y["adjusted"], 1)
        np.testing.assert_array_equal(y["allReaders"], 0.75)

    def test_perfect(self):
        d, r = panel()
        z = s.p.policy(d, r)
        for k in ("use", "follow", "prob"):
            z[k][...] = np.eye(2, dtype=bool)
        z["paths"][...] = 0
        z["paths"][..., 0] = [1, -1]
        z["votes"] = np.where(
            z["use"][..., None, None, None],
            z["paths"],
            np.array([1, -1])[:, None, None],
        )
        y = s.evaluate(z)
        self.assertTrue(y["passed"].all())
        np.testing.assert_array_equal(y["gains"], 0.25)
        np.testing.assert_array_equal(y["p"], 2 / 65536.0)
