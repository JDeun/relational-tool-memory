"""R1072 marginalization, withdrawal and non-anticipation on short paths."""

import unittest

import numpy as np
import rtm_age_compact as study


class AgeCompactTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(107201)
        rows = []
        for i in range(12):
            base = rng.dirichlet(np.ones(16), size=4)
            point = 1 + i % 3
            witness = i % 2
            obs = base * (((np.arange(16) >> point) & 1) == witness)
            rows.append((obs, base, point, witness))
        h = study.age.schedule([1, 2, 3], [1, 2, 3], 3, 12)[3:]
        self.ledger = {0: 1, 2: 1, 4: 0, 5: 1, 6: 1, 7: 1, 9: 0, 11: 1}
        self.args = (
            rng.dirichlet(np.ones(4)),
            rng.dirichlet(np.ones(4)),
            rows,
            self.ledger,
            h,
        )

    def test_exact_and_off(self):
        for r in (0.0, 4 / 49, 0.1249):
            np.testing.assert_allclose(
                study.compact(self.args, r),
                study.reference(self.args, r),
                atol=1e-12,
                rtol=0,
            )
        p = study.compact(self.args, 0.0)
        np.testing.assert_allclose(
            p[0], study.full.single(self.args)[0], rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(p[1], 0.0)

    def test_withdraw_and_restore(self):
        ref = study.compact(self.args)
        for t, reply in list(self.ledger.items()):
            self.ledger[t] = 1 - reply
            q = study.compact(self.args)
            np.testing.assert_array_equal(q[:, :t], ref[:, :t])
            self.ledger[t] = None
            q = study.compact(self.args)
            np.testing.assert_allclose(
                q, study.reference(self.args), rtol=0, atol=1e-12
            )
            np.testing.assert_array_equal(q[:, :t], ref[:, :t])
            self.ledger[t] = reply
            np.testing.assert_array_equal(study.compact(self.args), ref)
