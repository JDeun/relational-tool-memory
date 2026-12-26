import unittest

import numpy as np
import rtm_repair_streamcheck_score as s


class AuditScores(unittest.TestCase):
    def setUp(self):
        self.data = s.io.load(s.src.prev.DEST, s.PINS[7081])
        self.obs = s.io.load(s.src.DEST, s.PINS[7087])
        self.empty = np.zeros((2, 4, 15, 256))

    def test_budget(self):
        rate, live = s.evaluate(self.data, self.obs, self.empty)
        np.testing.assert_allclose(rate[:, :, :, 4], 0.5)
        np.testing.assert_allclose(rate[:, :, 0, 3][..., self.obs["position"] < 2], 1)
        np.testing.assert_allclose(
            rate[:, :, 0, 3][..., self.obs["position"] >= 2], 0.5
        )
        out = s.compare(
            rate, live, self.data["index"], self.obs["position"], np.ones(2, bool)
        )
        for z, n in enumerate(s.src.LENGTHS):
            for m in (3, 5):
                np.testing.assert_allclose(out["mean"][z, :, :, 0, m], 0.5 + 1 / n)
                np.testing.assert_allclose(out["mean"][z, :, :, 4, m], 0.5 - 1 / n)
            np.testing.assert_allclose(out["byLength"][z, :, 0], -1 / n)
        self.assertFalse(out["accepted"].any())

    def test_common_flip(self):
        choice = self.empty.copy()
        choice[:, 0, 8] = 1 - 2 * self.data["index"][:, 2]
        choice[:, 1, 8] = -choice[:, 0, 8]
        rate, _ = s.evaluate(self.data, self.obs, choice)
        np.testing.assert_allclose(rate[0, :, 0, 0, :, 8], 1)
        np.testing.assert_allclose(rate[0, :, 4, 0, :, 8], 0, atol=1e-12)
        korean = self.data["index"][:, 1] == 1
        np.testing.assert_allclose(rate[1, :, :, 0, :, 8][..., korean], 0.5)

    def test_masses(self):
        (d, _a, e, k, i, j, _), w = s.draws()
        np.testing.assert_allclose(w[0, ..., e != k], 0)
        np.testing.assert_allclose(
            w[1][:, :, (d != i) & (d != j)].sum(-1),
            np.broadcast_to(s.CORRUPTION**2, (5, 5)),
        )
