import unittest

import numpy as np
import rtm_repair_pairaudit_score as s


class AuditScores(unittest.TestCase):
    def setUp(self):
        self.data = s.io.load(s.src.prev.DEST, s.PINS[7072])
        self.obs = s.io.load(s.src.DEST, s.PINS[7078])
        self.empty = np.zeros((2, 4, 13, 64))

    def test_budget(self):
        rate, live = s.evaluate(self.data, self.obs, self.empty)
        np.testing.assert_allclose(rate[:, :, :, 4], 0.5)
        np.testing.assert_allclose(rate[:, :, 0, 3], 0.625)
        np.testing.assert_allclose(live[:, :, 0], 0.75)
        np.testing.assert_allclose(live[:, :, 4], 0.25)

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
