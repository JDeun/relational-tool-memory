import unittest

import numpy as np
import rtm_repair_anchorkey_score as scoring


class KeyScores(unittest.TestCase):
    def test_perfect_and_opposite(self):
        side = np.arange(64) % 2
        correct = np.where(side == np.arange(2)[:, None], 1, -1)
        panel = (2, 6, 3, 2, 2, 2, 64, 2)
        r = np.broadcast_to(correct[:, None, None, :, None], panel).copy()
        r[:, 1] *= -1
        u = np.array([-1, 1])[:, None, None]
        b = np.stack(
            [
                np.broadcast_to(u, (2, 64, 2)),
                np.broadcast_to(u * np.array([-1, 1]), (2, 64, 2)),
            ],
            -1,
        )
        bits = np.broadcast_to(b, (*panel, 2)).copy()
        bits[:, 1, ..., 1] *= -1
        bits[:, 2, ..., 0] = 0
        choice = np.broadcast_to(u, panel)
        signs = np.ones((8, 2, 2, 2))
        signs[:, 0, 1, 1] = signs[:, 1, 0, 1] = -1
        rate, target, bit = scoring.metrics(
            {"role": r, "bits": bits, "choice": choice},
            side,
            signs,
            np.ones((2, 2)),
            np.full((8, 2, 3), 1 / 6),
        )
        np.testing.assert_allclose(rate, 1.0)
        np.testing.assert_allclose(target[:, :, 0], 1.0)
        np.testing.assert_allclose(target[:, :, 1], 0.0)
        np.testing.assert_allclose(bit[:, :, 0], 1.0)
        np.testing.assert_allclose(bit[:, :, 1, :, 1], 0.0)
        np.testing.assert_allclose(bit[:, :, 2, :, 0], 0.0)

    def test_same_internal_role_is_diagnostic(self):
        x = np.full((8, 2, 6, 64), 0.5)
        x[:, :, 0] = x[:, :, 5] = 0.55
        direct = x[:, :, :4].copy()
        direct[:, :, 0] = 0.5
        pair = np.arange(128).reshape(64, 2) % 8
        a = scoring.screen(x, x, direct, pair, np.ones(2, bool))
        np.testing.assert_array_equal(a["unique"], True)
        direct[:, :, 2] = x[:, :, 0]
        a = scoring.screen(x, x, direct, pair, np.ones(2, bool))
        np.testing.assert_array_equal(a["unique"], False)
