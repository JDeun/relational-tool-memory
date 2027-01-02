"""R8132 synthetic cohort and correction tests."""

import unittest

import numpy as np
from rtm_repair_memoorigin_metrics import metrics


def fixture():
    shared = np.arange(1024) % 2
    truth = np.tile(np.arange(8) % 4, (1024, 1))
    bit = ((truth[..., None] & [2, 1]) != 0).astype(int)
    pre = np.repeat(truth[..., None], 6, axis=-1)
    choice = np.broadcast_to(np.arange(6) % 2, pre.shape).copy()
    h = {
        "pre": pre,
        "paths": pre.copy(),
        "choice": choice,
        "obs": bit,
        "review": np.take_along_axis(bit, choice, axis=-1),
        "belief": np.full(pre.shape, 0.5),
        "common": np.full(1024, 0.5),
    }
    loss = np.full((1024, 6), 0.4)
    loss[:, 0] = 0.25
    loss[:512, 1] = loss[512:, 2] = 0.25
    loss[512:, 1] = loss[:512, 2] = 0.35
    return truth, shared, h, loss


def _score(truth, shared, h, loss):
    mass = np.exp(-loss)[:, None, :, None]
    correct = truth[..., None, None] == np.arange(4)
    h["posterior"] = np.where(correct, mass, (1 - mass) / 3)
    return metrics(truth, shared, h)


class OriginTest(unittest.TestCase):
    def test_natural_log_and_pair_reselection(self):
        z = _score(*fixture())
        np.testing.assert_array_equal(z["n"], [4096, 4096, 8192])
        np.testing.assert_allclose(z["nll"][:, 0], 0.25)
        np.testing.assert_allclose(z["delta"], 0.05)
        np.testing.assert_allclose(z["byPair"][:16, 1], 0.25)
        np.testing.assert_allclose(z["byPair"][16:, 1], 0.35)
        draw = np.random.default_rng(813102).integers(32, size=(4096, 32))
        left = (draw < 16).mean(1)
        interval = np.percentile(0.1 * np.minimum(left, 1 - left), [2.5, 97.5])
        np.testing.assert_allclose(z["interval"], interval)
        self.assertTrue(z["improved"])

    def test_conditional_harm_and_pooled_threshold(self):
        truth, shared, h, loss = fixture()
        loss[shared == 0, 0] = 0.32
        loss[shared == 1, 0] = 0.20
        z = _score(truth, shared, h, loss)
        np.testing.assert_allclose(z["delta"], [-0.02, 0.10, 0.04])
        self.assertGreater(z["interval"][0], 0)
        self.assertFalse(z["improved"])
        loss[:, 1:3] = 0.30
        loss[:, 0] = 0.296
        z = _score(truth, shared, h, loss)
        self.assertGreater(z["interval"][0], 0)
        self.assertFalse(z["improved"])

    def test_joint_recovery_and_service_specific_rejections(self):
        truth, shared, h, loss = fixture()
        h["obs"][0, 0, 0] ^= 1
        h["pre"][0, 1, 0] ^= 1
        h["paths"][1, 2, 0] ^= 1
        z = _score(truth, shared, h, loss)
        np.testing.assert_array_equal(z["rejections"][0, 0], [[1, 1], [1, 0]])
        np.testing.assert_array_equal(z["rejections"][1, 0], 0)
        np.testing.assert_array_equal(z["correction"][0, 0], [4095, 4096, 1, 0])
        np.testing.assert_array_equal(z["correction"][1, 0], [4096, 4095, 0, 1])
        np.testing.assert_array_equal(z["accuracy"][2, 0], [8191 / 8192, 8191 / 8192])

    def test_group_weights_and_invalid_review(self):
        truth, shared, h, loss = fixture()
        shared[:] = 0
        shared[:256] = 1
        loss[shared == 1, 0] = 0.37
        z = _score(truth, shared, h, loss)
        np.testing.assert_allclose(z["nll"][:, 0], [0.25, 0.37, 0.28])
        h["review"][1, 2, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "Review"):
            _score(truth, shared, h, loss)

    def test_large_uncertainty(self):
        truth, shared, h, loss = fixture()
        loss[:, 0] = 0.29
        z = _score(truth, shared, h, loss)
        self.assertGreater(z["delta"][2], 0.005)
        self.assertLess(z["interval"][0], 0)
        self.assertFalse(z["improved"])
