import unittest

import numpy as np
from rtm_repair_memodayjointcap_score import tabulate
from rtm_repair_memodayjointcap_verify import replay, verify


class JointCertificate(unittest.TestCase):
    def test_every_event(self):
        rng = np.random.default_rng(9609)
        raw = {key: rng.integers(-1, 2, (8, 3, 16, 16)) for key in ("pred", "boost")}
        truth = rng.choice([-1, 1], (7, 2, 32))
        ticks = 4 * rng.integers(3, size=(7, 2, 2, 32))
        labels = rng.integers(2, size=(16, 16, 2))
        args = raw, truth, ticks, labels
        net = replay(*args)
        np.testing.assert_array_equal(net, tabulate(*args))
        self.assertTrue(net[..., 0, 0].any())
        np.testing.assert_array_equal(net[0, ..., 0, :], net[1, ..., 0, :])
        ticks[0, 0, 0, 0] = 3
        with self.assertRaises(ValueError):
            replay(*args)

    def setUp(self):
        self.net = np.zeros((2, 2, 16, 16, 3, 6), np.int64)
        self.net[:, :, :2, :2, 1, :5] = 2048
        self.net[:, :, :2, :2, 2, 5] = 1024
        w = np.zeros((2, 2, 2, 6), np.int64)
        w[..., 0, 1] = 1
        w[..., 1, 0] = 1
        w[..., 1, 5] = 2
        num = np.full((2, 2, 2), 8192, np.int64)
        self.saved = {
            "weights": w,
            "net": self.net.copy(),
            "numerator": num,
            "upper": num / (1024 * w.sum(-1)),
            "excluded": num < 8192 * w.sum(-1),
        }

    @staticmethod
    def result(direct, fixed):
        groups = np.zeros((2, 2, 26, 2), np.int64)
        groups[..., 0] = 8192
        groups[..., 3:8, 0] -= direct
        groups[..., 23, 0] -= fixed
        total = groups.sum(-1)
        return {"groupSum": groups, "gain": (total[..., :1] - total) / 1024}

    def test_both_kinds_and_threshold_equality(self):
        realized = verify(
            self.saved, self.net, self.result(8192, 0), self.result(4096, 2048)
        )
        self.assertEqual(realized.dtype, np.float64)
        self.assertEqual(realized.shape, (2, 2, 2, 2))
        np.testing.assert_array_equal(realized[0, ..., 0], 8)
        np.testing.assert_array_equal(realized[0, ..., 1], 0)
        np.testing.assert_array_equal(realized[1, ..., 0], 4)
        np.testing.assert_array_equal(realized[1, ..., 1], 2)
        self.saved["excluded"][0, 0, 0] = True
        with self.assertRaises(AssertionError):
            verify(self.saved, self.net, self.result(0, 0), self.result(0, 0))

    def test_impossible_joint_result(self):
        with self.assertRaises(ValueError):
            verify(self.saved, self.net, self.result(8192, 1), self.result(0, 0))

    def test_illegal_dual(self):
        for index, value in [(5, 1), (1, -1), (1, 0), (0, 1024)]:
            bad = self.saved["weights"].copy()
            bad[0, 1, 0, index] = value
            with self.assertRaises(ValueError):
                verify(
                    {**self.saved, "weights": bad},
                    self.net,
                    self.result(0, 0),
                    self.result(0, 0),
                )
