"""Small independent examples for the paired calibration experiment."""

import unittest

import rtm_repair_memodaydory_bromine as b
import torch


class PairTests(unittest.TestCase):
    def test_layout_and_local_rng(self):
        state = torch.random.get_rng_state()
        batch = b.generate(507, 13, 3, 2)
        obs, truth, world = batch
        self.assertEqual(obs.shape, (13, 17))
        self.assertEqual(truth.shape, (13, 4))
        self.assertEqual(world.shape, (13, 2))
        self.assertTrue(torch.equal(truth[:, 0] * truth[:, 1], truth[:, 2]))
        for first, second in zip(batch, b.generate(507, 13, 3, 2), strict=True):
            self.assertEqual(first.dtype, torch.float64)
            self.assertTrue(torch.equal(first, second))
            self.assertTrue((first.abs() == 1).all())
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))

    def test_past_separate_sources(self):
        # No N; a positive P changes prior odds 3 to 9 and C gives D odds 5.
        h, d, k = b.past(
            torch.empty((1, 0), dtype=b.DT),
            torch.ones((1, 1), dtype=b.DT),
            torch.ones((1, 1), dtype=b.DT),
        )
        self.assertAlmostEqual(float(h), 4 / 5)
        self.assertAlmostEqual(float(d), 2 / 3)
        self.assertAlmostEqual(float(k), 8 / 15)

    def test_one_calibration_pair(self):
        # Under the uniform sign prior the posterior sign mean equals the rate.
        total = torch.tensor([1, -1, 0], dtype=b.DT)
        torch.testing.assert_close(b.calibrated(total, b.P_RATE), total * 8 / 75)
        torch.testing.assert_close(b.calibrated(total, b.C_RATE), total * 128 / 675)

    def test_matched_and_shift(self):
        z = torch.tensor([[1, 1, -1], [-1, 1, 1]], dtype=b.DT)
        r = torch.tensor([[-1, 1, 1], [1, 1, -1]], dtype=b.DT)
        self.assertTrue(torch.equal(b.paired(z, r), z * r))
        self.assertTrue(torch.equal(b.paired(z, r, True), z * r[:, [1, 2, 0]]))

    def test_feature_layout(self):
        obs = torch.ones((1, 10), dtype=b.DT)
        expected = torch.tensor(
            [
                [
                    3 / 5,
                    9 / 16 * 8 / 15,
                    9 / 16 * 2 / 3,
                    3 / 5 * 4 / 5,
                    3 / 5 * 2 / 3,
                    4 / 5,
                    3 / 4,
                ]
            ],
            dtype=b.DT,
        )
        torch.testing.assert_close(b.features(obs, 0, 1, "trust"), expected)

    def test_controls(self):
        obs, _, _ = b.generate(873, 9, 2, 3)
        x = b.features(obs, 2, 3)
        self.assertEqual(x.shape, (9, 7))
        torch.testing.assert_close(
            b.features(obs, 2, 3, "reverse"),
            x * x.new_tensor([1, 1, -1, -1, -1, -1, 1]),
        )
        torch.testing.assert_close(
            b.features(obs, 2, 3, "ignore"), x * x.new_tensor([1, 0, 0, 0, 0, 0, 1])
        )
        with self.assertRaises(ValueError):
            b.features(obs, 2, 3, "missing")
