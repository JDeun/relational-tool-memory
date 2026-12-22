"""R8116. Synthetic causal timing and a 32-state matrix reference."""

import unittest

import numpy as np
from rtm_repair_memodrifttrust_filter import infer
from test_repair_memodriftprobe_filter import transition


def fixture():
    rng = np.random.default_rng(5321)
    initial = rng.integers(4, size=(2, 128))
    obs = rng.integers(2, size=(2, 128, 24))
    flags = rng.integers(2, size=obs.shape)
    review = np.full_like(obs, -1)
    review[:, :, ::6] = rng.integers(2, size=(2, 128, 4))
    return initial, obs, flags, review


def first_max(p):
    return np.where(p >= p.max(1, keepdims=True) - 1e-12, np.arange(4), 4).min(1)


class TestDriftTrust(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = fixture()
        cls.x = infer(*cls.inputs)

    def test_initial_marginals_and_forced_choices(self):
        initial, obs, _, _ = self.inputs
        x = self.x
        first = obs[:, :, 0, None] == (np.arange(4) >> 1)
        np.testing.assert_allclose(
            x["posterior"][:, :, 0], np.where(first, 3 / 8, 1 / 8)
        )
        np.testing.assert_allclose(x["belief"][:, :, 0], 0.5)
        np.testing.assert_array_equal(
            x["paths"][:, :, 0, 6], 2 * obs[:, :, 0] + (initial & 1)
        )
        shift = 1 - np.arange(24) % 2
        np.testing.assert_array_equal((x["paths"][..., 5] >> shift) & 1, obs)
        self.assertTrue((x["paths"][..., 0] != x["paths"][..., 5]).any())

    def test_review_only_affects_later_steps(self):
        initial, obs, flag, review = self.inputs
        revised = review.copy()
        revised[:, :, 12] ^= 1
        changed = infer(initial, obs, flag, revised)
        for k in self.x:
            np.testing.assert_array_equal(self.x[k][:, :, :13], changed[k][:, :, :13])
        np.testing.assert_array_equal(self.x["paths"][..., 4], changed["paths"][..., 4])
        np.testing.assert_array_equal(
            self.x["belief"][..., 2], changed["belief"][..., 2]
        )
        np.testing.assert_array_equal(
            changed["paths"][:, :, 13, 6] >> 1, revised[:, :, 12]
        )
        self.assertTrue(
            (changed["belief"][:, :, 13, :2] != self.x["belief"][:, :, 13, :2]).any()
        )

    def test_flip_flag_symmetry_and_group_blindness(self):
        initial, obs, flag, review = self.inputs
        changed = infer(initial[::-1], obs[::-1], 1 - flag[::-1], review[::-1])
        np.testing.assert_allclose(
            changed["belief"][::-1], 1 - self.x["belief"], rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            changed["posterior"][::-1], self.x["posterior"], rtol=0, atol=1e-14
        )
        keep = [0, 1, 3, 4, 5, 6]
        np.testing.assert_array_equal(
            changed["paths"][::-1, ..., keep], self.x["paths"][..., keep]
        )

    def test_dense_matrix_reference(self):
        initial, obs, flags, review = (x[0, :8] for x in self.inputs)
        movement = transition()
        regime, state, _ = np.indices((2, 4, 4)).reshape(3, 32)
        for arm in range(5):
            flip = 1 / 16 if arm in (0, 4) else 0.0
            matrix = np.kron([[1 - flip, flip], [flip, 1 - flip]], movement)
            joint = (state == initial[:, None]) / 8
            for t in range(24):
                joint = joint @ matrix
                source = (state >> (1 - t % 2)) & 1
                report = obs[:, t, None]
                interpreted = flags[:, t, None] ^ (regime if arm != 2 else 0)
                error = 0.25 if arm == 3 else (1 + 6 * interpreted) / 16
                joint *= np.where(source == report, 1 - error, error)
                joint /= joint.sum(1, keepdims=True)
                marginal = joint.reshape(8, 2, 4, 4).sum((1, 3))
                np.testing.assert_array_equal(
                    self.x["paths"][0, :8, t, arm], first_max(marginal)
                )
                if arm == 0:
                    np.testing.assert_allclose(
                        self.x["posterior"][0, :8, t], marginal, rtol=0, atol=1e-14
                    )
                if arm in (0, 1, 4):
                    col = (0, 1, 4).index(arm)
                    np.testing.assert_allclose(
                        self.x["belief"][0, :8, t, col],
                        joint[:, 16:].sum(1),
                        rtol=0,
                        atol=1e-14,
                    )
                if t % 6 == 0 and arm != 4:
                    joint *= source == review[:, t, None]
                    joint /= joint.sum(1, keepdims=True)

    def test_reject_out_of_schedule_or_malformed_records(self):
        for index in range(5):
            args = [x.copy() for x in self.inputs]
            if index < 3:
                args[index].flat[0] = 4
            elif index == 3:
                args[3][:, :, 0] = -1
            else:
                args[3][:, :, 1] = 0
            with self.subTest(index=index), self.assertRaises(ValueError):
                infer(*args)
