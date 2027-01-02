"""R8113. Compare against enumerated hidden state histories on synthetic records."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodriftreview_filter import choose, revise
from test_repair_memodriftprobe_filter import transition


def fixture():
    # Cross all initial states, noisy transcripts and high-error positions.
    initial, transcript, high, repeat = np.indices((4, 16, 4, 4)).reshape(4, -1)
    obs = (transcript[:, None] >> np.arange(4)) & 1
    error = np.where(high[:, None] == np.arange(4), 7 / 16, 1 / 16)
    actual = obs ^ ((repeat[:, None] + np.arange(4)) % 2)
    return initial, obs, error, actual


def enumerate_states(initial, obs, error):
    histories = np.array(list(product(range(4), repeat=4)))
    bits = ((histories & np.array([2, 1, 2, 1])) != 0).astype(int)
    # Sum over causes for each possible four-state trajectory independently.
    matrix = transition().reshape(4, 4, 4, 4)
    prior = np.empty((4, len(histories)))
    for start in range(4):
        prev = start
        mass = np.full((len(histories), 4), 0.25)
        for state in histories.T:
            mass = np.einsum("ij,ijk->ik", mass, matrix[prev, :, state, :])
            prev = state
        prior[start] = mass.sum(1)
    np.testing.assert_allclose(prior.sum(1), 1.0)
    likelihood = np.where(
        bits[None] == obs[:, None], 1 - error[:, None], error[:, None]
    ).prod(2)
    mass = prior[initial] * likelihood
    mass /= mass.sum(1, keepdims=True)
    joint = np.empty((len(initial), 4, 2, 4))
    for t, bit, state in np.ndindex(4, 2, 4):
        keep = (bits[:, t] == bit) & (histories[:, -1] == state)
        joint[:, t, bit, state] = mass[:, keep].sum(1)
    return joint


class TestReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial, cls.obs, cls.error, cls.actual = fixture()
        cls.inputs = (cls.initial, cls.obs, cls.error)
        cls.expected = enumerate_states(*cls.inputs)
        cls.out = choose(*cls.inputs)

    def test_full_joint_and_selection(self):
        x = self.out
        belief = self.expected[:, 0].sum(1)
        np.testing.assert_allclose(x["joint"], self.expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose(x["belief"], belief, rtol=0, atol=1e-14)
        prob = self.expected.sum(3)
        conditional = self.expected / prob[..., None]
        value = (prob * conditional.max(3)).sum(2)
        np.testing.assert_allclose(x["value"], value, rtol=0, atol=1e-14)
        self.assertTrue((value + 1e-12 >= belief.max(1, keepdims=True)).all())
        best = np.where(
            value >= value.max(1, keepdims=True) - 1e-12, np.arange(4), -1
        ).max(1)
        np.testing.assert_array_equal(x["pick"][:, 0], best)
        np.testing.assert_array_equal(x["pick"][:, 1], 3)
        np.testing.assert_array_equal(x["pick"][:, 2], self.error.argmax(1))
        np.testing.assert_array_equal(
            x["pick"][:, 3], np.random.default_rng(811302).integers(4, size=1024)
        )

    def test_correct_record_and_replay(self):
        original = tuple(x.copy() for x in self.inputs)
        for pick in (self.out["pick"], np.broadcast_to(np.arange(4), (1024, 4))):
            exact = np.take_along_axis(self.actual, pick, axis=1)
            states = revise(*self.inputs, pick, exact)
            # Conditioning the joint on the selected event must give the
            # same decision as rewriting the event with zero error.
            joint = self.expected[np.arange(1024)[:, None], pick, exact]
            full = np.concatenate((self.expected[:, :1].sum(2), joint), axis=1)
            full /= full.sum(2, keepdims=True)
            expected = np.where(
                full >= full.max(2, keepdims=True) - 1e-12, np.arange(4), 4
            ).min(2)
            np.testing.assert_array_equal(states, expected)
            self.assertEqual(states.dtype, np.int64)
        for before, after in zip(original, self.inputs, strict=True):
            np.testing.assert_array_equal(before, after)

    def test_each_correction_is_isolated(self):
        pick = self.out["pick"]
        exact = np.take_along_axis(self.actual, pick, axis=1)
        base = revise(*self.inputs, pick, exact)
        for arm in range(4):
            changed = exact.copy()
            changed[:, arm] ^= 1
            updates = revise(*self.inputs, pick, changed) != base
            self.assertTrue(updates[:, arm + 1].any())
            self.assertFalse(np.delete(updates, arm + 1, axis=1).any())

    def test_invalid_records(self):
        for pos in range(5):
            args = [v.copy() for v in (*self.inputs, self.out["pick"], self.actual)]
            args[pos].flat[0] = 8
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                revise(*args)
