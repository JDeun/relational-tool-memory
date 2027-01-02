"""Synthetic current and future distributions with correlated service changes."""

import unittest

import numpy as np
from rtm_repair_memofollowuse_replay import replay


def fixture():
    n = 8192
    prob = np.tile([0.35, 0.15, 0.15, 0.35], (n, 1))
    posterior = np.zeros((n, 6, 8))
    posterior[..., 5] = 1
    posterior[:, 2, [3, 5]] = 0.5
    posterior[:, 3, [4, 5]] = 0.5
    probe = np.tile([2, 3, 4], (n, 6, 1))
    probe[..., 2] = [0, 1, 4, 5, 6, 4]
    answer = np.tile([1, 0, 1], (n, 6, 1))
    answer[..., 2] = [1, 0, 1, 1, 0, 1]
    h = {
        "prob": prob,
        "posterior": posterior,
        "probe": probe,
        "answer": answer,
        "current": np.tile([3, 0, 0, 0, 0, 0], (n, 1)),
        "future": np.tile([1, 2, 3], (n, 6, 1)),
    }
    h["future"][:, 2, 1] = 1
    h["future"][:, 3, 2] = 0
    nxt = np.arange(n) % 3 + 1
    index = np.stack([p for p in _permutations()]).ravel()
    joint = np.empty((n, 2, 6, 4))
    joint[:, 0] = prob[:, None]
    joint[:, 0, 0] = [0, 0, 0.3, 0.7]
    joint[:, 0, 1] = [0.7, 0, 0.3, 0]
    joint[:, 0, 3] = [0.525, 0.15, 0.15, 0.175]
    joint[:, 1] = np.eye(4)[nxt, None]
    joint[nxt != 3, 1, 2] = [0, 0.5, 0.5, 0]
    joint[nxt == 3, 1, 3] = [0.5, 0, 0, 0.5]
    a = joint[..., 2] + joint[..., 3]
    b = joint[..., 1] + joint[..., 3]
    independent = np.stack(
        ((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), axis=-1
    )
    mass = np.stack((np.eye(4)[joint.argmax(-1)], independent, joint), axis=3)

    rng = np.random.default_rng(77)
    code = np.stack([rng.permutation(8) for _ in range(128)])
    old = rng.integers(2, size=(128, 2))
    main, partner, quantity = code // 2 % 2, code % 2, code // 4
    bits = np.empty((128, 8, 5), dtype=int)
    bits[..., [0, 2]] = old[:, None]
    bits[..., 1] = old[:, :1] ^ main
    bits[..., 3] = old[:, 1:] ^ partner
    bits[..., 4] = quantity
    actions = np.zeros((2, 128, 8, 20), dtype=int)
    actions[0, ..., 0] = quantity
    actions[1, ..., 0] = 1 - quantity
    actions[..., 1] = main
    actions[..., 2] = partner
    actions[..., 3] = main == partner
    actions[..., 4] = (main + partner) == 0
    actions[..., 19] = np.arange(128)[:, None] % 2
    expected = np.zeros((2, n, 2, 2, 6, 3, 20), dtype=bool)
    expected[0, :, :, 1, :, :, 0] = True
    expected[1, :, :, 0, :, :, 0] = True
    for decoder, states in ((1, [2, 3]), (2, [1, 3]), (3, [0, 3]), (4, [0])):
        high = mass[..., states].sum(-1) > 0.5 + 1e-12
        expected[..., decoder] = high[None, :, :, None]
    expected[..., 19] = (index % 2)[None, :, None, None, None, None]
    y = {"index": index, "nextState": nxt.copy(), "mass": mass, "answers": expected}
    return h, bits, actions, nxt, y


def _permutations():
    rng = np.random.default_rng(817901)
    for _ in range(64):
        yield rng.permutation(128)


class FollowUseReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = fixture()

    def test_dependence_ties_and_shuffled_bits(self):
        h, bits, actions, nxt, y = self.args
        replayed = replay(h, bits, actions, nxt, y)
        self.assertFalse(np.shares_memory(replayed, y["answers"]))
        np.testing.assert_array_equal(replayed, y["answers"])
        # Both marginal probabilities are 1/2 but the two changes agree
        # with probability .7. The independent tie is resolved to false.
        np.testing.assert_array_equal(
            replayed[0, 0, 0, 0, 5, :, 3], [True, False, True]
        )
        np.testing.assert_array_equal(
            replayed[0, 0, 1, 0, 2, :, 2], [True, False, False]
        )

    def test_reject_corrupt_assignment_probabilities_and_answers(self):
        h, bits, actions, nxt, y = self.args
        for name in ("index", "nextState", "mass", "answers"):
            changed = y[name].copy()
            if name == "mass":
                changed[0, 0, 0, 0] = [1, 0, 0, 0]
            elif name == "nextState":
                changed[0] = 2
            else:
                changed.flat[0] ^= 1
            with self.subTest(field=name), self.assertRaisesRegex(AssertionError, name):
                replay(h, bits, actions, nxt, {**y, name: changed})

    def test_reject_wrong_projection_and_incomplete_states(self):
        h, bits, actions, nxt, y = self.args
        changed = h["future"].copy()
        changed[0, 2, 1] = 2
        with self.assertRaisesRegex(AssertionError, "future"):
            replay({**h, "future": changed}, bits, actions, nxt, y)
        bad = bits.copy()
        bad[0, 0] = bad[0, 1]
        with self.assertRaisesRegex(ValueError, "state"):
            replay(h, bad, actions, nxt, y)
        with self.assertRaisesRegex(ValueError, "actions"):
            replay(h, bits, actions[:, :, :, :19], nxt, y)
