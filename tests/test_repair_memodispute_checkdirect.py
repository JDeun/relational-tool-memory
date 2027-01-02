"""Synthetic response branches with known orthogonal training profiles."""

import unittest

import numpy as np
from rtm_repair_memodispute_checkdirect import checkdirect

_POSITIVE = np.array(
    [
        [-1, -1, -1, -1, 1, 1, 1, 1],
        [-1, -1, 1, 1, -1, -1, 1, 1],
        [-1, 1, -1, 1, -1, 1, -1, 1],
        [1, -1, -1, 1, 1, -1, -1, 1],
    ]
)
_SIGNS = np.stack((_POSITIVE, -_POSITIVE), axis=1).reshape(8, 8)


def _examples():
    rng = np.random.default_rng(23)
    state = np.stack([rng.permutation(8) for _ in range(256)])
    bits = rng.integers(2, size=(256, 8, 5))
    bits[..., 1] = bits[..., 0] ^ (state // 2 % 2)
    bits[..., 3] = bits[..., 2] ^ (state % 2)
    bits[..., 4] = state // 4
    choice = np.arange(128) % 8
    train = (_SIGNS[choice[:, None], state[:128]] + 1) // 2
    emb = np.vstack((np.eye(128), np.roll(np.eye(128), -5, axis=0)))
    emb *= rng.uniform(0.01, 100, size=(256, 1))
    coeff = np.empty((128, 3, 4))
    coeff[:, 0] = 99  # The prior must never be used in a response branch.
    coeff[:, 1] = -_POSITIVE[:, choice].T / 4
    coeff[:, 2] = -coeff[:, 1]
    margins = np.stack(
        [_SIGNS[(choice[:, None] + j) % 8, state[128:]] for j in range(11)], axis=-1
    ).astype(float)
    return state[128:], (emb, bits, train, choice, coeff, margins)


class CheckDirectTest(unittest.TestCase):
    def test_all_columns_and_original_state_order(self):
        states, args = _examples()
        out = checkdirect(*args)
        self.assertEqual(out.shape, (128, 2, 8, 24))
        self.assertEqual(out.dtype, np.float64)
        for i, order in enumerate(states):
            for a in (0, 1):
                sign = 2 * a - 1
                ok = np.flatnonzero(_SIGNS[:, i % 8] == sign)
                profiles = _SIGNS[ok][:, order]
                nearest = (i + 5) % 8
                peer = nearest if nearest in ok else ok[0]
                expected = [profiles.mean(axis=0), _SIGNS[peer, order]]
                for j in range(11):
                    # Orthogonality makes the exact scores either +1, -1 or 0.
                    rule = (i + j) % 8
                    scores = (ok == rule).astype(int) - (ok == (rule ^ 1)).astype(int)
                    expected.append(profiles[scores.argmax()])
                    expected.append(
                        np.average(profiles, axis=0, weights=np.exp(8 * scores))
                    )
                np.testing.assert_allclose(
                    out[i, a], np.array(expected).T, atol=1e-14, rtol=0
                )
                np.testing.assert_allclose(out[i, a, order == i % 8], sign)

    def test_nearest_tie_is_by_train_row_and_projection_tie_by_rule(self):
        states, args = _examples()
        emb, bits, train, _, coeff, margins = args
        emb.fill(0)
        train[0] = bits[0, :, 2] ^ bits[0, :, 3]  # Partner changed, rule 4.
        coeff[0, 1] = [1e-12, 0, 0, 0]
        margins[0, :, 0] = 5e-13 * _SIGNS[2, states[0]]
        margins[0, :, 1] = 2e-12 * _SIGNS[2, states[0]]
        out = checkdirect(*args)[0, 0]
        np.testing.assert_array_equal(out[:, 0], 0)
        np.testing.assert_array_equal(out[:, 1], _SIGNS[4, states[0]])
        np.testing.assert_array_equal(out[:, 2], _SIGNS[0, states[0]])
        np.testing.assert_array_equal(out[:, 4], _SIGNS[2, states[0]])

    def test_reject_bad_inputs(self):
        for k, value in ((0, np.nan), (1, 0), (2, 2), (3, 8), (4, np.inf), (5, np.nan)):
            with self.subTest(index=k):
                _, args = _examples()
                args[k][0] = value
                with self.assertRaises(ValueError):
                    checkdirect(*args)
