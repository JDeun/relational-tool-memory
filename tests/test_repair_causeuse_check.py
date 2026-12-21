"""Independent finite-event checks for two noisy historical inspections."""

import itertools
import unittest

import numpy as np
from rtm_repair_causeuse_check import reconstruct

_SIGNS = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def _enumerate(q, w, v, b, t, c):
    """Sum over all possible initial worlds and both error events."""
    truth = _SIGNS[w]
    first = truth[v] * (-1) ** b
    second = truth[1 - v] * (-1) ** t
    prior = (7 * q, q, 1 - q, 1 - q)
    mass = np.zeros(4)
    for i, h in enumerate(_SIGNS):
        for e, other in itertools.product(range(2), repeat=2):
            if h[v] * (-1) ** e != first:
                continue
            if c is not None and h[1 - v] * (-1) ** other != second:
                continue
            shared = c if c is not None else 0
            chance = shared * (e == other) + (1 - shared) * (0.8, 0.2)[other]
            mass[i] += prior[i] * (0.8, 0.2)[e] * chance
    posterior = np.average(np.array(_SIGNS) > 0, axis=0, weights=mass)
    corrected = tuple(
        truth[i] * (1 if p >= 0.5 - 1e-12 else -1) for i, p in enumerate(posterior)
    )
    return _SIGNS.index(corrected)


class CauseUseCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7164)
        s = np.resize([1, -1, 0], 16)
        vectors = np.zeros((16, 4, 4))
        vectors[:, 0] = np.column_stack((np.ones(16), s, -np.ones(16), -s))
        self.data = {"gram": vectors[..., :, None] * vectors[..., None, :]}
        self.alpha = np.zeros(12)
        self.alpha[0] = np.log(4)
        self.estimate = np.array([np.linspace(0, 1, 17), np.linspace(1, 0, 17)])
        choice = rng.integers(-1, 2, (2, 55, 128), dtype=np.int8)
        self.fixed = {
            "readers": rng.normal(size=(6, 12, 128)),
            "damaged": rng.integers(-1, 2, (2, 6, 5, 128), dtype=np.int8),
            "extra": rng.integers(-1, 2, (2, 2, 128), dtype=np.int8),
            "signal": rng.normal(size=(8, 128)),
            "choice": choice,
            "values": choice.astype(float),
            "residual": rng.integers(-1, 2, (2, 8, 128), dtype=np.int8),
            "late": rng.integers(-1, 2, (2, 8, 128), dtype=np.int8),
        }

    def test_state_by_full_event_enumeration(self):
        q, state, _ = reconstruct(self.data, self.fixed, self.alpha, self.estimate)
        p = np.resize([0.8, 0.2, 0.5], 16)
        np.testing.assert_allclose(q, [p, p, 1 - p, 1 - p], atol=1e-14, rtol=0)
        self.assertEqual(state.shape, (17, 4, 2, 2, 2, 7, 16))
        for k, w, v, b, t, slot in np.ndindex(17, 4, 2, 2, 2, 3):
            expected = [w]
            for c in (None, 0, 0.5, 1, *self.estimate[:, k]):
                expected.append(_enumerate(q[w, slot], w, v, b, t, c))
            self.assertEqual(state[k, w, v, b, t, :, slot].tolist(), expected)
        np.testing.assert_array_equal(state[..., 3:], state[..., :-3])

    def test_reader_channels(self):
        q, state, bank = reconstruct(self.data, self.fixed, self.alpha, self.estimate)
        self.assertEqual(bank.shape, (2, 4, 25, 128))
        self.assertEqual(bank.dtype, np.int8)
        np.testing.assert_array_equal(bank[:, :, 0], self.fixed["damaged"][:, :4, 0])
        for i in range(2):
            np.testing.assert_array_equal(
                bank[i, :, 1:13], np.sign(self.fixed["readers"][:4])
            )
            np.testing.assert_array_equal(
                bank[i, :, 18], np.sign(self.fixed["signal"][:4])
            )
        for channel, key in enumerate(("residual", "late"), 23):
            np.testing.assert_array_equal(bank[:, :, channel], self.fixed[key][:, :4])
        self.fixed["late"] *= -1
        self.fixed["readers"] *= -1
        other, repeated, _ = reconstruct(
            self.data, self.fixed, self.alpha, self.estimate
        )
        np.testing.assert_array_equal(q, other)
        np.testing.assert_array_equal(state, repeated)

    def test_saturation_and_perfectly_shared_errors(self):
        _, reference, _ = reconstruct(self.data, self.fixed, self.alpha, self.estimate)
        self.alpha[0] = 10000
        q, state, _ = reconstruct(self.data, self.fixed, self.alpha, self.estimate)
        np.testing.assert_array_equal(q[0, :3], [1, 0, 0.5])
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.isin(state, np.arange(4)).all())
        np.testing.assert_array_equal(state[..., 4, :], reference[..., 4, :])
        np.testing.assert_array_equal(state[0, ..., 6, :], reference[0, ..., 4, :])

    def test_marginal_ties_keep_the_sign(self):
        # A failed first inspection gives tested marginal (1+6q)/(5+6q).
        for p, kept in ((0.5, 0), (0.5 - 5e-13, 0), (0.5 - 2e-12, 2)):
            q = (4 * p / (1 - p) - 1) / 6
            self.alpha[0] = np.log(q / (1 - q))
            _, state, _ = reconstruct(self.data, self.fixed, self.alpha, self.estimate)
            np.testing.assert_array_equal(state[:, 0, 0, 1, :, 1, 0], kept)

    def test_invalid_inputs(self):
        for estimate in (
            self.estimate.T,
            self.estimate + 0.1,
            np.full((2, 17), np.nan),
        ):
            with self.assertRaises(ValueError):
                reconstruct(self.data, self.fixed, self.alpha, estimate)
        with self.assertRaises(ValueError):
            reconstruct(self.data, self.fixed, np.zeros(11), self.estimate)
        self.fixed["late"][0, 1, 3] = -2
        with self.assertRaises(ValueError):
            reconstruct(self.data, self.fixed, self.alpha, self.estimate)
