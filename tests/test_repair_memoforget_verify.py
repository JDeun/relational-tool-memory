"""R7682. Synthetic event-pair enumerations and chronological state updates."""

import unittest
from functools import reduce

import numpy as np
import rtm_repair_memoforget_verify as v
from test_repair_memopartial_verify import _pair


def _fixture():
    high = [0.9] * 128
    schedule = np.array(
        [
            high,
            [0.9] * 64 + [0.1] * 64,
            [0.9] * 64 + [0.1] * 32 + [0.9] * 32,
            ([0.9] * 16 + [0.1] * 16) * 4,
            [0.5] * 128,
        ]
    )
    outcomes = {p: _pair(p) for p in (0.9, 0.1, 0.5)}
    rates = np.empty((5, 128, 6))
    scores = np.empty((5, 128, 2, 6))

    def choose(p):
        j = len(p) // 2
        return p[j] / 2 + p[j + 1 :].sum()

    for i, sequence in enumerate(schedule):
        history = []
        total = np.ones(1)
        clipped = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
        last = 0.5
        for t, q in enumerate(sequence):
            window = reduce(np.convolve, history[-16:], np.ones(1))
            p, base = outcomes[q]
            r = rates[i, t]
            r[:] = [
                choose(clipped),
                choose(total),
                choose(window),
                last,
                0.5,
                {0.9: 1, 0.5: 0.5, 0.1: 0}[q],
            ]
            scores[i, t] = base[:, 0, None] * r + base[:, 1, None] * (1 - r)
            history.append(p)
            expanded = np.convolve(clipped, p)
            expanded[1] += expanded[0]
            expanded[-2] += expanded[-1]
            clipped = expanded[1:-1]
            total = np.convolve(total, p)
            last = p[2] + p[1] * last
    votes = np.zeros((2, 64, 8, 4, 20), np.int8)
    for c, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for w, (left, right) in enumerate(np.ndindex(2, 2)):
            sign = 1 if (left ^ right ^ lf ^ rf) == 0 else -1
            votes[0, :, c, w, 0] = sign
            votes[1, :, c, w, 0] = -sign
            votes[:, :32, c, w, 19] = sign
    parity = scores[:, :, 1]
    response = np.full((5, 6, 2, 20), 0.5)
    response[:, :, 0, 0] = parity.mean(1)
    response[:, :, 1, 0] = 1 - parity.mean(1)
    response[:, :, :, 19] = 0.25 + 0.5 * parity.mean(1)[:, :, None]
    return (
        {"vote": votes},
        {"q": schedule},
        {
            "restore": scores[:, :, 0],
            "parity": parity,
            "response": response,
            "followRate": rates,
        },
    )


class TestMemoForgetVerify(unittest.TestCase):
    def test_all_times_independent_updates(self):
        v.verify(*_fixture())

    def test_no_current_sign_leakage(self):
        r = v.recount({"vote": np.zeros((2, 64, 8, 4, 20), np.int8)})["followRate"]
        np.testing.assert_allclose(r[:, 0, :5], 0.5, rtol=0, atol=1e-12)
        for a, b, change in ((0, 1, 64), (1, 2, 96), (0, 3, 16)):
            np.testing.assert_allclose(r[a, : change + 1, :5], r[b, : change + 1, :5])
            self.assertNotEqual(r[a, change, 5], r[b, change, 5])
            self.assertNotEqual(r[a, change + 1, 3], r[b, change + 1, 3])
        np.testing.assert_allclose(r[4], 0.5, rtol=0, atol=1e-12)

    def test_window_is_sixteen_pairs_not_sixteen_nonzero_updates(self):
        rates = v.recount({"vote": np.zeros((2, 64, 8, 4, 20), np.int8)})["followRate"]
        np.testing.assert_allclose(rates[0, :17, 1], rates[0, :17, 2])
        np.testing.assert_allclose(rates[1, 80:, 2], 1 - rates[0, 16, 2])
        np.testing.assert_allclose(rates[2, 112:, 2], rates[0, 16, 2])
        np.testing.assert_allclose(rates[3, 24::16, 2], 0.5)
        self.assertNotAlmostEqual(rates[0, 17, 1], rates[0, 17, 2])

    def test_reject_changed_schedule_and_metrics(self):
        x, z, y = _fixture()
        with self.assertRaises(AssertionError):
            v.verify(x, {"q": np.roll(z["q"], 1, axis=1)}, y)
        for key, value in y.items():
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(x, z, {**y, key: value + 0.01})
        x["vote"][0, 44, 1, 2, 1] = -2
        with self.assertRaises(ValueError):
            v.verify(x, z, y)
