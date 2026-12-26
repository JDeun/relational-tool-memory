"""Synthetic tests for the observation schedules and hidden-cause filter."""

import unittest

import numpy as np
import rtm_repair_memophase_verify as audit


def _fixture():
    # Every transition changes the left side alone. All informative odd
    # gaps support cause zero. Every even gap hides the changing side.
    rate = np.repeat([0.30, 0.35, 0.40], 4)
    cause = np.zeros((12, 64), np.int8)
    cause[1::2] = 1
    cause.reshape(3, 4, 64)[:, 2:, 32:] ^= 1
    start = np.zeros((12, 512, 2), np.int8)
    start[:, 1::2, 0] = 1
    start[:, 2::4, 1] = 1
    truth = np.repeat(start[:, :, None, :], 64, axis=2)
    truth[:, :, ::2, 0] ^= 1
    schedule = np.tile(
        np.array(
            [
                [0, 0, 0, 1, 0, 0],
                [1, 1, 1, 0, 1, 1],
                [1, 1, 1, 1, 0, 1],
                [0, 0, 0, 0, 1, 0],
            ],
            bool,
        ),
        (16, 1),
    )
    pick = np.empty((12, 512, 64, 6, 2), np.int8)
    last = np.repeat(start[:, :, None], 6, axis=2)
    for k, active in enumerate(schedule):
        last[:, :, active] = truth[:, :, k, None]
        pick[:, :, k] = last
    reverse = np.zeros(pick.shape[:-1], bool)
    reverse[:, :, 3:, :2] = ~schedule[None, None, 3:, :2]
    reverse[:, :, :, 3] = ~schedule[None, None, :, 3]
    reverse[:, :, :, 5] = (~schedule[:, 5] & (cause == 0))[:, None]
    z = {
        "rate": rate,
        "cause": cause,
        "start": start,
        "truth": truth,
        "pick": pick,
        "audit": schedule,
        "reverse": reverse,
    }
    # The first reader is perfect on the state it is given, the second
    # inverts it, and every other method ties.
    vote = np.zeros((2, 4, 1024, 24), np.int8)
    for w, (l, r) in enumerate(np.ndindex(2, 2)):
        for i, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            target = 1 - 2 * (lf ^ rf ^ rev ^ l ^ r)
            vote[0, w, i::8, 0] = target
            vote[1, w, i::8, 0] = -target
    correct = pick[:, 0, :, :, 0] == truth[:, 0, :, None, 0]
    parity = correct ^ reverse[:, 0]
    response = np.full((12, 6, 2, 24), 0.5)
    response[:, :, 0, 0] = parity.mean(1)
    response[:, :, 1, 0] = 1 - parity.mean(1)
    y = {
        "restore": correct.astype(float),
        "parity": parity.astype(float),
        "response": response,
    }
    return {"vote": vote}, z, y


class MemoPhaseVerify(unittest.TestCase):
    def test_exact_squares_and_informative_odd_gaps(self):
        for p in (0.3, 0.35, 0.4):
            one, two, three = audit._powers(p)
            np.testing.assert_array_equal(two[0], two[1])
            np.testing.assert_allclose(one @ one, two, atol=1e-15, rtol=0)
            np.testing.assert_allclose(one @ two, three, atol=1e-15, rtol=0)
            self.assertGreater(three[0, 0, 1], three[1, 0, 1])
            self.assertLess(one[0, 0, 3], one[1, 0, 3])
        with self.assertRaises(ValueError):
            audit._powers(0.25)

    def test_all_schedules_and_response_direction(self):
        x, z, y = _fixture()
        audit.verify(x, z, y)
        bad = z["reverse"].copy()
        bad[0, 0, 1, 0] = True
        with self.assertRaises(AssertionError):
            audit.verify(x, dict(z, reverse=bad), y)
        with self.assertRaises(AssertionError):
            audit.verify(x, z, dict(y, response=1 - y["response"]))

    def test_hidden_observation_does_not_leak(self):
        start = np.zeros((1, 1, 2), np.int8)
        truth = np.zeros((1, 1, 64, 2), np.int8)
        cause = np.zeros((1, 64), np.int8)
        base = audit.decisions(start, truth, [0.35], cause)
        truth[0, 0, 0, 0] = 1
        changed = audit.decisions(start, truth, [0.35], cause)
        for key in ("pick", "reverse"):
            for m in (0, 1, 2, 4, 5):
                np.testing.assert_array_equal(
                    base[key][:, :, :, m], changed[key][:, :, :, m]
                )
        self.assertTrue(changed["reverse"][0, 0, 1, 3])
        self.assertFalse(changed["reverse"][0, 0, :, 4].any())
        oracle = audit.decisions(start, truth, [0.35], 1 - cause)
        np.testing.assert_array_equal(
            oracle["reverse"][..., :5], changed["reverse"][..., :5]
        )
        self.assertFalse(oracle["reverse"][..., 5].any())

    def test_discount_reacts_to_repeated_new_evidence(self):
        start = np.zeros((1, 1, 2), np.int8)
        truth = np.zeros((1, 1, 64, 2), np.int8)
        truth[0, 0, 32::2, 0] = 1
        z = audit.decisions(start, truth, [0.4], np.zeros((1, 64), np.int8))
        adaptive, fixed = z["reverse"][0, 0, :, 0], z["reverse"][0, 0, :, 1]
        self.assertFalse(adaptive[:32].any())
        self.assertTrue((adaptive & ~fixed).any())
        self.assertFalse(z["reverse"][0, 0][z["audit"]].any())


if __name__ == "__main__":
    unittest.main()
