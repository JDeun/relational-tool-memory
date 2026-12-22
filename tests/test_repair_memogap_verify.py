"""Synthetic R7733 checks of stale observations and hidden regime switches."""

import unittest

import numpy as np
import rtm_repair_memogap_verify as audit


def _fixture():
    rate = np.repeat([0.3, 0.35, 0.4], 8)
    cause = np.zeros((24, 64), np.int8)
    cause[1::2] = 1
    for row, switch in enumerate((64, 32, 25, 39)):
        cause.reshape(3, 4, 2, 64)[:, row, :, switch:] ^= 1
    start = np.zeros((24, 512, 2), np.int8)
    start[:, 1::2, 1] = 1
    truth = np.repeat(start[:, :, None], 64, axis=2)
    truth[:, :, ::2, 0] ^= 1
    # The left side changes every tick. Every observed odd duration
    # supports cause zero, whereas the first two-step interval is neutral.
    schedule = np.tile(
        np.array(
            [
                [0, 0, 0, 0, 1, 0, 0, 0],
                [1, 1, 1, 1, 0, 1, 1, 1],
                [1, 1, 1, 1, 1, 0, 1, 1],
                [0, 0, 0, 0, 0, 1, 0, 0],
            ],
            bool,
        ),
        (16, 1),
    )
    pick = np.empty((24, 512, 64, 8, 2), np.int8)
    flip = np.zeros((24, 64, 8), bool)
    last = np.repeat(start[:, :, None], 8, axis=2)
    zeros = np.zeros(24, int)
    for t, seen in enumerate(schedule):
        last[:, :, seen] = truth[:, :, t, None]
        pick[:, :, t] = last
        if seen[7]:
            zeros.fill(0)
        else:
            zeros += cause[:, t] == 0
            flip[:, t, 6] = cause[:, t] == 0
            flip[:, t, 7] = zeros % 2
    flip[:, 3::4, 0:3] = True
    flip[:, 4::4, 1] = True
    flip[:, 1::2, 4] = True
    z = {
        "start": start,
        "truth": truth,
        "cause": cause,
        "rate": rate,
        "pick": pick,
        "reverse": np.broadcast_to(flip[:, None], pick.shape[:-1]),
        "audit": schedule,
    }
    correct = pick[:, 0, :, :, 0] == truth[:, 0, :, None, 0]
    parity = correct ^ flip
    vote = np.zeros((2, 4, 1024, 24), np.int8)
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for i, (l, r, rev) in enumerate(np.ndindex(2, 2, 2)):
            vote[:, w, i::8, 0] = 1 - 2 * (a ^ b ^ l ^ r ^ rev)
    response = np.full((24, 8, 2, 24), 0.5)
    response[..., 0] = parity.mean(1)[:, :, None]
    y = {
        "restore": correct.astype(float),
        "parity": parity.astype(float),
        "response": response,
    }
    return {"vote": vote}, z, y


class MemoGapVerify(unittest.TestCase):
    def test_all_registered_cases_and_three_metrics(self):
        x, z, y = _fixture()
        audit.verify(x, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(x, dict(z, rate=z["rate"][::-1]), y)
        with self.assertRaises(AssertionError):
            audit.verify(x, z, dict(y, parity=y["restore"]))

    def test_two_hidden_steps_across_switch(self):
        cause = np.zeros((4, 64), np.int8)
        cause[1::2] = 1
        cause[2:, 32:] ^= 1
        truth = np.zeros((4, 1, 64, 2), np.int8)
        start = np.zeros((4, 1, 2), np.int8)
        z = audit.decisions(start, truth, [0.35] * 4, cause)
        flips = z["reverse"][:, 0]
        # Check at tick 31, no checks at ticks 32 and 33. Only a
        # transition between the two hidden ticks reverses the optimum.
        np.testing.assert_array_equal(flips[:, 30, 7], False)
        np.testing.assert_array_equal(flips[:, 31, 7], [1, 0, 1, 0])
        np.testing.assert_array_equal(flips[:, 32, 7], [0, 0, 1, 1])
        np.testing.assert_array_equal(flips[:, 32, 6], [1, 0, 0, 1])
        np.testing.assert_array_equal(flips[:, 33, 7], False)
        np.testing.assert_array_equal(flips[:, 0, 7], [1, 0, 1, 0])

    def test_no_hidden_cause_used_by_unprivileged_methods(self):
        start = np.zeros((1, 1, 2), np.int8)
        truth = np.zeros((1, 1, 64, 2), np.int8)
        truth[:, :, ::2, 0] = 1
        cause = np.zeros((1, 64), np.int8)
        a = audit.decisions(start, truth, [0.4], cause)
        b = audit.decisions(start, truth, [0.4], 1 - cause)
        np.testing.assert_array_equal(a["pick"], b["pick"])
        np.testing.assert_array_equal(a["reverse"][..., :6], b["reverse"][..., :6])
        first = a["reverse"][0, 0]
        np.testing.assert_array_equal(first[3, :4], [1, 1, 1, 0])
        np.testing.assert_array_equal(first[4, :4], [0, 1, 0, 0])
        self.assertFalse(first[a["audit"]].any())

    def test_discounted_and_undiscounted_are_distinct(self):
        start = np.zeros((1, 1, 2), np.int8)
        truth = np.zeros((1, 1, 64, 2), np.int8)
        truth[:, :, 32::2, 0] = 1
        z = audit.decisions(start, truth, [0.4], np.zeros((1, 64), np.int8))
        flips = z["reverse"][0, 0]
        self.assertTrue((flips[:, 0] & ~flips[:, 2]).any())
        self.assertFalse(flips[4::4, 2].any())


if __name__ == "__main__":
    unittest.main()
