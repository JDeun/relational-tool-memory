"""Hand-built recovery traces for the four-batch feedback boundary."""

import unittest

import numpy as np
from rtm_repair_memodaypending_check import check


def fixture(ordinary=False):
    shape = (96, 128, 8)
    first = np.zeros(shape, dtype=np.int8)
    second, changed = first.copy(), first.copy()
    second[..., :2] = 1
    changed[..., :4] = 1
    public = {
        "first": first,
        "second": second,
        "changed": changed,
        "tie": np.broadcast_to(np.arange(8), shape),
    }
    source = first.copy()
    if ordinary:
        source[..., :2] = 1
    probe = source.copy()
    if not ordinary:
        # Stream zero's first monitor disagrees. It must wait one more
        # batch than every other stream to accumulate three matches.
        probe[0, 0, 4] = 1
    truth = {"source": source, "probe": probe}
    calls = np.zeros((7, *shape), dtype=np.int8)
    use = np.zeros_like(calls)
    calls[0, ..., :3] = use[0, ..., :3] = 1
    calls[1:3, ..., 0] = 1
    calls[3:, ..., 4] = 1
    fired = np.zeros((2, 96, 128), dtype=np.int8)
    if ordinary:
        fired[:, :, 3] = 1
        # Once t=0 is released all conflict checks qualify normally,
        # even while the t=3 signal still awaits confirmation.
        calls[1:, :, 4:] = 0
        calls[1:, :, 4:, :2] = use[1:, :, 4:, :2] = 1
    else:
        fired[:, 0, 4::4] = 1
        fired[:, 1:, 3::4] = 1
    calls[5:, ..., 4] -= fired
    calls[5:, ..., 0] = use[5:, ..., 0] = np.maximum(use[5:, ..., 0], fired)
    seen = np.where(calls, probe, -1)
    return (
        public,
        {
            "trigger": fired,
            "calls": calls,
            "use": use,
            "seen": seen,
            "choice": np.where(use, seen, first),
        },
        truth,
    )


def change_signal(logs, truth, arm, stream, t, value):
    """Falsify a whole event, including its probe outcome and final answer."""
    logs["trigger"][arm - 5, stream, t] = value
    row = arm, stream, t
    logs["calls"][row] = logs["use"][row] = 0
    logs["calls"][(*row, 0 if value else 4)] = 1
    logs["use"][(*row, 0)] = value
    logs["seen"][row] = np.where(logs["calls"][row], truth["probe"][stream, t], -1)
    logs["choice"][row] = np.where(logs["use"][row], logs["seen"][row], 0)


class PendingTest(unittest.TestCase):
    def test_initial_votes_reopen_and_independent_streams(self):
        public, logs, truth = fixture()
        result = check(public, logs, truth)
        np.testing.assert_array_equal(result, [688128, (3 + 6) * 96 * 128])
        for arm in (5, 6):
            self.assertEqual(np.flatnonzero(logs["trigger"][arm - 5, 1])[0], 3)
            self.assertEqual(np.flatnonzero(logs["trigger"][arm - 5, 0])[0], 4)
        self.assertTrue((logs["trigger"][:, 1, 7] == 1).all())

    def test_insufficient_votes_and_pending_cannot_trigger(self):
        # In stream zero t=4 is the first trigger. At t=5,6,7 the last
        # four batches already contain three matches but it is pending.
        for t in (3, 5, 6, 7):
            with self.subTest(t=t):
                public, logs, truth = fixture()
                change_signal(logs, truth, 5, 0, t, 1)
                with self.assertRaises(AssertionError):
                    check(public, logs, truth)

    def test_reopen_at_exact_release_and_reject_global_block(self):
        for stream, t in ((0, 4), (1, 7)):
            public, logs, truth = fixture()
            change_signal(logs, truth, 6, stream, t, 0)
            with self.assertRaises(AssertionError):
                check(public, logs, truth)

    def test_pending_does_not_block_ordinary_uses(self):
        public, logs, truth = fixture(ordinary=True)
        check(public, logs, truth)
        self.assertTrue((logs["use"][5:, :, 4:7].sum(-1) == 2).all())
        logs["trigger"][0, 1, 4] = 1
        with self.assertRaisesRegex(AssertionError, "trigger arm 5"):
            check(public, logs, truth)

    def test_unreleased_outcomes_and_malformed_trigger(self):
        public, logs, truth = fixture()
        truth["source"][:, -4:] ^= 1
        check(public, logs, truth)
        logs["trigger"][1, 0, 4] = 2
        with self.assertRaises(ValueError):
            check(public, logs, truth)


if __name__ == "__main__":
    unittest.main()
