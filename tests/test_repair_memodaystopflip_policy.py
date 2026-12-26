"""Synthetic stable probes, delayed evidence and exact reversal checks."""

import unittest

import numpy as np
import rtm_repair_memodaystopflip_policy as policy


def fixture():
    rng = np.random.default_rng(53)
    shape = (64, 128, 8)
    public = {
        k: rng.integers(2, size=shape, dtype=np.int8)
        for k in ("first", "second", "changed")
    }
    public["tie"] = rng.random(shape).argsort(-1).astype(np.int8)
    source = rng.integers(2, size=shape, dtype=np.int8)
    probe = rng.integers(2, size=(2, *shape), dtype=np.int8)
    return public, {"source": source, "probe": probe}


def events(truth):
    for t in range(128):
        mask = yield truth["source"][:, t - 4] if t >= 4 else None
        if (
            mask.shape != (2, 4, 64, 8)
            or mask.dtype != bool
            or (mask.sum(-1) != 3).any()
        ):
            raise ValueError("Wrong query budget")
        yield np.where(mask, truth["probe"][:, None, :, t], -1).astype(np.int8)


class StopFlipTest(unittest.TestCase):
    def test_promotion_is_local_and_uses_earliest_stable_rank(self):
        group = np.array([[0, 1, 0, 2, 2, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1]])
        tie = np.array([[0, 1, 3, 5, 2, 7, 4, 6], [7, 6, 5, 4, 3, 2, 1, 0]])
        active = np.array([[True, True], [False, False]])
        calls, monitor = policy.allocate(group, tie, active)
        np.testing.assert_array_equal(calls[:, 0], calls[:, 1])
        np.testing.assert_array_equal(calls[:, 2], calls[:, 3])
        np.testing.assert_array_equal(np.flatnonzero(calls[0, 0, 0]), [0, 2, 5])
        np.testing.assert_array_equal(np.flatnonzero(calls[0, 3, 0]), [0, 2, 4])
        np.testing.assert_array_equal(np.flatnonzero(monitor), [4])
        np.testing.assert_array_equal(calls[0, 3, 1], calls[0, 0, 1])
        np.testing.assert_array_equal(calls[1, 3], calls[1, 0])

    def test_missing_batches_expire_and_inactive_resets_history(self):
        first = np.zeros((1, 8), dtype=np.int8)
        history = np.full((1, 1, 3), -1, dtype=np.int8)
        # A missing batch still ages both previous matches. None marks reset.
        reports = [1, 1, -1, -1, 1, None, 1, 0, 1, 0]
        expected = [1, 2, 2, 0, 1, 0, 1, 0, 2, 0]
        for value, code in zip(reports, expected, strict=True):
            active = np.array([[value is not None]])
            monitor = np.zeros((1, 1, 8), dtype=bool)
            monitor[..., 2] = value in (0, 1)
            response = np.full((1, 1, 8), -1, dtype=np.int8)
            if monitor.any():
                response[..., 2] = 1 - value
            signal, override = policy.update(history, active, monitor, response, first)
            self.assertEqual(signal.item(), -1 if value is None else value)
            self.assertEqual(override.item(), code)

    def test_exact_override_confidence_and_unobserved_reports(self):
        first = np.zeros((1, 8), dtype=np.int8)
        groups = np.array([[0, 1, 2, 0, 1, 2, 0, 1]])
        seen = np.full((2, 4, 1, 8), -1, dtype=np.int8)
        seen[..., :3] = [1, 1, 0]
        old = np.array([[[1, 8], [2, 8], [7, 8]]])  # Errors 1/5, 3/10, capped 1/2.
        failures = np.full((2, 4, 1), 8)
        choice = policy.decide(
            first, groups, seen, old, failures, 9, np.array([[1], [2]])
        )
        np.testing.assert_array_equal(choice[:, 0], 0)
        np.testing.assert_array_equal(choice[:, 1:3, :, 2], 1)
        np.testing.assert_array_equal(choice[0, 3], 0)
        # At 1/5 versus 1/5 the tie keeps the first report.
        np.testing.assert_array_equal(choice[1, 3, 0], [0, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(choice[..., 3:], 0)

    def test_four_batch_lag_and_eight_release_window(self):
        public, truth = fixture()
        for k in ("first", "changed"):
            public[k].fill(0)
        public["second"].fill(1)
        public["second"][..., 7] = 0
        truth["source"].fill(0)
        truth["probe"].fill(0)
        truth["probe"][0, :, :8] = 1
        out = policy.stream(public, events(truth))
        for key in ("calls", "seen", "choice", "signal", "override"):
            self.assertEqual(out[key].dtype, np.int8)
        np.testing.assert_array_equal(out["calls"][:, 0], out["calls"][:, 1])
        np.testing.assert_array_equal(out["calls"][:, 2], out["calls"][:, 3])
        np.testing.assert_array_equal(out["signal"][1], -1)
        np.testing.assert_array_equal(out["signal"][0, :, :4], -1)
        np.testing.assert_array_equal(out["signal"][0, :, 4:8], 0)
        np.testing.assert_array_equal(out["signal"][0, :, 8:15], 1)
        np.testing.assert_array_equal(out["override"][0, :, 8], 1)
        np.testing.assert_array_equal(out["override"][0, :, 9:15], 2)
        # At t=15, releases 4..11 contain four bad and four good batches.
        np.testing.assert_array_equal(out["signal"][0, :, 15:], -1)
        np.testing.assert_array_equal(out["override"][0, :, 15:], 0)

    def test_future_releases_cannot_change_previous_decisions(self):
        public, truth = fixture()
        before = policy.stream(public, events(truth))
        truth["source"][:, 61:] ^= 1
        after = policy.stream(public, events(truth))
        for k in ("calls", "seen", "choice"):
            np.testing.assert_array_equal(
                before[k][:, :, :, :65], after[k][:, :, :, :65]
            )
        for k in ("signal", "override"):
            np.testing.assert_array_equal(before[k][:, :, :65], after[k][:, :, :65])
