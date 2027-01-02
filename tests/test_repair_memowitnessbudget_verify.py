"""Synthetic checks of call allocation separated from recheck acceptance."""

import unittest

import numpy as np
import rtm_repair_memowitnessbudget_verify as p
from rtm_repair_memowitnesscal_verify import _scores as equal_split


def fixture():
    action = np.ones((13, 13, 13, 2, 3, 5), np.int8)
    endpoints = np.zeros((2, 3, 64, 2, 2, 2, 2, 2, 8), np.int8)
    for reader in (0, 1):
        for h, b in np.ndindex(2, 2):
            old = 1 - 2 * (h, b)[reader]
            block = endpoints[:, :, :, :, h, b, :, :, reader]
            block[:] = old
            block[..., reader, 1] = -old
    tickets = np.zeros((13, 13, 13, 6, 2), np.int8)
    tickets[..., 1, 0] = 2
    tickets[..., 2, 1] = 2
    tickets[..., 3, :] = 1
    tickets[:, :, 0, 4, 0] = 2
    tickets[1:, :, :, 5, 0] = 2
    return {
        "action": action,
        "witness": np.zeros((64, 2, 2, 2, 2), np.int8),
        "endpoints": endpoints,
    }, {"tickets": tickets}


class TicketCounts(unittest.TestCase):
    def test_full_skip_half_and_conditional(self):
        x, a = fixture()
        q = np.array([0, 0.1, 0.25, 0.45])
        e = np.array([0.25, 0.1, 0.45, 0.05, 0.2])
        old_error = 1 - (1 - e) ** 12
        calls = np.ones((4, 6))
        calls[:, 0] = 0
        calls[:, 4] = (1 - q) ** 12
        calls[:, 5] = old_error.mean()
        groups = np.full((2, 16, 4, 8, 6), 0.5)
        groups[:, :, :, :2] = 0.79
        for reader in (0, 1):
            groups[:, :, :, reader, reader + 1] = 1 - q
            groups[:, :, :, reader, 3] = (0.79 + (1 - q)) / 2
        groups[:, :, :, 0, 4] = 0.79 + (0.21 - q) * calls[:, 4]
        groups[:, :, :, 0, 5] = 0.79 + ((e - q[:, None]) * old_error).mean(1)
        y = {"groups": groups, "summary": groups.mean((1, 2)), "calls": calls}
        p.verify(x, a, y)
        y["calls"][1, 2] = 0.9
        with self.assertRaises(AssertionError):
            p.verify(x, a, y)

    def test_calls_survive_rejection(self):
        x, a = fixture()
        x["action"][..., 0] = 0
        result = p._scores(x, a)
        np.testing.assert_allclose(
            result["groups"][:, :, :, :2], 0.79, atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(result["calls"][:, 1:4], 1)

    def test_uniform_against_counted_actions(self):
        rng = np.random.default_rng(8016)
        x, a = fixture()
        for key in ("witness", "endpoints"):
            x[key][:] = rng.integers(-1, 2, size=x[key].shape)
        x["action"][:] = rng.integers(0, 2, size=x["action"].shape)
        v = x["endpoints"]
        v[..., 1, 0, :] = v[..., 0, 0, :]
        observed = p._scores(x, a)["groups"]
        np.testing.assert_allclose(
            observed[..., 3], equal_split(x)["groups"][..., 0], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            observed[..., 3], observed[..., 1:3].mean(-1), atol=1e-12, rtol=0
        )

    def test_invalid_allocations(self):
        x, a = fixture()
        for bad in ((1, 0), (0, 1), (-1, 3), (1, 2), (2, 2)):
            a["tickets"][0, 0, 0, 0] = bad
            with self.assertRaises(ValueError):
                p._scores(x, a)
        with self.assertRaises(ValueError):
            p._scores(x, {"tickets": np.zeros((13, 13, 13, 6, 2, 3), np.int8)})
