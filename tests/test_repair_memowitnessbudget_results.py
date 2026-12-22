"""Post-score checks of pre-call allocation, information limits and gate families."""

import unittest
from math import comb

import numpy as np
from rtm_prefix_locks import PINS
from rtm_repair_memowitnessbound_verify import _counts
from test_repair_memofield_results import confirm, get
from test_repair_memofixedmix_results import same


def expected_calls():
    # Condition on the fresh audit count. A skip means both original counts
    # fall below it (at or below for strict replacement).
    def law(e):
        return np.array([comb(12, i) * e**i * (1 - e) ** (12 - i) for i in range(13)])

    original = ((0.25, 0.10), (0.10, 0.25), (0.45, 0.05), (0.05, 0.45), (0.20, 0.20))
    both = np.mean([law(a).cumsum() * law(b).cumsum() for a, b in original], axis=0)
    out = []
    for q in (0, 0.10, 0.25, 0.45):
        mass = law(q)
        check = 1 - mass[1:] @ both[:-1]
        out.append((check, check, 1, 1, 0, 1 - mass @ both))
    return np.array(out)


def slot_values(contrast, calibrated):
    # Count original and fresh events independently, including hidden rates
    # and truth. R8011 groups all tool/order votes before making any choice.
    history, refresh = _counts()
    first = history.astype(float) / float(10 * 20**26)
    new = refresh.astype(float) / float(4 * 20**13)
    i, j = np.indices((13, 13))
    profile = np.where(i >= j + 2, 0, np.where(i + 2 <= j, 2, 1))
    gains = []
    for slot, version in enumerate(("h", "b")):
        difference = np.einsum(f"ijhbt,k{version}t,t->ijkhb", first, new, [1.0, -1.0])
        gains.append(
            np.einsum(
                "ijkhb,mijhbcr,ijkc->mijkr",
                difference,
                np.take(contrast[..., slot, :, :], profile, axis=1),
                calibrated[..., slot, :, 0],
                optimize=True,
            )
        )
    # Model, past audit, recent audit, fresh audit, reader, location.
    return np.stack(gains, axis=-1)


@unittest.skipUnless(
    all(n in PINS for n in range(8014, 8017)), "Awaiting R8016 archives"
)
class WitnessBudgetResults(unittest.TestCase):
    def test_tickets_and_calls(self):
        tickets = get(8014)["tickets"]
        self.assertEqual(tickets.shape, (13, 13, 13, 6, 2))
        self.assertEqual(tickets.dtype, np.int8)
        expected = np.zeros_like(tickets)
        for i, j, k in np.ndindex(13, 13, 13):
            row = expected[i, j, k]
            row[2] = (2, 0) if i > j else (0, 2) if i < j else (1, 1)
            row[3] = (1, 1)
            if i >= k or j >= k:
                row[:2] = row[2:4]
            if i > k or j > k:
                row[5] = row[2]
        np.testing.assert_array_equal(tickets, expected)
        same(get(8015)["calls"], expected_calls())

    def test_replay_and_pre_call_limit(self):
        y, check = get(8015), get(8016)
        for name in ("groups", "summary", "calls"):
            same(y[name], check[name])
        g = y["groups"]
        self.assertEqual(g.shape, (2, 16, 4, 8, 6))
        same(g.mean((1, 2)), y["summary"])
        reference = get(8009)["groups"]
        same(g[..., 3], reference[..., 0])
        same(g[..., 4], reference[..., 4])
        value = slot_values(get(8011)["contrast"], get(8008)["action"])
        retain = reference[..., 4].mean((1, 2))
        # Before the return, all that can be done is to skip or request one
        # of the two locations. Randomization cannot improve this upper bound.
        upper = retain + np.maximum(0, value.max(-1)).sum((1, 2, 3))
        same(y["upper"], upper)
        self.assertTrue((upper <= 1 + 1e-12).all())
        self.assertTrue((upper + 1e-12 >= y["summary"].max(-1)).all())
        effect = np.einsum("mijkrs,ijkus->mru", value, get(8014)["tickets"] / 2)
        same(retain[..., None] + effect, y["summary"])

    def test_family_gates(self):
        y = get(8015)
        g = y["groups"]
        contrasts = np.concatenate((g[..., 0, 1:2], g[..., 1:, 0]), axis=-1)
        paired = (g[..., 0, :1] - contrasts).mean(2)
        gain = paired.mean(1)
        same(y["gain"], gain)
        self.assertEqual(y["adjusted"].shape, (2, 8))
        for family in (slice(1), slice(1, 7), slice(7, 8)):
            confirm(paired[..., family], y["adjusted"][:, family])
        loss = (g[..., 0, 2] - g[..., 0, 0]).mean((1, 2))
        guard = (g[:, :, 3, 0, 4] - g[:, :, 3, 0, 0]).mean(1)
        same(y["guard"], -guard)
        budget = expected_calls()[:, 0].mean() <= 0.85
        passed = y["adjusted"] <= 0.05
        promote = (
            budget
            & (gain[:, 0] >= 0.005)
            & passed[:, 0]
            & (loss <= 0.002)
            & (guard <= 0.01)
        )
        direct = ((gain[:, 1:7] >= 0.02) & passed[:, 1:7]).all(1)
        np.testing.assert_array_equal(y["promote"], promote)
        np.testing.assert_array_equal(y["internal"], promote & direct)
