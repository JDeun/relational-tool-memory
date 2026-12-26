"""Synthetic ordered-history and explicit replay checks for R7649."""

import unittest

import numpy as np
import rtm_repair_memorecent_verify as v


def _ordered():
    seq = np.array(list(np.ndindex(4, 4, 4, 4)))
    h, l = np.array([[0.70, 0.05, 0.05, 0.20], [0.51, 0.24, 0.24, 0.01]])[:, seq].prod(
        axis=2
    )
    old = h[:, None] / (h + l)[:, None]
    choose = np.empty((256, 256, 5), np.int8)
    for j, prior in enumerate((0.25 + 0.5 * old, 0.5, old)):
        post = (h * prior) / (h * prior + l * (1 - prior))
        difference = 0.2 * post + 0.01 * (1 - post) - 1 / 16
        choose[..., j] = 1 + np.where(abs(difference) < 1e-14, 0, np.sign(difference))
    left, right = seq >> 1, seq % 2
    covariance = (left * right).mean(axis=1) - left.mean(axis=1) * right.mean(axis=1)
    choose[..., 3] = 1 + np.sign(covariance)[:, None]
    choose[..., 4] = 1 + np.sign(covariance)
    return seq, choose


def _fixture():
    rng = np.random.default_rng(7649)
    vote = rng.integers(-1, 2, (2, 64, 8, 4, 17), dtype=np.int8)
    vote[..., 11:14] = 0
    credit = np.zeros((4, 2, 17))
    for c, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for w, (l, r) in enumerate(np.ndindex(2, 2)):
            target = 1 if (lf ^ rf ^ l ^ r) == 0 else -1
            vote[0, :, c, w, 0] = target
            vote[1, :, c, w, 0] = -target
    for c, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for w, (l, r) in enumerate(np.ndindex(2, 2)):
            target = 1 if (lf ^ rf ^ l ^ r) == 0 else -1
            credit += (1 + target * vote[:, :, c, np.arange(4) ^ w, :]).mean(
                axis=1
            ).transpose(1, 0, 2) / 64

    seq, choose = _ordered()
    laws = np.array(
        [
            [0.675, 0.075, 0.075, 0.175],
            [0.525, 0.225, 0.225, 0.025],
            [0.5625, 0.1875, 0.1875, 0.0625],
        ]
    )
    prob = laws[:, seq].prod(axis=2)
    restore = np.zeros((3, 3, 9))
    calls = np.zeros_like(restore)
    response = np.zeros((3, 3, 9, 2, 17))
    for old, now in np.ndindex(3, 3):
        # Directly average all 65,536 ordered histories.
        mixed = prob[old, :, None] * prob[now, None, :]
        alpha = (mixed[..., None] * choose).sum(axis=(0, 1)) / 2
        alpha = np.r_[alpha, 0.25, 1, 0, (1, 0, 0.5)[now]]
        for first in (1, 2):
            for mask, p in enumerate(laws[now]):
                after = mask & (3 ^ first)
                second = alpha if first & mask else (1 - alpha) / 3
                for remaining, n, chance in ((after, 1, 1 - second), (0, 2, second)):
                    weight = p * chance / 2
                    calls[old, now] += weight * n
                    restore[old, now] += weight * (remaining == 0)
                    response[old, now] += weight[:, None, None] * credit[remaining]
    return (
        {"vote": vote},
        {"preferMismatch": choose},
        {"restore": restore, "calls": calls, "response": response},
    )


class TestMemoRecentVerify(unittest.TestCase):
    def test_all_histories_and_explicit_replay(self):
        x, z, y = _fixture()
        checked = v.verify(x, z, y)
        gain = checked["restore"]
        np.testing.assert_array_equal(checked["calls"], 1.25)
        np.testing.assert_allclose(checked["response"][..., 0, 0], gain)
        np.testing.assert_allclose(checked["response"][..., 1, 0], 1 - gain)
        np.testing.assert_array_equal(checked["response"][..., 11:14], 0.5)

    def test_order_and_covariance_ties(self):
        z = v.decisions()
        # 0003 and 3000 share counts. 1112 has negative covariance,
        # and 0123 contains exactly one occurrence of every cell.
        np.testing.assert_array_equal(z[3], z[192])
        np.testing.assert_array_equal(z[:, 3], z[:, 192])
        np.testing.assert_array_equal(z[3, 86, 3:], [2, 0])
        np.testing.assert_array_equal(z[86, 3, 3:], [0, 2])
        np.testing.assert_array_equal(z[27, 27, 3:], [1, 1])
        np.testing.assert_array_equal(z[255, 255, :3], 2)
        np.testing.assert_array_equal(z[85, 85, :3], 0)

    def test_hand_rates_for_fixed_allocations(self):
        y = v.recount({"vote": np.zeros((2, 64, 8, 4, 17), np.int8)})
        np.testing.assert_array_equal(y["response"], 0.5)
        np.testing.assert_allclose(y["restore"][:, :, 5], 0.8125)
        np.testing.assert_allclose(y["restore"][:, 2], 0.8125)
        np.testing.assert_allclose(y["restore"][0, :, 6], [0.925, 0.775, 0.8125])
        np.testing.assert_allclose(y["restore"][0, :, 7], [0.775, 0.825, 0.8125])
        np.testing.assert_allclose(y["restore"][0, :, 8], [0.925, 0.825, 0.8125])

    def test_reject_changed_decision_or_metric(self):
        x, z, y = _fixture()
        altered = z["preferMismatch"].copy()
        altered[0, 12, 2] = (altered[0, 12, 2] + 1) % 3
        with self.assertRaises(AssertionError):
            v.verify(x, {"preferMismatch": altered}, y)
        for key, value in y.items():
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(x, z, {**y, key: value + 0.01})

    def test_reject_out_of_range_signed_vote(self):
        x = {"vote": np.zeros((2, 64, 8, 4, 17), np.int8)}
        x["vote"][0, 0, 7, 3, 15] = -2
        with self.assertRaises(ValueError):
            v.recount(x)
