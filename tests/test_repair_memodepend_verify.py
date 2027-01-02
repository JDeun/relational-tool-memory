"""R7631. Synthetic replays in all four hidden worlds."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memodepend_verify as v


def _votes():
    rng = np.random.default_rng(7631)
    vote = rng.integers(-1, 2, (2, 32, 8, 4, 14), dtype=np.int8)
    vote[..., 1::2, 9] = vote[..., ::2, 9]
    vote[..., 2:, 10] = vote[..., :2, 10]
    vote[..., 1:, 11] = vote[..., :1, 11]
    return vote


def _enumerate(vote):
    """Read actual synthetic ledger votes in each current-error and replay path."""
    laws = (
        (0.7, 0.05, 0.05, 0.2),
        (0.5, 0.25, 0.25, 0),
        (0.5625, 0.1875, 0.1875, 0.0625),
    )
    weights = (4977 / 6400, 73 / 256, 119 / 256)
    # Credit indexed by true world and final ledger world. No assumption
    # about how a sign changes after one recorded output is replaced.
    credit = np.zeros((4, 4, 2, 14))
    for ctx, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for true, (a, b) in enumerate(np.ndindex(2, 2)):
            target = 1 if a ^ lf == b ^ rf else -1
            accepted = (1 + target * vote[:, :, ctx]) / 2
            credit[true] += accepted.mean(axis=1).transpose(1, 0, 2) / 8
    shape = (3, 3, 8)
    y = {
        "restore": np.zeros(shape),
        "parity": np.zeros(shape),
        "calls": np.zeros(shape),
        "response": np.zeros((*shape, 2, 14)),
    }
    for past, now, true, error, first in np.ndindex(3, 3, 4, 4, 2):
        m = laws[now][error] / 8
        before = true ^ error
        after = before ^ (error & (1 << first))
        mismatch = float(before != after)
        match = (1 - mismatch) / 3
        adaptive = weights[past] * mismatch + (1 - weights[past]) * match
        oracle = (mismatch, match, (mismatch + match) / 2)[now]
        twice = np.asarray([adaptive, 0, 0, 1, 0.25, mismatch, match, oracle])
        never = np.array([0, 1, 0, 0, 0, 0, 0, 0])
        for calls, ledger, p in (
            (0, before, never),
            (1, after, 1 - never - twice),
            (2, true, twice),
        ):
            y["restore"][past, now] += m * p * (ledger == true)
            y["parity"][past, now] += m * p * ((ledger ^ true) in (0, 3))
            y["calls"][past, now] += m * p * calls
            y["response"][past, now] += m * p[:, None, None] * credit[true, ledger]
    return y


class TestMemoDependVerify(unittest.TestCase):
    def test_exact_history_policy(self):
        # With four events both products can be positive only when every
        # cell occurs exactly once. It is then a tie. Inclusion-exclusion
        # on the diagonal and off-diagonal occupancies gives these fractions.
        self.assertEqual(
            [v._preference(law) for law in v._LAWS],
            [Fraction(4977, 6400), Fraction(73, 256), Fraction(119, 256)],
        )

    def test_four_world_reexecution(self):
        vote = _votes()
        expected = _enumerate(vote)
        result = v.verify({}, {"vote": vote}, {}, expected)
        self.assertTrue(np.all(result["response"][..., 9:12] == 0.5))
        for name, values in expected.items():
            with self.subTest(name=name), self.assertRaises(AssertionError):
                v.verify({}, {"vote": vote}, {}, {**expected, name: values + 0.001})

    def test_perfect_and_inverted_readers(self):
        x = _votes()
        for context, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
            for world, (l, r) in enumerate(np.ndindex(2, 2)):
                sign = 1 if (lf ^ rf ^ l ^ r) == 0 else -1
                x[0, :, context, world, 0] = sign
                x[1, :, context, world, 0] = -sign
        y = v.recount({"vote": x})
        np.testing.assert_allclose(y["response"][..., 0, 0], y["parity"])
        np.testing.assert_allclose(y["response"][..., 1, 0], 1 - y["parity"])
        np.testing.assert_allclose(y["restore"][0, :, 1], [0.7, 0.5, 0.5625])
        np.testing.assert_allclose(y["parity"][0, :, 1], [0.9, 0.5, 0.625])
        np.testing.assert_allclose(y["parity"][:, :, 2], 0.75)
        np.testing.assert_allclose(y["restore"][:, :, 3], 1)
        np.testing.assert_allclose(y["restore"][:, 2, 4:], 0.8125)
        self.assertLess(y["parity"][0, 0, 2], y["parity"][0, 0, 1])
        self.assertGreater(y["restore"][0, 0, 2], y["restore"][0, 0, 1])

    def test_single_source_must_be_blind_to_the_other_rule(self):
        for method in (9, 10, 11):
            vote = _votes()
            vote[0, 0, 0, 0, method] = 0 if vote[0, 0, 0, 0, method] else 1
            with self.subTest(method=method), self.assertRaises(AssertionError):
                v.recount({"vote": vote})

    def test_reject_unidentifiable_replay(self):
        d = {"runs": np.full((32, 2, 2, 3), "1")}
        with self.assertRaises(ValueError):
            v.verify(d, {"vote": _votes()}, {}, {})
