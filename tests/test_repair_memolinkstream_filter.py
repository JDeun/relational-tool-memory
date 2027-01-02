"""Synthetic tests of causal risk forecasts and three exact interventions."""

import unittest

import numpy as np
from rtm_repair_memolinkchallenge_filter import infer as static
from rtm_repair_memolinkstream_filter import infer


def fixture():
    rng = np.random.default_rng(401)
    prob = rng.dirichlet(np.ones(4), size=8192)
    count = rng.integers(9, size=8192)
    replies = rng.integers(2, size=(8192, 5))
    count[:3] = [0, 8, 4]
    replies[:3, 2:4] = [[1, 1], [1, 0], [0, 0]]
    return prob, count, replies


def _run(prob, count, replies, *, policy=infer):
    calls = []

    def reveal(step, choice):
        if step != len(calls) or step >= 3:
            raise AssertionError("Unexpected callback order")
        calls.append(choice.copy())
        return np.take_along_axis(replies, choice, axis=1)

    h = policy(prob, count, reveal)
    np.testing.assert_array_equal(np.stack(calls, axis=-1), h["probe"])
    return h


class StreamFilter(unittest.TestCase):
    def test_predictive_loss_and_updates(self):
        prob, count, replies = fixture()
        h = _run(prob, count, replies)
        self.assertEqual(h["probe"].shape, (8192, 5, 3))
        np.testing.assert_array_equal(h["probe"][..., 0], 2)
        np.testing.assert_array_equal(h["probe"][..., 1], 3)
        self.assertTrue(np.isin(h["probe"][..., 2], [0, 1, 4]).all())
        np.testing.assert_allclose(h["risk"][::256, :2], 0.5)
        np.testing.assert_array_equal(
            h["risk"][:, 2:], np.tile([0.25, 0.5, 0.75], (8192, 1))
        )
        # The first observation 11 has likelihood .4 only under new rules.
        # It changes tomorrow's risk, not today's prior or today's loss.
        rates = np.array([0.25, 0.5, 0.75])
        stable = (7**8 + 7) / (8 * (1 + 7**8))
        q = stable + rates * (1 - 2 * stable)
        weights = q / q.sum()
        online = (63 * weights + 1 / 3) / 64
        np.testing.assert_allclose(h["loss"][0], -np.log(0.4 * np.r_[0.5, 0.5, q]))
        np.testing.assert_allclose(h["risk"][1, :2], [online @ rates, weights @ rates])
        # Count 8 reverses the count-0 forecast. Observing 10 has
        # likelihood .5 for old rules and .2 for new ones.
        likelihood = 0.5 * q + 0.2 * (1 - q)
        cumulative = weights * likelihood
        online *= likelihood
        next_online = (63 * online / online.sum() + 1 / 3) / 64
        np.testing.assert_allclose(
            h["risk"][2, :2],
            [next_online @ rates, (cumulative / cumulative.sum()) @ rates],
        )
        np.testing.assert_allclose(h["loss"][2], -np.log(0.225))
        np.testing.assert_allclose(h["risk"][3, 1], h["risk"][2, 1])

    def test_prefix_invariance_and_stream_isolation(self):
        prob, count, replies = fixture()
        first = _run(prob, count, replies)
        # Replace the tail of just one stream. Every earlier decision and
        # all other streams, including the next stream, must stay identical.
        start = 256 + 81
        tail = slice(start, 512)
        replies[tail] ^= 1
        count[tail] = 8 - count[tail]
        prob[tail] = prob[tail, ::-1]
        other = _run(prob, count, replies)
        for key in first:
            with self.subTest(field=key):
                np.testing.assert_array_equal(first[key][:start], other[key][:start])
                np.testing.assert_array_equal(first[key][512:], other[key][512:])
        np.testing.assert_array_equal(first["risk"][start], other["risk"][start])
        self.assertTrue((first["risk"][tail, :2] != other["risk"][tail, :2]).any())

    def test_fixed_baselines_and_no_reuse_of_last_reply(self):
        prob, count, replies = fixture()
        h = _run(prob, count, replies)
        ref = _run(prob, count, replies, policy=static)
        for key in ref:
            with self.subTest(field=key):
                np.testing.assert_allclose(
                    h[key][:, [2, 3]], ref[key][:, [0, 2]], atol=1e-12, rtol=0
                )
        replies[:, [0, 1, 4]] ^= 1
        flipped = _run(prob, count, replies)
        for key in ("risk", "loss", "prior", "probe"):
            np.testing.assert_array_equal(h[key], flipped[key])
        np.testing.assert_array_equal(
            h["answer"][..., 2] ^ flipped["answer"][..., 2], 1
        )

    def test_reject_invalid_inputs_and_bad_callback(self):
        prob, count, _ = fixture()
        with self.assertRaisesRegex(ValueError, "probabilities"):
            infer(prob * 0.9, count, None)
        with self.assertRaisesRegex(ValueError, "counts"):
            infer(prob, count + 1, None)
        with self.assertRaisesRegex(ValueError, "binary"):
            infer(prob, count, lambda step, choice: np.full_like(choice, 2))
