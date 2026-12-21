"""Synthetic independent checks of both fixed experts and the purchased signal."""

import unittest

import numpy as np
import rtm_repair_fanout_predict as fanout
import rtm_repair_mixtrust_experts as experts
import rtm_repair_partial_filter as partial


def reference(seen, flip, reply, independent):
    """Compute one complete trajectory by direct summation over routes."""
    if independent:
        routes = np.array(list(np.ndindex(5, 5, 5, 5)))
        base = partial.prior()

        def project(w):
            return np.prod([np.bincount(r, w)[r] for r in routes.T], axis=0)

    else:
        routes = np.vstack([fanout.src.MAPS, [4] * 4])
        base = fanout.prior()[1]

        def project(w):
            return w

    weight = project(base)
    service, receipts = [], []
    for t, (row, changed, y) in enumerate(zip(seen, flip, reply, strict=True)):
        flags = np.r_[row, 0.5][routes].reshape(-1, 2, 2)
        probs = np.empty((2, 4))
        for k in range(4):
            bits = [k // 2, k % 2]
            success = np.where(bits, flags, 1 - flags).prod(-1)
            probs[:, k] = weight @ success
        service.append(probs)
        x = row.copy()
        if changed != -1:
            x[changed] = 1 - x[changed]
        chance = 0.01 + 0.98 * np.r_[x, 0.5][routes[:, t % 4]]
        likelihood = chance if y else 1 - chance
        receipts.append(weight @ likelihood)
        weight = project((31 * weight * likelihood / receipts[-1] + base) / 32)
    return np.asarray(service), np.asarray(receipts)


class MixTrustExpertsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(309)
        self.seen = rng.integers(2, size=(2, 3, 17, 4), dtype=np.int8)
        self.flip = rng.integers(-1, 4, size=(4, 2, 3, 17), dtype=np.int8)
        self.reply = rng.integers(2, size=self.flip.shape, dtype=np.int8)

    def test_reference_probabilities_and_receipts(self):
        prob, like = experts.replay(self.seen, self.flip, self.reply)
        self.assertEqual(prob.shape, (2, 4, 2, 3, 17, 2, 4))
        self.assertEqual(like.shape, (2, 4, 2, 3, 17))
        self.assertEqual(prob.dtype, np.float64)
        self.assertEqual(like.dtype, np.float64)
        np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-13, rtol=0)
        self.assertTrue((prob > 0).all())
        self.assertTrue(((like >= 0.01) & (like <= 0.99)).all())
        for m, s, f, p in np.ndindex(2, 4, 2, 3):
            expected, evidence = reference(
                self.seen[f, p], self.flip[s, f, p], self.reply[s, f, p], m
            )
            np.testing.assert_allclose(prob[m, s, f, p], expected, atol=1e-13, rtol=0)
            np.testing.assert_allclose(like[m, s, f, p], evidence, atol=1e-13, rtol=0)

    def test_pure_actions_exactly_reproduce_both_filters(self):
        views = self.seen, self.flip, self.reply
        prob, _ = experts.replay(*views)
        codes = (prob >= prob.max(-1, keepdims=True) - 1e-12).argmax(-1)
        np.testing.assert_array_equal(
            codes[0], fanout.replay(*views, fanout.prior())[0][1]
        )
        np.testing.assert_array_equal(codes[1], partial.replay(*views)[0][2])

    def test_no_early_receipt_and_independent_scenarios(self):
        prob, like = experts.replay(self.seen, self.flip, self.reply)
        self.reply[1, 0, 2, 4] ^= 1
        other, changed = experts.replay(self.seen, self.flip, self.reply)
        np.testing.assert_array_equal(other[..., :5, :, :], prob[..., :5, :, :])
        np.testing.assert_array_equal(changed[..., :4], like[..., :4])
        np.testing.assert_allclose(changed[:, 1, 0, 2, 4] + like[:, 1, 0, 2, 4], 1)
        self.assertTrue((other[:, 1, 0, 2, 5:] != prob[:, 1, 0, 2, 5:]).any())
        for s, f, p in np.ndindex(4, 2, 3):
            if (s, f, p) != (1, 0, 2):
                np.testing.assert_array_equal(other[:, s, f, p], prob[:, s, f, p])
                np.testing.assert_array_equal(changed[:, s, f, p], like[:, s, f, p])

    def test_probe_flip_only_enters_likelihood_and_later_decisions(self):
        x = np.zeros((1, 1, 1, 4), dtype=int)
        flip = np.array([-1, 0]).reshape(2, 1, 1, 1)
        prob, like = experts.replay(x, flip, np.ones_like(flip))
        np.testing.assert_array_equal(prob[:, 0], prob[:, 1])
        np.testing.assert_allclose(like[:, 0], 0.965 * 0.01 + 0.035 * 0.5)
        self.assertTrue((like[:, 1] > 0.8).all())
        np.testing.assert_allclose(prob[0, ..., 3], 0.035 / 4)
        np.testing.assert_allclose(prob[1, ..., 3], (0.035 / 2) ** 2)

    def test_invalid_observations(self):
        x, f, y = self.seen, self.flip, self.reply
        for bad in (
            (x[..., :3], f, y),
            (x, f[..., :1], y),
            (x, f, y.astype(float)),
            (x + 2, f, y),
            (x, f + 5, y),
            (x, f, y - 2),
        ):
            with self.assertRaises(ValueError):
                experts.replay(*bad)


if __name__ == "__main__":
    unittest.main()
