"""Synthetic bit streams and transfer rules for the mixture audit."""

import unittest

import numpy as np
import rtm_repair_fanout_predict as large
import rtm_repair_mixtrust_tune as tune
import rtm_repair_mixtrust_verify as audit
import rtm_repair_partial_filter as dense


class MixTrustTests(unittest.TestCase):
    def test_expert_replay_against_two_predecessors(self):
        rng = np.random.default_rng(51)
        seen = rng.integers(2, size=(2, 3, 50, 4), dtype=np.int8)
        flip = rng.integers(-1, 4, size=(5, 2, 3, 50), dtype=np.int8)
        reply = rng.integers(2, size=flip.shape, dtype=np.int8)
        prob, like = audit.experts(seen, flip, reply)
        original, scores = tune.experts.replay(seen, flip, reply)
        np.testing.assert_allclose(original, prob, atol=1e-12, rtol=0)
        np.testing.assert_allclose(scores, like, atol=1e-12, rtol=0)
        old = large.replay(seen, flip, reply, large.prior())[0][1]
        independent = dense.replay(seen, flip, reply)[0][2]
        for reset in (0, 1 / 64, 1 / 16, 1 / 4):
            weight, choices = audit.mix(prob, like, 0.3, reset)
            adaptive = tune.adaptive(scores, reset)
            np.testing.assert_allclose(weight[0], adaptive, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(choices[2], old)
            np.testing.assert_array_equal(choices[3], independent)
            for k, w in enumerate((adaptive, 0.3, 1, 0, 0.5)):
                np.testing.assert_array_equal(choices[k], tune.choose(original, w))

    def test_transcription_and_correction(self):
        rng = np.random.default_rng(65)
        seen = rng.integers(2, size=(1, 2, 53, 4), dtype=np.int8)
        flip = rng.integers(-1, 4, size=(5, 1, 2, 53), dtype=np.int8)
        reply = rng.integers(2, size=flip.shape, dtype=np.int8)

        def replay():
            prob, like = audit.experts(seen, flip, reply)
            return audit.mix(prob, like, 0.8, 1 / 16)

        weight, choice = replay()
        reply[..., 42] ^= 1
        wrong, bad = replay()
        np.testing.assert_array_equal(wrong[..., :43], weight[..., :43])
        np.testing.assert_array_equal(choice[..., :43, :], bad[..., :43, :])
        self.assertGreater(abs(wrong[0] - weight[0]).max(), 0.01)
        np.testing.assert_array_equal(wrong[1:], weight[1:])
        reply[..., 42] ^= 1
        fixed, restored = replay()
        np.testing.assert_array_equal(fixed, weight)
        np.testing.assert_array_equal(restored, choice)

    def test_bayes_and_ties(self):
        prob = np.zeros((2, 3, 2, 4))
        prob[0, ..., 0] = prob[1, ..., 1] = 1
        like = np.array([[0.2, 0.8, 0.5], [0.8, 0.2, 0.5]])
        weights, answers = audit.mix(prob, like, 0.5 - 1e-13, 0.25)
        second = 0.75 * 0.2 + 0.125
        third = 0.75 * (0.8 * second / (0.8 * second + 0.2 * (1 - second))) + 0.125
        np.testing.assert_allclose(weights[0], [0.5, second, third], atol=1e-14, rtol=0)
        np.testing.assert_array_equal(answers[0, :, 0], [0, 1, 0])
        np.testing.assert_array_equal(answers[1], 0)
        np.testing.assert_array_equal(answers[4], 0)
        with self.assertRaises(ValueError):
            audit.mix(prob, like, -0.01, 0.25)
        with self.assertRaises(ValueError):
            audit.mix(prob, like, 0.1, 1.5)

    def test_panel_specific_routes(self):
        w = tune.old.schedule(369)
        np.testing.assert_array_equal(audit._routes(w, False), w["route"])
        with self.assertRaises(ValueError):
            audit._routes(w, True)
        for f, path in np.ndindex(6, 12):
            a, b, _, d = w["events"][f, path]
            j = w["second"][f, path]
            w["route"][1, f, path, a:d] = (1, 0, 2, 3)
            w["newInput"][f, path] = j ^ 1
            w["route"][4, f, path, b:d, j] = j ^ 1
        np.testing.assert_array_equal(audit._routes(w, True), w["route"])
        with self.assertRaises(ValueError):
            audit._routes(w, False)
        w["route"][0, 0, 0, 40] = 4
        with self.assertRaises(AssertionError):
            audit._routes(w, True)


if __name__ == "__main__":
    unittest.main()
