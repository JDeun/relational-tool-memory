"""Data alignment, intervention decoding and decision tests for R6328–6341."""

import unittest

import numpy as np
import rtm_repair_follow_score as score
from rtm_repair_follow_fit import features, prepare
from rtm_repair_follow_verify import enumerate_group
from test_repair_follow_oracle import exact_four


class TestFollow(unittest.TestCase):
    def test_past_and_future(self):
        for family, axis in np.ndindex(6, 2):
            inputs = []
            for stage in ("past", "probe", "target"):
                a, b = [
                    score.data.tools.call(family, axis, mode, stage) for mode in (0, 1)
                ]
                self.assertEqual(a[0], b[0])
                self.assertNotEqual(a[1], b[1])
                inputs.append(a[0])
                for mode, row in enumerate((a, b)):
                    before = np.array([1 - mode, 1 - mode])
                    decoded = score.probe.old.decode(
                        before, axis, row, np.array([a, b])
                    )
                    self.assertEqual(decoded[axis], mode)
                    self.assertEqual(decoded[1 - axis], 1 - mode)
            self.assertEqual(len(set(inputs)), 3)

    def test_only_prior_and_reply(self):
        law = np.ones((64, 2)) / 128
        cases = np.array(list(np.ndindex(2, 2)))
        z = score.ex.test(law)
        dev = score.ex.development(7, law, np.zeros(48, dtype=int), cases)
        z.update({k: v[None] for k, v in dev.items()})
        margin = np.full((48, 4, 64), -1.0)
        train, test = prepare(z, cases, margin, margin, 0)
        np.testing.assert_array_equal(
            train[2].numpy(), dev["flipped"][..., 0].flatten()
        )
        self.assertEqual(test[2], (4, 256, 4, 2))
        np.testing.assert_array_equal(test[1].numpy()[::2, 4], -1.0)
        np.testing.assert_array_equal(test[1].numpy()[1::2, 4], 1.0)
        z["flipped"] = ~z["flipped"]
        z["winner"] = 1 - z["winner"]
        z["testRows"][..., 3] ^= 1
        train2, test2 = prepare(z, cases, margin, margin, 0)
        np.testing.assert_array_equal(test[1].numpy(), test2[1].numpy())
        np.testing.assert_array_equal(train2[2].numpy(), 1 - train[2].numpy())
        with self.assertRaises(ValueError):
            features(np.ones(1), np.ones(1), np.zeros(1), np.zeros(31))

    def test_frequency_boundaries(self):
        counts = np.array([[32, 0, 0], [0, 32, 0], [0, 0, 32]])
        t = {"counts": counts, "conditional": np.array([[0, 0, 0], [0, 0.3, 1]])}
        z = np.repeat(np.arange(3), 32).reshape(1, 3, 32)
        cnt, switch, freq = score.priority.audits(z, t)
        np.testing.assert_array_equal(cnt[0], counts)
        np.testing.assert_array_equal(switch[0], [0, 0.3, 1])
        np.testing.assert_equal(freq[0], [[0, 0.5], [1, 0], [0.5, 1]])

    def test_independent_formula(self):
        rng = np.random.default_rng(6340)
        for _ in range(30):
            sel = rng.uniform(0.25, 0.6, 4)
            rest = 0.75 - sel
            joint = rng.uniform(0, 0.13)
            priority = rng.integers(3, size=(4, 2))
            exact = exact_four(sel, rest, joint, priority)
            many = enumerate_group(sel[None], rest[None], joint)
            self.assertAlmostEqual(exact, many(priority)[0], places=13)
            prob = np.stack(
                [
                    np.full(4, 0.25 + joint),
                    rest - joint,
                    sel - joint,
                    np.full(4, joint),
                ],
                -1,
            )
            reply = np.broadcast_to([[0, 0, 1, 1]], (4, 4))
            wrong = np.broadcast_to([[0, 1, 0, 1]], (4, 4))
            case = score.conditional(prob[None], reply[None], wrong[None])
            self.assertAlmostEqual(exact, score.value(case, priority)[0], places=13)

    def test_adoption(self):
        rate = np.full((1, 1, len(score.ARMS), 4), 0.6)
        rate[:, :, score.PRIMARY] = 0.63
        self.assertTrue(score.gates(rate).all())
        rate[:, :, 3] = 0.629
        self.assertFalse(score.gates(rate)[0, 0, 2])
        rate[:, :, 3, 0] = 0.64
        self.assertFalse(score.gates(rate)[0, 0, 3])
        rate[:, :, 3] = 0.6
        rate[:, :, -1] = 0.63
        self.assertFalse(score.gates(rate)[0, 0, 4])
        self.assertTrue(score.gates(rate)[0, 0, :4].all())
