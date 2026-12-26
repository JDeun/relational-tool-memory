import unittest

import numpy as np
import rtm_repair_memodaytenantflip_data as data
import rtm_repair_memodaytenantflip_extra as extra
import rtm_repair_memodaytenantflip_policy as policy
import rtm_repair_memodaytenantflip_score as score
import rtm_repair_memodaytenantflip_verify as verify


def fixture(invert=False):
    """Synthetic exact affine reader. Only the learned write can be inverted."""
    ep = extra.design()
    direction = np.empty((3, 2, 64), dtype=int)
    for p, t, i in np.ndindex(direction.shape):
        table = dict(ep["right"][p, t, i])
        direction[p, t, i] = 2 * table[ep["left"][t, i, 1]] - 1
    truth = data.labels()
    f = 2.0 * truth - 1.0
    base = f * 0.5
    obs = {
        "loc": np.array([[2.0, -1.0], [3.0, 1.0]]),
        "sd": np.array([[1.0, 2.0], [4.0, 0.5]]),
        "slopes": np.array([np.eye(2), -np.eye(2)]),
        "bias": np.array([[-0.5, 0.0], [0.5, 1.0]]),
    }
    fb = np.stack([f, base], -1)
    states = np.empty_like(fb)
    for lang in range(2):
        z = (fb[lang::2] - obs["bias"][lang]) * (-1) ** lang
        states[lang::2] = obs["loc"][lang] + z * obs["sd"][lang]
    learned = direction[..., None] * f * (-1 if invert else 1)
    simple = direction[..., None] * base
    raw = {
        "direction": direction,
        "base": base,
        "states": states,
        "fb": fb,
        "scores": np.stack([learned, simple], axis=2),
        "checks": np.zeros(4),
        "latency": np.ones((3, 2, 2, 32)),
        "general": np.zeros((24, 4)),
    }
    pol = policy.combine(ep, raw)
    counts = score.grade(pol, raw["general"], truth)
    return obs, ep, raw, pol, counts, truth


class TenantFlipTest(unittest.TestCase):
    def test_frozen_questions_and_prior_only_fit(self):
        meta, rebuilt = data.report()
        frozen = data.read(9075)
        self.assertEqual(frozen.keys(), rebuilt.keys())
        for key, array in rebuilt.items():
            if array.dtype.kind == "f":
                np.testing.assert_allclose(frozen[key], array, rtol=1e-10, atol=1e-10)
            else:
                np.testing.assert_array_equal(frozen[key], array, err_msg=key)
        self.assertEqual(
            meta["sources"][-3:], [data.PINS[n] for n in (9033, 9057, 9066)]
        )
        self.assertEqual(frozen["reports"].shape, (64, 4))
        self.assertEqual(len(set(frozen["reports"].flat)), 256)
        for key, expected in extra.design().items():
            np.testing.assert_array_equal(data.read(9076)[key], expected)

    def test_ridge_constant_feature_and_rejected_inputs(self):
        x = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
        y = np.array([[3.0, -1.0], [1.0, 3.0], [-1.0, 1.0]])
        mu, sd, w, b = data.fit(x, y)
        self.assertEqual(sd[0], 1.0)
        z = (x - mu) / sd
        np.testing.assert_allclose(
            w, np.linalg.solve(z.T @ z + 0.2 * np.eye(2), z.T @ (y - b))
        )
        np.testing.assert_array_equal(b, [1.0, 1.0])
        for bad_x, bad_y in ((x[:0], y[:0]), (x, y[:, :1]), (x * np.nan, y)):
            with self.assertRaises(ValueError):
                data.fit(bad_x, bad_y)

    def test_complementary_pairs_contamination_and_exact_recovery(self):
        args = fixture()
        _, ep, _, pol, counts, _ = args
        audit = verify.check(*args)
        self.assertTrue(audit["useful"])
        self.assertFalse(audit["unique"])
        self.assertTrue(audit["preserved"])
        np.testing.assert_array_equal(counts["hits"][:, 0], [256, 256, 256])
        np.testing.assert_array_equal(counts["both"][:, 0], [0, 0, 0])
        np.testing.assert_array_equal(counts["hits"][:, 1], [512, 256, 512])
        np.testing.assert_array_equal(counts["both"][:, 1], [256, 128, 256])
        np.testing.assert_array_equal(counts["damagedHits"][:, 1], [256, 0, 256])
        np.testing.assert_array_equal(audit["changedFromClean"][:, 1], [0, 256, 0])
        np.testing.assert_array_equal(pol["scores"][0], pol["scores"][2])
        np.testing.assert_array_equal(pol["damage"][::2].reshape(2, 16).sum(1), [8, 8])
        np.testing.assert_array_equal(
            policy.direction({**ep, "right": ep["right"][..., ::-1, :]}),
            pol["direction"],
        )

    def test_complementary_but_both_wrong(self):
        args = fixture(invert=True)
        counts = args[4]
        audit = verify.check(*args)
        self.assertEqual(counts["flipped"][0, 1], 256)
        self.assertEqual(counts["both"][0, 1], 0)
        self.assertEqual(audit["bothWrong"][0, 1], 256)
        self.assertFalse(audit["useful"])
        self.assertFalse(audit["unique"])

    def test_corrupt_join_replay_and_probes(self):
        args = fixture()
        _, ep, raw, pol, counts, _ = args
        duplicate = ep["right"].copy()
        duplicate[0, 0, 0, 0] = duplicate[0, 0, 0, 1]
        with self.assertRaises(ValueError):
            policy.direction({**ep, "right": duplicate})
        with self.assertRaises(ValueError):
            policy.combine(ep, {**raw, "checks": np.ones(4)})
        for record, key, index in (
            (raw, "states", (0, 0, 0)),
            (raw, "general", (0, 0)),
            (pol, "scores", (2, 1, 0, 0, 0)),
            (pol, "scores", (1, 3, 0, 0, 0)),
            (counts, "ci", (0, 0, 0)),
            (counts, "both", (0, 1)),
        ):
            with self.subTest(field=key, index=index):
                value = record[key][index]
                record[key][index] = value + 1
                with self.assertRaises(AssertionError):
                    verify.check(*args)
                record[key][index] = value
