import unittest

import numpy as np
import rtm_regex_alert_score as s


class TestAlertScore(unittest.TestCase):
    def test_enumerate_information(self):
        rng = np.random.default_rng(685)
        prior = rng.dirichlet([1.0, 1.0, 1.0], size=(2, 6))
        post = rng.uniform(0.05, 0.95, size=(2, 6, 2))
        actions = np.arange(12).reshape(2, 6) % 3
        answers = np.tile(s.task.PAIRS, (6, 1, 1))
        given = s.probes.route(actions, answers)
        law = rng.dirichlet([0.4, 1.0, 2.0], size=6)
        f, costs, price = s.evaluate(prior, post, actions, given, answers, answers, law)
        self.assertEqual(f.shape, (2, 5, 6, 3, 2))
        for i, k, n in np.ndindex(2, 5, 6):
            action = actions[i, n] if k in (0, 4) else k - 1
            e, t, c = prior[i, n]
            err, perm = post[i, n] if k != 4 else (e / (e + t), c / (t + c))
            if action == 0:
                expected = np.tile([t + c, c], (3, 1))
            elif action == 1:
                expected = np.array([[0.0, 0.0], [1.0, perm], [1.0, perm]])
            else:
                expected = np.array([[1 - err, 0.0], [1 - err, 0.0], [1.0, 1.0]])
            fee = 0.04 if action else 0
            self.assertAlmostEqual(price[i, k, n], fee)
            np.testing.assert_allclose(f[i, k, n], expected, atol=1e-12, rtol=0)
            self.assertAlmostEqual(
                costs[i, k, n],
                sum(
                    w * np.square(a - b).mean()
                    for a, b, w in zip(answers[n], expected, law[n], strict=True)
                )
                + fee,
            )
        broken = given.copy()
        broken[0, 1, 0] ^= 1
        with self.assertRaises(ValueError):
            s.evaluate(prior, post, actions, broken, answers, answers, law)

    def test_separate_thresholds(self):
        loss = np.full((2, 3, 8, 5, 64), 0.002)
        loss[:, :, 0, 0] = 0
        for j, (a, r) in enumerate(((7, 0), (0, 2), (0, 4))):
            loss[0, j, a, r] = 0.0009
        out = s.analyze(loss)
        for j, name in enumerate(("architecture", "choice", "update")):
            expected = np.ones((2, 3), bool)
            expected[0, j] = False
            np.testing.assert_array_equal(out[name], expected)
            np.testing.assert_array_equal(out["se"], 0)

    def test_recorded_expectations_and_groups(self):
        with np.load(s.DEST.with_suffix(".npz")) as v:
            self.assertEqual(v["mask"].sum(), 1548)
            self.assertEqual(v["forecast"].shape, (2, 3, 8, 5, 2048, 3, 2))
            expected = np.square(v["forecast"] - v["truth"]).sum(-1) / 2
            risk = np.einsum("...ij,ij->...i", expected, v["law"]) + v["price"]
            np.testing.assert_allclose(risk, v["loss"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                risk[..., v["mask"]].mean(-1), v["novel"], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                risk.reshape(*risk.shape[:-1], 4, 512).mean(-1),
                v["family"],
                atol=1e-12,
                rtol=0,
            )
            diff = risk[1, 1, 7, 0] - risk[1, 1, 0, 0]
            se = (
                sum(np.var(part, ddof=1) / 512 for part in np.split(diff, 4))
            ) ** 0.5 / 4
            self.assertAlmostEqual(v["se"][1, 1, 7, 0], se)
            np.testing.assert_array_equal(
                v["price"][:, :, :, 0], v["price"][:, :, :, -1]
            )
            self.assertEqual(v["price"][:, :, :, 1].max(), 0)
            self.assertEqual(v["price"][:, :, :, 2:4].min(), 0.04)
            np.testing.assert_array_equal(
                v["truth"], np.tile([[0, 0], [1, 0], [1, 1]], (2048, 1, 1))
            )
