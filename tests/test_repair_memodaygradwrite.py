import unittest

import numpy as np
import rtm_repair_memodaygradwrite_data as data
import rtm_repair_memodaygradwrite_extra as extra
import rtm_repair_memodaygradwrite_fit as fit
import rtm_repair_memodaygradwrite_policy as policy
import rtm_repair_memodaygradwrite_score as score
import rtm_repair_memodaygradwrite_verify as verify


def fixture():
    """Three synthetic features, an imperfect initial writer and known counterfactuals."""
    rng = np.random.default_rng(1109)
    obs = {
        "train_sign": rng.choice([-1, 1], size=(64, 4)),
        "loc": rng.normal(size=(2, 3)),
        "sd": rng.uniform(0.4, 2, size=(2, 3)),
        "slopes": rng.normal(size=(2, 3, 2)),
        "bias": rng.normal(size=(2, 2)),
    }
    ep = extra.design()
    signs = policy.direction(ep)
    truth = data.labels()
    right = 2 * truth - 1
    raw = {
        "checks": np.zeros(4),
        "latency": np.ones((3, 32)),
        "direction": signs,
        "initial": np.stack([right, -right]),
        "adapted": np.stack([-right, right]),
        "train_initial": rng.normal(size=(2, 64, 4)),
        "train_jac": rng.normal(size=(2, 64, 4)),
    }
    raw["train_jac"][0, 0, 0] = 0
    raw["train_numeric"] = raw["train_jac"][:, :2].copy()
    for name in ("train_", ""):
        z = rng.normal(size=(64, 4, 3))
        lang = np.arange(64) % 2
        raw[name + "states"] = obs["loc"][lang, None] + z * obs["sd"][lang, None]
        raw[name + "fb"] = z @ obs["slopes"][lang] + obs["bias"][lang, None]
        raw[name + "base"] = rng.normal(size=(64, 4))
    raw["step"] = fit.solve(
        obs, raw["train_states"], raw["train_initial"], raw["train_jac"]
    )
    late = raw["train_base"] + fit.initial(raw["train_fb"])
    raw["control"] = fit.solve(obs, raw["train_states"], late, np.ones_like(late))
    return obs, ep, raw, policy.replay(obs, ep, raw), truth


class GradWriteTest(unittest.TestCase):
    def test_sources_are_frozen_and_disjoint(self):
        for n, module in ((9086, data), (9087, extra)):
            _, rebuilt = module.report()
            frozen = data.read(n)
            self.assertEqual(set(frozen), set(rebuilt))
            for key in frozen:
                np.testing.assert_array_equal(frozen[key], rebuilt[key], err_msg=key)
        obs = data.read(9086)
        self.assertTrue(set(obs["reports"].flat).isdisjoint(obs["train_reports"].flat))
        self.assertTrue(set(obs["questions"]).isdisjoint(obs["train_questions"]))
        np.testing.assert_array_equal(obs["train_sign"], 2 * data.dev.labels() - 1)
        self.assertEqual(obs["reports"].shape, (64, 4))

    def test_both_fits_satisfy_small_primal_equations(self):
        obs, _, raw, _, _ = fixture()
        self.assertFalse(np.allclose(raw["step"], raw["control"]))
        for lang in (0, 1):
            rows = slice(lang, None, 2)
            centered = (raw["train_states"][rows] - obs["loc"][lang]) / obs["sd"][lang]
            x = np.column_stack([centered.reshape(128, 3), np.full(128, 10.0)])
            for key in ("step", "control"):
                gram = np.eye(8) * 102.4
                rhs = np.zeros(8)
                for i, sign in enumerate((-1, 1)):
                    if key == "step":
                        jac = raw["train_jac"][i, rows].reshape(128, 1)
                        current = raw["train_initial"][i, rows]
                    else:
                        jac = 1
                        f, b = raw["train_fb"][rows].transpose(2, 0, 1)
                        current = raw["train_base"][rows] + sign * f - b
                    design = np.hstack([sign * x, -x]) * jac
                    gram += design.T @ design
                    rhs += design.T @ (sign * obs["train_sign"][rows] - current).ravel()
                actual = raw[key][lang].ravel()
                np.testing.assert_allclose(gram @ actual, rhs, atol=1e-8, rtol=1e-10)
                np.testing.assert_allclose(
                    actual, np.linalg.solve(gram, rhs), atol=1e-10
                )

    def test_both_directions_and_recovered_actions(self):
        obs, ep, raw, pol, truth = fixture()
        f, b = raw["fb"].transpose(2, 0, 1)
        np.testing.assert_allclose(fit.initial(raw["fb"]), np.stack([-f - b, f - b]))
        for arm, key in ((3, "step"), (4, "control")):
            for i in range(64):
                lang = i % 2
                z = (raw["states"][i] - obs["loc"][lang]) / obs["sd"][lang]
                theta = raw[key][lang]
                df, db = (z @ theta[:, :-1].T + 10 * theta[:, -1]).T
                sign = pol["direction"][:, :, i, None]
                expected = raw["base"][i] + sign * (f[i] + df) - b[i] - db
                np.testing.assert_allclose(
                    pol["scores"][:, arm, :, i], expected, atol=1e-10
                )
        counts = score.grade(raw, pol, truth)
        check = verify.check(obs, ep, raw, pol, counts, truth)
        self.assertTrue(check["useful"])
        self.assertTrue(check["unique"])
        self.assertLess(check["ridgeResidual"].max(), 1e-8)
        np.testing.assert_array_equal(counts["hits"][:, 0], [256, 256, 256])
        np.testing.assert_array_equal(counts["hits"][:, 1], [512, 256, 512])
        np.testing.assert_array_equal(counts["flipped"][:, 2], [256, 256, 256])
        np.testing.assert_array_equal(counts["both"][:, 2], [0, 128, 0])
        np.testing.assert_array_equal(pol["scores"][0], pol["scores"][2])

    def test_gradient_bound_and_minimum_gain(self):
        obs, ep, raw, pol, truth = fixture()
        for error, ok in ((0.02, True), (np.nextafter(0.02, np.inf), False)):
            raw["train_numeric"][0, 0, 0] = error
            counts = score.grade(raw, pol, truth)
            check = verify.check(obs, ep, raw, pol, counts, truth)
            for key in ("derivative", "useful", "unique"):
                self.assertEqual(check[key], ok)
        raw["train_numeric"][0, 0, 0] = 0
        # Spread seven and then eight improvements over separate policy clusters.
        for n in (7, 8):
            raw["initial"] = raw["adapted"].copy()
            raw["initial"][0, : 2 * n : 2, 0] *= -1
            pol = policy.replay(obs, ep, raw)
            counts = score.grade(raw, pol, truth)
            self.assertEqual(counts["hits"][0, 1] - counts["hits"][0, 2], n)
            self.assertGreater(counts["ci"][0, 2, 0], 0)
            self.assertEqual(counts["useful"], n >= 8)

    def test_reject_corrupt_fits_and_replay(self):
        obs, ep, raw, pol, truth = fixture()
        counts = score.grade(raw, pol, truth)
        for key in ("step", "control"):
            bad = raw[key].copy()
            bad[0, 1, -1] += 1
            changed = {**raw, key: bad}
            with self.assertRaises(AssertionError):
                policy.replay(obs, ep, changed)
            with self.assertRaises(ValueError):
                verify.check(obs, ep, changed, pol, counts, truth)
        with self.assertRaises(ValueError):
            fit.solve(
                obs,
                raw["train_states"],
                raw["train_initial"],
                raw["train_jac"] * np.nan,
            )
        pol["scores"][2, 1, 0, 0, 0] += 0.125
        self.assertFalse(score.grade(raw, pol, truth)["useful"])
        with self.assertRaises(AssertionError):
            verify.check(obs, ep, raw, pol, counts, truth)
