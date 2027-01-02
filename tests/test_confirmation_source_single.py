import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_single as m


class SingleSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = json.loads(m.source.ref.DEST.read_text())
        cls.train = m.four.training(cls.parent)

    def test_actual_context_matching_and_no_future(self):
        rng = np.random.default_rng(5614)
        x = rng.normal(size=(3, m.base.run.N, 4, 8, 2))
        x[:, :, 0, 1::2] = x[:, :, 0, ::2]
        z = m.initial(x)
        np.testing.assert_array_equal(z[:, m.base.N == 0], 0.0)
        for j, (e, r) in enumerate(m.CONTEXT):
            i = 4 * e + 2 * r
            expected = x[:, m.base.BASE_SWITCH, 0, i] - x[:, :1, 0, i]
            np.testing.assert_array_equal(z[:, :, j], expected)
        x[:, :, 1:] = 1e4
        x[:, m.base.D == 1] = 1e6
        np.testing.assert_array_equal(z, m.initial(x))
        x[0, 0, 0, 1] += 1e-5
        with self.assertRaises(ArithmeticError):
            m.initial(x)

    def test_shared_head_uses_only_training_keys_with_registered_mass(self):
        x = np.random.default_rng(617).normal(size=(3, m.base.run.N, 4, 1))
        mass, success = self.train
        h = m.fit_head(x, self.train)
        z = x[..., 0][:, m.TRAIN]
        rms = np.sqrt(mass @ np.mean(z**2, axis=(0, 2)))
        y = np.log((success - 0.5) / (0.9 - success))
        beta = (mass * y) @ z.mean(axis=(0, 2)) / rms / (1 + 1e-8)
        self.assertAlmostEqual(h["rms"], rms)
        self.assertAlmostEqual(h["coef"][0], beta)
        x[:, ~m.TRAIN] = 1e4
        self.assertEqual(m.fit_head(x, self.train), h)

    def test_forecast_selects_only_actual_pair_and_first_answer(self):
        a = np.array([0.5, 0.8, 0.85, 0.65])
        p = m.forecast(a)
        for i, (e, r, q) in enumerate(m.source.BITS):
            self.assertEqual(p[0, i], 0.8 if e == r else 0.2)
            self.assertEqual(p[1, i], m.gate.combine(a[2 * e + r], e, r, q))
        np.testing.assert_array_equal(p[1], p[3])
        np.testing.assert_array_equal(p[2], p[1, np.arange(8) ^ 1])
        a[1] = 0.6
        index = np.flatnonzero(p[1] != m.forecast(a)[1])
        np.testing.assert_array_equal(index, [2, 3])

    def test_direct_count_replay_and_disabled(self):
        with np.load(m.source.DEST) as f:
            x = m.base.grid(m.base.run.read.orient(f["x"]).numpy())
        views = [x] * 6
        _, a, p = m.fit(views, self.train)
        _, original_a, original_p = m.four.fit(views, self.train, True)

        def copies(v):
            return np.repeat(v[:, None], 5, axis=1)

        args = list(map(copies, (a, p, original_a, original_p)))
        errors = m.replay(*args)
        self.assertEqual(errors["off"], 0.0)
        self.assertLess(errors["counts"], 1e-8)
        np.testing.assert_array_equal(a[-1], 0.7)
        args[1][m.NAMES.index("counts"), 0, 1, 2, 1, 3] += 1e-4
        with self.assertRaises(ArithmeticError):
            m.replay(*args)

    def test_gates_keep_prior_and_four_read_comparisons_distinct(self):
        mass, target = m.base.truth(self.parent)
        control = json.loads(m.CONTROL.read_text())
        prior = json.loads(m.four.sym.archive(5611).read_text())
        with np.load(m.CONTROL.with_suffix(".npz")) as f:
            p = f["qwen_prediction"]
        result = m.evaluate(
            p, mass, target, self.parent, prior["qwen"], control["qwen"]
        )
        self.assertTrue(result["improved"])
        self.assertTrue(result["transition"])
        self.assertFalse(result["pass"])
        self.assertFalse(result["anyIncreaseAtLeast001"])
        for cell in result["cells"]:
            self.assertGreater(cell["gain"], 0.0)
            for metric in ("addedChange", "falseMassChange", "missedMassChange"):
                self.assertAlmostEqual(cell["vsFour"][metric], 0.0)
        # Perturb two writers in opposite directions. Mean forecasts stay fixed.
        p[0, 0, :, :, 1::2] += 0.01
        p[0, 1, :, :, 1::2] -= 0.01
        result = m.evaluate(
            p, mass, target, self.parent, prior["qwen"], control["qwen"]
        )
        for cell in result["cells"]:
            self.assertAlmostEqual(cell["vsFour"]["addedChange"], 2 * 0.01**2 / 5)


if __name__ == "__main__":
    unittest.main()
