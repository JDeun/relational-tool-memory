"""Small synthetic states for the signed readouts and affine reflection."""

import unittest

import numpy as np
import rtm_repair_memodayreflect_fit as fit
import rtm_repair_memodayreflect_linear as linear
import rtm_repair_memodayreflect_normal as normal


def example():
    rng = np.random.default_rng(9117)
    labels = rng.integers(2, size=(2, 64, 4))
    # Nonzero, opposite intercepts expose origin-centered reflections.
    labels[0, ::2] = [1, 0, 1, 1]
    labels[0, 1::2] = [0, 1, 0, 0]
    train = {}
    for name in ("a16", "a17", "b16", "b17", "bminus"):
        y = 2 * labels[int(name.startswith("b"))] - 1
        x = rng.normal(size=(64, 4, 5))
        x[..., 0] += -y if name == "bminus" else y
        x[..., -1] = 7
        x[1::2] = x[1::2] * [5, 0.25, 3, 1, 1] - 8
        train[name] = x
    return {"labels": labels}, train


class ReflectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs, cls.train = example()
        cls.x = cls.train["a16"]
        cls.y = 2 * cls.obs["labels"][0] - 1
        cls.axis = linear.fit(cls.x, cls.y, "axis")
        cls.heads = fit.heads(cls.obs, cls.train)

    def test_language_standardization_and_primal_ridge(self):
        prediction = linear.predict(self.x, self.axis, "axis")
        for lang in (0, 1):
            x = self.x[lang::2].reshape(-1, 5)
            y = self.y[lang::2].ravel()
            loc, sd = x.mean(0), x.std(0)
            sd[-1] = 1
            z = (x - loc) / sd
            w = np.linalg.solve(z.T @ z + 0.5 * np.eye(5), z.T @ (y - y.mean()))
            np.testing.assert_allclose(self.axis["axis_loc"][lang], loc)
            np.testing.assert_allclose(self.axis["axis_sd"][lang], sd)
            np.testing.assert_allclose(self.axis["axis_w"][lang], w, atol=1e-10)
            self.assertEqual(self.axis["axis_bias"][lang], y.mean())
            np.testing.assert_allclose(
                prediction[lang::2].ravel(), z @ w + y.mean(), atol=1e-10
            )

    def test_reflection_negates_score_and_is_an_involution(self):
        x = self.train["b16"]
        before = x.copy()
        delta = linear.shift(x, self.axis)
        moved = x + delta
        score = linear.predict(x, self.axis, "axis")
        np.testing.assert_allclose(
            linear.predict(moved, self.axis, "axis"), -score, atol=1e-10
        )
        np.testing.assert_allclose(
            moved + linear.shift(moved, self.axis), x, atol=1e-10
        )
        np.testing.assert_allclose(
            linear.shift(x + delta / 2, self.axis), 0, atol=1e-10
        )
        np.testing.assert_array_equal(moved[..., -1], x[..., -1])
        np.testing.assert_array_equal(x, before)
        # Reflection preserves distances in standardized coordinates.
        sd = self.axis["axis_sd"][np.arange(len(x)) % 2]
        for i, j in ((0, 1), (2, 3)):
            np.testing.assert_allclose(
                np.linalg.norm((moved[:, i] - moved[:, j]) / sd, axis=1),
                np.linalg.norm((x[:, i] - x[:, j]) / sd, axis=1),
                atol=1e-10,
            )

    def test_duplicate_half_weight_rows_leave_readout_unchanged(self):
        twice = linear.fit(
            np.repeat(self.x, 2, axis=1), np.repeat(self.y, 2, axis=1), "axis", copies=2
        )
        for name, expected in self.axis.items():
            np.testing.assert_allclose(twice[name], expected, atol=1e-10)

    def test_all_heads_and_corrupted_coefficients(self):
        names = ("axis", "internal", "bypass", "f16", "f17", "joint")
        suffixes = ("loc", "sd", "w", "bias")
        self.assertEqual(set(self.heads), {f"{n}_{s}" for n in names for s in suffixes})
        normal.check(self.obs, self.train, self.heads)
        for name in names:
            for suffix in suffixes:
                key = f"{name}_{suffix}"
                with self.subTest(parameter=key):
                    altered = self.heads[key].copy()
                    altered.flat[altered.size // 2] += 0.125
                    with self.assertRaises(ValueError):
                        normal.check(self.obs, self.train, self.heads | {key: altered})

    def test_modified_negative_states_affect_only_the_internal_reader(self):
        changed = self.train["bminus"].copy()
        changed[..., 0] += 2
        other = fit.heads(self.obs, self.train | {"bminus": changed})
        for key in self.heads:
            if not key.startswith("internal_"):
                np.testing.assert_array_equal(other[key], self.heads[key])
        self.assertFalse(np.allclose(other["internal_w"], self.heads["internal_w"]))

    def test_constant_states_cannot_supply_an_axis(self):
        with self.assertRaises(ValueError):
            linear.fit(np.ones_like(self.x), self.y, "axis")
