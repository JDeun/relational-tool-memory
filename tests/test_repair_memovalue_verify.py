"""Two synthetic panels with hand-computed crossover and reliability outcomes."""

import unittest

import numpy as np
import rtm_repair_memovalue_policy as policy
import rtm_repair_memovalue_score as score
import rtm_repair_memovalue_verify as verify


def fixture():
    shape = (2, 2, 2, 32, 8, 2, 2)
    first = np.empty(shape, dtype=np.int8)
    first[:] = [[1, 1], [-1, -1]]
    last = first.swapaxes(-1, -2).copy()
    return {
        "joint": first.copy(),
        "first": first,
        "last": last,
        "repeat": first != last,
        "past": np.ones(shape),
        "rates": policy.RATES.copy(),
        "readers": np.asarray(policy.NAMES),
        "options": np.asarray(policy.OPTIONS),
    }


class MemoValueVerify(unittest.TestCase):
    def test_asymmetric_inputs_and_ties(self):
        z = fixture()
        rng = np.random.default_rng(7565)
        shape = z["joint"].shape
        z["joint"] = rng.integers(-1, 2, size=shape, dtype=np.int8)
        a = rng.integers(-3, 4, size=(*shape[:-1], 1))
        b = rng.integers(-3, 4, size=(*shape[:-2], 1, 2))
        z["first"] = np.broadcast_to(np.sign(a), shape)
        z["last"] = np.broadcast_to(np.sign(b), shape)
        z["past"] = 0.5 + 0.5 * np.sign(abs(a) - abs(b))
        z["repeat"] = z["first"] * z["last"] != 1
        verify.verify(z, score.evaluate(z))

    def test_independent_error_and_copy(self):
        z = fixture()
        # Mean error .19 per source, joint error .025, disagreement .33.
        y = verify.rebuild(z)
        np.testing.assert_allclose(y["baseline"], 0.81)
        np.testing.assert_array_equal(y["chosen"], 0)
        np.testing.assert_allclose(y["target"], 0.81)
        np.testing.assert_allclose(y["usage"], 0.33)
        np.testing.assert_allclose(y["selective"][..., 0], 0.975)
        np.testing.assert_allclose(y["selective"][..., 1], 0.942)
        np.testing.assert_allclose(y["selective"][..., 2], 0.876)
        np.testing.assert_allclose(y["slope"], -0.33)
        np.testing.assert_allclose(y["root"], 0.5)
        np.testing.assert_array_equal(y["adjusted"], 16 / 65536)
        np.testing.assert_array_equal(y["passed"], True)
        verify.verify(z, y)
        with self.assertRaises(AssertionError):
            verify.verify(z, dict(y, chosen=y["chosen"] + 1))
        with self.assertRaises(AssertionError):
            verify.verify(z, dict(y, root=np.zeros_like(y["root"])))

    def test_opposite_panel_determines_target(self):
        z = fixture()
        z["first"][0] *= -1
        z["joint"][0] *= -1
        z["last"][1] *= -1
        z["repeat"] = z["first"] != z["last"]
        y = verify.rebuild(z)
        # Panel 0 gives its highest score to the recent reading. Panel 1
        # chooses joint on a tie. Both choices transfer poorly.
        np.testing.assert_array_equal(y["chosen"][0], 0)
        np.testing.assert_array_equal(y["chosen"][1], 2)
        np.testing.assert_allclose(y["target"], 0.19)
        np.testing.assert_allclose(y["baseline"].max(-1), 0.81)
        np.testing.assert_allclose(y["usage"], 0.67)

    def test_increasing_flat_and_split_repeat(self):
        z = fixture()
        z["joint"] *= -1
        y = verify.rebuild(z)
        np.testing.assert_allclose(y["root"], (0.81 - 0.025) / 0.33)
        np.testing.assert_allclose(y["slope"], 0.33)
        self.assertFalse(y["passed"].any())
        z["past"].fill(0.5)
        split = verify.rebuild(z)
        np.testing.assert_allclose(split["slope"], 0.165)
        z["past"].fill(0)
        flat = verify.rebuild(z)
        np.testing.assert_array_equal(flat["root"], 0)
        np.testing.assert_array_equal(flat["slope"], 0)
        np.testing.assert_allclose(flat["selective"], 0.19)

    def test_nonindependent_styles_and_language(self):
        delta = np.zeros((2, 2, 2, 32, 8), dtype=np.int64)
        delta[0, ..., :4] = 10000
        delta[1, ..., :16, :] = 10000
        delta[1, ..., 16:, :] = -10000
        adjusted, passed = verify._test(delta)
        np.testing.assert_array_equal(adjusted[0], 16 / 65536)
        np.testing.assert_array_equal(adjusted[1], 1)
        self.assertFalse(passed.any())

    def test_invalid_repeat_or_choice(self):
        z = fixture()
        z["repeat"].flat[0] = True
        with self.assertRaises(ValueError):
            verify.rebuild(z)
        z = fixture()
        z["past"].flat[0] = 0.25
        with self.assertRaises(ValueError):
            verify.rebuild(z)
