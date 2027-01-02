"""R7640. Synthetic checks for two-view agreement and disagreement."""

import unittest

import numpy as np
import rtm_repair_memodisagree_verify as v


def _panel(gaps, width=2):
    # The two query vectors point to opposite ends of the first axis.
    # Unit-length memories can therefore realize any gap in [-2,2].
    x = np.zeros((32, 2, 2, 2, width))
    x[:, :, 1, 0, 0] = 1
    x[:, :, 1, 1, 0] = -1
    x[:, :, 0, :, 0] = np.asarray(gaps) / 2
    x[:, :, 0, :, 1] = np.sqrt(1 - x[:, :, 0, :, 0] ** 2)
    return x


def _oracle():
    vote = np.zeros((2, 32, 8, 4, 14), np.int8)
    for c, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for w, (left, right) in enumerate(np.ndindex(2, 2)):
            vote[:, :, c, w, :] = 1 if (lf ^ rf ^ left ^ right) == 0 else -1
    return vote


def _mixed():
    d = {"oldPhi": _panel([[1, -1], [1, -1]]), "testPhi": _panel([[-1, -1], [1, 1]], 3)}
    vote = _oracle()
    vote[0, ..., 0] *= -1
    vote[..., 1] *= -1
    vote[..., 3] = 0
    vote[..., 0, 4] *= -1
    vote[..., 3, 4] *= -1
    route = np.tile([True, True, False, True], (32, 1))
    y = {
        "usage": 0.75,
        "double": 0.25,
        "conditional": np.array(
            [
                [[1, 1, 1, 0, 1, 1, 1, 0.25], [0, 1, 1 / 3, 0, 0.5, 1, 0, 0.25]],
                [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1 / 3, 1, 0.5, 1, 0, 1]],
            ],
            float,
        ),
        "expected": np.array(
            [[0.25, 1, 0.5, 0, 0.625, 1, 0.25, 0.25], [1, 1, 0.5, 1, 0.625, 1, 0.25, 1]]
        ),
    }
    return d, {"vote": vote}, {"route": route}, y


class TestMemoDisagreeVerify(unittest.TestCase):
    def test_reversals_and_conditional_random_control(self):
        v.verify(*_mixed())

    def test_nonzero_tiny_signs_precede_multiplication(self):
        x = _panel([[1e-8, -1e-8], [1e-8, -1e-8]])
        # All product margins fall inside the R7626 tie threshold. The
        # R7638 per-side test still gives unambiguous matching signs.
        vote = np.zeros_like(_oracle())
        z, y = v.recount({"oldPhi": x, "testPhi": x}, {"vote": vote})
        np.testing.assert_array_equal(z["route"], False)
        np.testing.assert_array_equal(y["conditional"][:, 1], 0)
        np.testing.assert_array_equal(
            y["expected"], np.tile([1, 0.5, 0.5, 0.5, 1, 1, 1, 0.5], (2, 1))
        )

    def test_one_side_tied_or_both_views_tied(self):
        old = _panel([[1e-12, -1e-12], [1, -1]])
        new = _panel([[1e-12, 1.1e-12], [1, -1]])
        z, y = v.recount({"oldPhi": old, "testPhi": new}, {"vote": _oracle()})
        np.testing.assert_array_equal(z["route"], True)
        self.assertEqual(float(y["double"]), 0)
        self.assertEqual(float(y["usage"]), 1)
        np.testing.assert_array_equal(y["conditional"][:, 0], 0)
        np.testing.assert_array_equal(y["expected"], 1)

    def test_wrong_but_consistent_sign_is_accepted(self):
        x = _panel([[-1, 1], [1, -1]])
        vote = _oracle()
        vote[..., 4:6] *= -1
        z, y = v.recount({"oldPhi": x, "testPhi": x}, {"vote": vote})
        self.assertFalse(z["route"].any())
        np.testing.assert_array_equal(
            y["expected"], np.tile([0, 0, 0, 1, 0, 0, 0, 0], (2, 1))
        )

    def test_reject_changed_scores_and_assignments(self):
        d, x, z, y = _mixed()
        with self.assertRaises(AssertionError):
            v.verify(d, x, {"route": ~z["route"]}, y)
        for key, value in y.items():
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(d, x, z, {**y, key: value + 0.001})
        x["vote"][0, 0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            v.verify(d, x, z, y)
