"""Synthetic checks for R7977 field contrasts and the single Holm family."""

import unittest

import numpy as np
import rtm_repair_memotransfergap_verify as v


def fixture():
    b = {"groups": np.full((2, 16, 5, 17, 7), 0.5)}
    c = {"groups": np.full((2, 16, 5, 4, 17, 7), 0.5)}
    x = {
        "pairs": np.array(
            [
                (0, a, 8, d)
                for a, d in zip([9, 14, 15, 16], [10, 11, 12, 13], strict=True)
            ]
        )
    }
    return b, c, x


class Gap(unittest.TestCase):
    def test_contribution_is_not_a_lead(self):
        b, c, x = fixture()
        b["groups"][..., 0, 0] = 0.625
        b["groups"][..., 16, 0] = 0.375
        b["groups"][..., 8, 0] = 0.75
        b["groups"][..., 13, 0] = 0.625
        result = v._replay(b, c)
        np.testing.assert_array_equal(
            result["summary"][0, 2, 3], [0.25, 0.125, -0.125, -0.25, 0.125]
        )
        np.testing.assert_array_equal(result["adjusted"][:, 2, :], 32 / 32768)
        np.testing.assert_array_equal(result["adjusted"][:, [0, 1, 3]], 1)
        np.testing.assert_array_equal(result["omit"], 0.125)
        v.verify(b, c, x, result)

    def test_order_and_marginalization(self):
        b, c, _ = fixture()
        b["groups"][0, ..., 9, 6] = 0.25
        b["groups"][0, ..., 11, 1] = 0.25
        b["groups"][1, 4, :, 16, 0] = 0.2
        c["groups"][1, :, :, 3, 15, 0] = 0.1
        result = v._replay(b, c)
        delta = result["summary"][..., 4]
        expected = np.zeros_like(delta)
        expected[0, 0, 0] = 0.25
        expected[0, 1, 1] = -0.25
        expected[1, 2, 3] = 0.3 / 16
        expected[1, 3, 2] = 0.1
        np.testing.assert_allclose(delta, expected)
        self.assertEqual(result["omit"][1, 4], 0)
        np.testing.assert_allclose(np.delete(result["omit"][1], 4), 0.3 / 15)

    def test_detects_corruption(self):
        b, c, x = fixture()
        y = v._replay(b, c)
        with self.assertRaisesRegex(AssertionError, "pairs"):
            v.verify(b, c, {"pairs": x["pairs"][::-1]}, y)
        with self.assertRaisesRegex(AssertionError, "adjusted"):
            v.verify(b, c, x, {**y, "adjusted": y["adjusted"] * 0.5})
