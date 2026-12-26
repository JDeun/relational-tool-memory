"""Synthetic paired logits for R7635."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoodd_policy as p


def fixture():
    x = {"vote": np.zeros((2, 32, 8, 4, 14), np.int8)}
    raw = [
        {"logits": np.zeros((4, 4, 4, 512, 2)), "dot": np.zeros((4, 512))}
        for _ in range(2)
    ]
    return x, raw


class OddPolicy(unittest.TestCase):
    def test_only_cross_term_survives(self):
        rng = np.random.default_rng(7635)
        offset, left, right, both = rng.integers(-100, 100, (4, 4, 4, 512, 2))

        def render(cross):
            return np.stack(
                [
                    offset + a * left + b * right + a * b * cross
                    for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))
                ],
                axis=2,
            ).astype(np.float32)

        x = render(both)
        np.testing.assert_array_equal(p.contrast(x), both)
        np.testing.assert_array_equal(p.contrast(render(0)), 0)
        for perm in ([2, 3, 0, 1], [1, 0, 3, 2]):
            np.testing.assert_array_equal(p.contrast(x[:, :, perm]), -both)
        np.testing.assert_array_equal(p.contrast(x[:, :, ::-1]), both)

    def test_method_order_display_sign_and_ties(self):
        x, raw = fixture()
        rng = np.random.default_rng(112)
        x["vote"][:] = rng.integers(-1, 2, x["vote"].shape)
        r = raw[1]
        item, context, world = 28, 6, 3
        row = 16 * item + 2 * context
        # Change B on the reversed presentation. A quarter of this change
        # should be positive on the ++ branch and negative on +-.
        r["logits"][world, 0, 0, row + 1, 1] = 8
        r["logits"][world, 1, 1, row + 1, 1] = 12
        r["logits"][world, 2, 2, row, 0] = 4e-12
        r["logits"][world, 3, 3, row, 0] = 8e-12
        r["dot"][world, row : row + 2] = [1, 4]
        z = p.policy(x, raw)
        self.assertEqual(z["vote"].dtype, np.int8)
        self.assertEqual(z["vote"].shape, (2, 32, 8, 4, 11))
        np.testing.assert_array_equal(
            z["vote"][..., [1, 2, 3, 6, 7, 8]], x["vote"][..., [0, 1, 8, 3, 4, 5]]
        )
        new = z["vote"][..., [0, 4, 5, 9, 10]]
        self.assertEqual(np.count_nonzero(new), 4)
        np.testing.assert_array_equal(new[1, item, context, world], [1, -1, -1, 0, 1])
        np.testing.assert_array_equal(
            z["margins"][1, item, context, world], [2, -3, -1e-12, 2e-12, -6]
        )

    def test_invalid_and_report(self):
        x, raw = fixture()
        with (
            patch.object(p, "PINS", {7626: "x", 7633: "a", 7634: "b"}),
            patch.object(p.io, "load", side_effect=[x, *raw]),
        ):
            meta, z = p.report()
        self.assertEqual(meta["sources"], ["x", "a", "b"])
        np.testing.assert_array_equal(z["vote"], 0)
        x["vote"].flat[0] = 2
        with self.assertRaises(ValueError):
            p.policy(x, raw)
        x["vote"].fill(0)
        raw[0]["dot"][0, 0] = np.inf
        with self.assertRaises(ValueError):
            p.policy(x, raw)
        with self.assertRaises(ValueError):
            p.policy(x, raw[:1])
