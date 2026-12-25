"""Small, label-free examples for paired abstention and stability masks."""

import unittest

import numpy as np
from rtm_repair_memodaydory_axis_stability import routes, verify


def panel():
    weak = np.nextafter(0.25, 0.0)
    z = np.tile([0.0, 0.25, weak, 0.25, -0.5, 0.5, 0.5, 0.5, -0.25], (3, 1))
    p = np.tile([1.0, 1.0, 1.0, 0.25, -0.25, -0.5, 0.5, -weak, 0.25], (3, 1))
    o = np.zeros((*z.shape, 2), dtype=np.float64)
    o[0, :3] = [(0.25, -0.25), (0.6, weak), (0.1, -0.25)]
    o[1, 0] = (-0.4, 0.4)
    o[1, 1] = (-0.7, 0.1)
    z[1, 2] = 0.7
    # Pair 3 retains both bits while switching sources twice.
    o[1, 3] = (0.25, 0.0)
    o[2, 3] = (0.35, -0.25)
    # Abstention on a No pair, a second-bit flip, a lone opposite vote,
    # a new unsupported decision and abstention on a Yes pair.
    p[1, 4] = 0.0
    z[1, 5] = -0.5
    z[1, 6] = 0.0
    o[1, 6] = (-0.9, 0.0)
    p[1, 7] = 1.0
    z[1, 8] = 0.0
    return z, o, p


class AxisStability(unittest.TestCase):
    def test_boundaries_common_and_both_pair_filters(self):
        z, o, p = panel()
        raw = routes(z, o, p)
        self.assertEqual(set(raw), {"source", "early", "choices"})
        self.assertEqual(raw["source"].dtype, np.int8)
        self.assertEqual(raw["early"].dtype, np.bool_)
        self.assertEqual(raw["choices"].dtype, np.bool_)
        np.testing.assert_array_equal(
            raw["source"][0],
            [[1, 1], [1, 2], [0, 1], [3, 3], [3, 3], [3, 3], [3, 3], [0, 0], [3, 3]],
        )
        np.testing.assert_array_equal(
            raw["early"][0],
            [[1, 0], [1, 0], [0, 0], [1, 0], [0, 0], [0, 1], [1, 0], [0, 0], [1, 1]],
        )
        np.testing.assert_array_equal(raw["source"][:, 3], [[3, 3], [1, 2], [1, 1]])
        common = np.zeros((9, 2), dtype=bool)
        common[:2] = True
        common[2, 1] = True
        expected = np.stack([common] * 4)
        expected[1, [3, 4, 5, 6, 8]] = True
        expected[2, [3, 4, 8]] = True
        expected[3, 3] = True
        np.testing.assert_array_equal(raw["choices"], expected)
        self.assertFalse(raw["early"][raw["source"] == 0].any())
        self.assertTrue(verify(z, o, p, {**raw, "metadata": None}))

    def test_no_new_support_single_variant_and_permutations(self):
        z, o, p = panel()
        original = routes(z, o, p)
        for v in (1, 2):
            partial = routes(z[:v], o[:v], p[:v])
            self.assertTrue(verify(z[:v], o[:v], p[:v], partial))
            self.assertFalse((partial["choices"] & ~original["choices"][1]).any())
            if v == 1:
                for arm in (2, 3):
                    np.testing.assert_array_equal(
                        partial["choices"][arm], partial["choices"][1]
                    )
        order = [0, 2, 1, 2]
        other = routes(z[order], o[order], p[order])
        np.testing.assert_array_equal(other["choices"], original["choices"])
        swapped = routes(z, o[..., ::-1], np.where(z > 0, -p, p))
        reversed_pairs = routes(z[:, ::-1], o[:, ::-1], p[:, ::-1])
        for k in original:
            np.testing.assert_array_equal(swapped[k], original[k][..., ::-1])
            np.testing.assert_array_equal(reversed_pairs[k], original[k][:, ::-1])

    def test_sentinel_and_corruption(self):
        z, o, p = panel()
        for key, index in (
            ("source", (2, 3, 1)),
            ("early", (1, 8, 0)),
            ("choices", (3, 8, 0)),
            ("choices", (0, 2, 0)),
            ("choices", (2, 5, 0)),
        ):
            raw = routes(z, o, p)
            raw[key][index] ^= 1 if key == "source" else True
            with self.assertRaises(ValueError):
                verify(z, o, p, raw)
        raw = routes(z, o, p)
        for bad in (
            None,
            {},
            dict(raw, source=raw["source"].astype(np.uint8)),
            dict(raw, early=raw["early"][:1]),
            dict(raw, choices=raw["choices"].astype(np.int8)),
        ):
            with self.assertRaises(ValueError):
                verify(z, o, p, bad)

    def test_empty_and_invalid_inputs(self):
        z, o, p = panel()
        for args in (
            (z[:0], o[:0], p[:0]),
            (z[:, :0], o[:, :0], p[:, :0]),
            (z.astype(np.float32), o, p),
            (z, o[..., 0], p),
            (z, o, p[:, :2]),
            (z * np.nan, o, p),
            (z, o, p * np.nan),
        ):
            with self.assertRaises(ValueError):
                routes(*args)
            with self.assertRaises(ValueError):
                verify(*args, {})

    def test_every_episode_missing(self):
        z = np.zeros((1, 1))
        o = np.zeros((1, 1, 2))
        raw = routes(z, o, z)
        self.assertTrue(verify(z, o, z, raw))
        for values in raw.values():
            self.assertFalse(values.any())
