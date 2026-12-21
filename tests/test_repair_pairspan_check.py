"""Synthetic checks for pairing, signed projections, and late intervention."""

import unittest

import numpy as np
from rtm_repair_grounded_check import read as marker_read
from rtm_repair_pairspan_check import read


def _reference(pooled, order, labels, stage):
    """Use signed half differences in display order, without sorting histories."""

    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    x, y = unit(pooled[..., 0, :].astype(float)), pooled[..., 1, :].astype(float)
    variant = order[:, None, :, None] % 2
    values = []
    for j in (0, 1):
        if 17 <= stage < 21:
            past, goal = unit(y[:, :, :4]), unit(y[:, :, 4])
        else:
            use = 1 - j if 13 <= stage < 17 else j
            mean = (x[:, :, :4] * (variant == use)).sum(2, keepdims=True) / 2
            past = unit(y[:, :, :4] * mean)
            goal = unit(y[:, :, 4] * x[:, :, 4])
        signed = (variant == j) * labels[..., None] / 2
        center = (past * abs(signed)).sum(2)
        direction = (past * signed).sum(2)
        raw = ((goal - center) * direction).sum(-1) / np.square(direction).sum(-1)
        values.append(raw.clip(-1, 1))
    return np.stack(values, -1)


class PairSpanCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7317)
        route = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        rng.shuffle(route)
        slot = route @ [2, 1]
        first = rng.choice([-1, 1], size=(16, 2))
        support = rng.normal(size=(16, 4, 4, 6))
        self.data = {
            "index": route,
            "order": np.array([4 * k + rng.permutation(4) for k in slot]),
            "historyIndex": np.array(list(np.ndindex(8, 2, 2, 2))),
            "receipt": np.column_stack([first, -first]).ravel(),
            "beta": rng.normal(size=20) / 4,
            "gram": support @ support.swapaxes(-1, -2),
            "cross": np.einsum(
                "tcd,tcid->tci", rng.normal(size=(128, 4, 6)), support[slot]
            ),
        }
        self.h = rng.normal(size=(128, 2, 5, 9)).astype(np.float32)
        self.pooled = rng.normal(size=(128, 2, 5, 2, 9)).astype(np.float32)

    def test_all_stages_against_signed_display_projection(self):
        old = marker_read(self.data, self.h, np.zeros(9))
        result = read(self.data, self.h, self.pooled)
        for key in ("drop", "part", "case", "labels", "receipt"):
            np.testing.assert_array_equal(result[key], old[key])
        for stage, labels in enumerate(result["labels"]):
            pred = _reference(self.pooled, self.data["order"], labels, stage)
            signal = old["signal"][stage]
            extra = pred.mean(-1, keepdims=True) * (1 - abs(signal))
            if stage < 9:
                extra.fill(0)
            for key, expected in (
                ("learned", pred),
                ("extra", extra),
                ("signal", signal + extra),
            ):
                np.testing.assert_allclose(
                    result[key][stage], expected, rtol=0, atol=1e-12
                )
        self.assertEqual(result["learned"].shape, (23, 128, 2, 2))
        self.assertTrue((abs(result["learned"]) == 1).any())
        self.assertTrue((abs(result["signal"]) <= 1 + 1e-12).all())
        self.assertTrue(result["extra"][9].any())

    def test_permutation_and_local_reversal(self):
        old = read(self.data, self.h, self.pooled)
        order = [3, 0, 2, 1]
        data = {**self.data, "order": self.data["order"][:, order]}
        data["index"] = np.column_stack((data["index"], np.arange(128)))
        indices = order + [4]
        new = read(data, self.h[:, :, indices], self.pooled[:, :, indices])
        changed = data["index"][:, 0] == 2
        for key, original in old.items():
            permuted = original[..., order] if key == "labels" else original
            np.testing.assert_array_equal(new[key], permuted)
            np.testing.assert_array_equal(original[22], original[9])
            local = data["historyIndex"][:, 0] == 2 if key == "receipt" else changed
            np.testing.assert_allclose(original[21, local], original[10, local])
            np.testing.assert_allclose(original[21, ~local], original[9, ~local])

    def test_no_input_leak_to_output_only_or_other_display(self):
        old = read(self.data, self.h, self.pooled)
        self.pooled[:, 1, :4, 0, ::2] *= -1
        self.pooled[:, 1, 4, 0] *= -1
        new = read(self.data, self.h, self.pooled)
        for key in ("learned", "signal", "extra"):
            np.testing.assert_array_equal(old[key][:, :, 0], new[key][:, :, 0])
            np.testing.assert_array_equal(old[key][17:21], new[key][17:21])
        self.assertFalse(np.array_equal(old["learned"][9], new["learned"][9]))
        self.assertFalse(np.array_equal(old["learned"][13], new["learned"][13]))

    def test_degenerate_spans_and_invalid_pool(self):
        tied = read(self.data, self.h, np.ones_like(self.pooled))
        self.assertFalse(tied["learned"].any() or tied["extra"].any())
        for bad in (
            self.pooled.astype(float),
            self.pooled[..., :-1],
            self.pooled[:, :1],
        ):
            with self.assertRaises(ValueError):
                read(self.data, self.h, bad)
        for value in (0, 1e-14, np.nan, np.inf):
            invalid = self.pooled.copy()
            invalid[1, 1, 4, 0] = value
            with self.assertRaises(ValueError):
                read(self.data, self.h, invalid)
        orthogonal = self.pooled.copy()
        orthogonal[0, 0, 4] = np.eye(9)[:2]
        with self.assertRaises(ValueError):
            read(self.data, self.h, orthogonal)
