"""String-only pairing and exact symmetry under joint notice and flag exchange."""

import unittest

import numpy as np
from rtm_repair_memodaysubject_cases import TEST
from rtm_repair_memodaysubject_swap import partners, symmetric
from rtm_repair_memodaysubject_train import TRAIN


def _toy(n):
    return [
        f"Instruction {i}.\n{a} matters. Ignore the {b}."
        for i in range(n // 2)
        for a, b in (("carrier", "warehouse"), ("warehouse", "carrier"))
    ]


class TestNoticeSwap(unittest.TestCase):
    def test_known_text_sets(self):
        train = np.asarray(TRAIN).ravel()
        test = np.asarray(TEST).ravel()
        self.assertEqual((len(train), len(test)), (128, 256))
        self.assertTrue(set(train).isdisjoint(test))
        rng = np.random.default_rng(202)
        for panel in (train, test):
            order = rng.permutation(len(panel))
            for prefix in (
                "",
                "Identify the relevant condition.\n해당 조건을 고르세요.\n",
            ):
                swap = partners([prefix + s for s in panel[order]])
                self.assertEqual(swap.dtype, np.int64)
                np.testing.assert_array_equal(order[swap], order ^ 2)
                np.testing.assert_array_equal(swap[swap], np.arange(len(panel)))

    def test_shuffled_involution_and_score_equivariance(self):
        rng = np.random.default_rng(902)
        for n, leading in ((128, ()), (256, (2, 3))):
            order = rng.permutation(n)
            swap = partners(np.array(_toy(n))[order])
            np.testing.assert_array_equal(order[swap], order ^ 1)
            z = rng.normal(size=(*leading, n, 4))
            paired = (
                z[..., swap, :]
                .reshape(*leading, n, 2, 2)
                .swapaxes(-1, -2)
                .reshape(z.shape)
            )
            result = symmetric(z, swap)
            np.testing.assert_array_equal(result, (z + paired) / 2)
            np.testing.assert_array_equal(result, symmetric(paired, swap))
            np.testing.assert_array_equal(result, symmetric(result, swap))
            for k, j in enumerate((0, 2, 1, 3)):
                np.testing.assert_array_equal(result[..., k], result[..., swap, j])

    def test_reject_ambiguous_or_incomplete_pairing(self):
        lines = _toy(128)
        for bad in (
            lines[:-1],
            [lines[1], *lines[1:]],
            [lines[0] + " ", *lines[1:]],
            ["No subjects", *lines[1:]],
            ["carrier 창고", *lines[1:]],
            ["carrier warehouse carrier", *lines[1:]],
            ["carrier carrier", *lines[1:]],
            [None, *lines[1:]],
            np.array(lines).reshape(64, 2),
        ):
            with self.assertRaises(ValueError):
                partners(bad)

    def test_reject_invalid_scores_or_partners(self):
        z = np.ones((128, 4))
        swap = np.arange(128) ^ 1
        for scores, mapping in (
            (z[:, :3], swap),
            (z[:-1], swap),
            (z * np.inf, swap),
            (z, np.arange(128)),
            (z, np.roll(np.arange(128), 1)),
            (z, swap[:-1]),
            (z, swap.astype(float)),
            (z, swap + 1),
            (z, swap - 1),
        ):
            with self.assertRaises(ValueError):
                symmetric(scores, mapping)
