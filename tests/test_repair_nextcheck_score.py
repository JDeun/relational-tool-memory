"""Independent checks of delayed verification diagnostics on synthetic paths."""

import unittest
from itertools import pairwise, product

import numpy as np
import rtm_repair_nextcheck_score as score


class NextCheckScoreTest(unittest.TestCase):
    def test_unchecked_gaps_against_enumerated_purchase_positions(self):
        # Exhaustive short paths include never selected, always selected,
        # leading, trailing and interior gaps, with or without skipped checks.
        selected = np.array(list(product((-1, 0, 1), repeat=6)), dtype=np.int8).reshape(
            3, 9, 27, 6
        )
        count, gap = score.spacing(selected)
        self.assertEqual(count.shape, (3, 9, 27, 2))
        self.assertEqual(gap.shape, count.shape)
        for key in np.ndindex(*selected.shape[:-1]):
            for source in (0, 1):
                paid = [i for i, x in enumerate(selected[key]) if x == source]
                edges = [-1, *paid, len(selected[key])]
                longest = max(b - a - 1 for a, b in pairwise(edges))
                self.assertEqual(count[key][source], len(paid))
                self.assertEqual(gap[key][source], longest)

    def test_pathwise_clocks_and_focal_only(self):
        rng = np.random.default_rng(705)
        p = rng.choice([0.18, 0.5, 0.83], size=(3, 2, 4, 144, 2))
        onset = np.array([[1, 2, 11, 13], [19, 24, 15, 7]])
        end = np.array([[49, 77, 92, 81], [96, 80, 85, 65]])
        square = (p - rng.integers(2, size=p.shape)) ** 2
        actual = score.transitions(p, square, onset, end)
        self.assertEqual(actual.shape, (3, 2, 2, 4, 4))
        for rule, g, path in np.ndindex(3, 2, 4):
            source = path % 2
            a, b = onset[g, path], end[g, path]
            for phase, (start, stop) in enumerate(((a, b), (b, 144))):

                def hit(t, phase=phase, rule=rule, g=g, path=path, source=source):
                    q = p[rule, g, path, t, source]
                    return q < 0.5 if phase else q > 0.5

                when = next((t for t in range(start, stop) if hit(t)), stop)
                loss = (
                    sum(
                        square[rule, g, path, t, source]
                        for t in range(start, start + 48)
                    )
                    / 48
                )
                expected = [loss, when - start, when == stop, hit(start - 1)]
                np.testing.assert_allclose(
                    actual[rule, phase, g, path], expected, atol=1e-14, rtol=0
                )
        # Perturb every nonfocal probability and error, including on odd paths.
        for j in (0, 1):
            p[:, :, j::2, :, 1 - j] = 0.99
            square[:, :, j::2, :, 1 - j] = 0.93
        np.testing.assert_array_equal(score.transitions(p, square, onset, end), actual)

    def test_boundary_ties_prior_and_capped_misses(self):
        p = np.full((1, 1, 4, 131, 2), 0.5)
        onset = np.full((1, 4), 4)
        end = np.full_like(onset, 65)
        # A crossing on the next phase's opening step cannot end a miss.
        p[0, 0, 0, [3, 65], 0] = 0.51
        p[0, 0, 0, 130, 0] = 0.49
        # Immediately on target in both phases, already there before onset.
        p[0, 0, 1, [3, 4], 1] = 0.7
        p[0, 0, 1, [64, 65], 1] = 0.3
        # Last step still counts, whereas 0.5 is never a strict crossing.
        p[0, 0, 2, 64, 0] = np.nextafter(0.5, 1.0)
        p[0, 0, 2, 67, 0] = np.nextafter(0.5, 0.0)
        square = np.zeros_like(p)
        square[:, :, :, [3, 52, 64, 113], :] = 1
        square[:, :, :, [4, 51, 65, 112], :] = 0.25
        out = score.transitions(p, square, onset, end)[0, :, 0]
        np.testing.assert_allclose(out[..., 0], 0.5 / 48, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(
            out[0, :, 1:], [[61, 1, 1], [0, 0, 1], [60, 0, 0], [61, 1, 0]]
        )
        np.testing.assert_array_equal(
            out[1, :, 1:], [[65, 0, 0], [0, 0, 1], [2, 0, 0], [66, 1, 0]]
        )

    def test_invalid_observations(self):
        self.assertRaises(ValueError, score.spacing, np.array([0, 1]))
        self.assertRaises(ValueError, score.spacing, np.array([[0, 1, -2]]))
        p = np.zeros((1, 1, 1, 103, 2))
        for a, b in ((0, 54), (4, 51), (1, 56)):
            self.assertRaises(
                ValueError, score.transitions, p, p, np.array([[a]]), np.array([[b]])
            )
        onset, end = np.array([[1]]), np.array([[50]])
        self.assertRaises(ValueError, score.transitions, p, p[0], onset, end)
        self.assertRaises(ValueError, score.transitions, p, p, onset[0], end)
        invalid = p.copy()
        invalid[..., 0] = np.nan
        self.assertRaises(ValueError, score.transitions, invalid, p, onset, end)
        self.assertRaises(ValueError, score.transitions, p, invalid, onset, end)
