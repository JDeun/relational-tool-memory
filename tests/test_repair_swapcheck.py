"""Synthetic checks for exchanging answers without exchanging outcome weights."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_swapcheck_score as score


class SwapCheckTest(unittest.TestCase):
    def setUp(self):
        self.pair = score.pairs()
        self.margin = np.ones((2, 7, 18, 2, 48, 4, 2, 16), dtype=np.int8)
        self.active = np.zeros((4, 18, 2, 48), dtype=bool)
        self.active[2] = True
        self.edge = np.zeros((48, 4, 2, 16))

    def test_matching(self):
        rng = np.random.default_rng(674501)
        for k in range(2):
            flat = np.arange(k, 16, 2)
            rng.shuffle(flat)
            np.testing.assert_array_equal(self.pair[k], flat.reshape(4, 2))
        np.testing.assert_array_equal(self.pair, score.pairs())

    def test_recipient_law_ties_and_mask(self):
        a, b = self.pair[1, 2]
        self.edge[..., a], self.edge[..., b] = 1, -0.5
        self.active[0, 14, 0] = True
        self.active[1, 17, 1, 6] = True
        self.margin[1, 1, 14, 0, :, 3, 1, b] = -1
        self.margin[1, 1, 17, 1, 6, 3, 1, b] = 0
        self.margin[1, 1, 13] = -1  # Outside the four retained styles.
        out = score.metrics(self.margin, self.active, self.edge, self.pair)
        self.assertEqual(out.shape, (2, 4, 7, 4, 2, 16, 4))
        # Only one style changes its action. The other path has a different
        # probability of the positive direction and keeps it after the swap.
        for path, p, src in ((a, 1.0, True), (b, 0.25, False)):
            plus, minus = 0.4 + 0.4275 * p, 0.4 + 0.4275 * (1 - p)
            mixed = (3 * plus + minus) / 4
            own, swapped = (plus, mixed) if src else (mixed, plus)
            cell = out[1, :, 1, 3, 1, path]
            np.testing.assert_allclose(cell[0], [own, swapped, own - swapped, 0])
            np.testing.assert_allclose(cell[1], [plus, plus, 0, 1 / 192])
            np.testing.assert_allclose(cell[2], [own, swapped, own - swapped, 1 / 192])
            np.testing.assert_allclose(cell[3], [plus, plus, 0, 0])
        np.testing.assert_array_equal(out[0, ..., 2:], 0)
        np.testing.assert_array_equal(out[:, :, [0, 6], ..., 2:], 0)
        np.testing.assert_array_equal(out[:, :, :, :3, ..., 2:], 0)
        np.testing.assert_array_equal(out[:, :, :, :, 0, ..., 2:], 0)

    def test_report_synthetic_only(self):
        a, b = self.pair[0, 1]
        self.margin[:, 4, 14:, 0, ..., a] = 0
        self.margin[:, 4, 14:, 1, ..., b] = -1
        self.edge.fill(1.0)
        mask = np.stack((self.active, self.active))
        mask[1, 0] = True
        loads = [{}, {"active": mask}, {"margin": self.margin}, {"margin": self.margin}]
        with (
            patch.object(score, "PINS", {k: str(k) for k in score.SOURCE}),
            patch.object(score.io, "load", side_effect=loads),
            patch.object(score.crossed, "targets", return_value=(self.edge,)),
        ):
            meta, values = score.report()
        self.assertEqual(meta["run"], 6745)
        np.testing.assert_array_equal(values["pair"], self.pair)
        out = values["metric"]
        self.assertEqual(out.shape, (2, 2, 4, 7, 4, 2, 16, 4))
        np.testing.assert_array_equal(out[0, :, 0, ..., 2:], 0)
        np.testing.assert_allclose(
            out[1, 0, 0, 4, 0, 0, a], [(0.4 + 0.8275) / 2, 0.8275, -0.21375, 1]
        )
        np.testing.assert_allclose(out[1, :, 0], out[1, :, 2])

    def test_invalid_pairing_and_controls(self):
        for bad in (np.zeros_like(self.pair), self.pair[::-1], self.pair.astype(float)):
            with self.assertRaises(ValueError):
                score.metrics(self.margin, self.active, self.edge, bad)
        self.margin[0, 6, 15, 1, 1, 0, 0, 1] = 0
        with self.assertRaises(ValueError):
            score.metrics(self.margin, self.active, self.edge, self.pair)
        self.margin.fill(1)
        self.edge[0, 1, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            score.metrics(self.margin, self.active, self.edge, self.pair)


if __name__ == "__main__":
    unittest.main()
