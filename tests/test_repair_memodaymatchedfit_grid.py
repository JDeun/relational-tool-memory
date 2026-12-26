"""Synthetic matched and transfer grids with identifiable axes."""

import unittest

import numpy as np
from rtm_repair_memodaymatchedfit_seal import assemble


def sample():
    shape = (7, 3, 9, 16, 16)
    grid = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    pair = grid.copy()
    pair[0] += 100000
    radius = grid[:4] + 200000
    radius[2] = grid[0]
    return {
        "grid": grid[None],
        "pair_grid": pair,
        "rad_grid": radius,
        "rad_midpoint": np.full((16, 16), -1, np.float32),
    }


class MatchedGrid(unittest.TestCase):
    def test_all_routes(self):
        raw = sample()
        out = assemble(raw)
        self.assertEqual(out.shape, (15, 3, 3, 16, 16))
        self.assertEqual(out.dtype, np.float32)
        grid, pair, rad = raw["grid"][0], raw["pair_grid"], raw["rad_grid"]
        for b, s in np.ndindex(3, 3):
            tick = 4 * s
            expected = [
                rad[0, b, tick],
                pair[0, b, tick],
                *grid[1:, b, tick],
                rad[1, b, tick],
                rad[3, b, tick],
                rad[0, b, 8 - tick],
                rad[0, 2, tick],
                grid[0, b, tick],
                rad[0, b, 2 + 2 * s],
                rad[0, 2, tick],
            ]
            np.testing.assert_array_equal(out[:, b, s], np.stack(expected))

    def test_missing_or_nonfinite(self):
        raw = sample()
        pair = raw["pair_grid"]
        with self.assertRaises(ValueError):
            assemble({**raw, "pair_grid": pair[:, :, :-1]})
        pair[0, 2, 7, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            assemble(raw)

    def test_changed_control(self):
        raw = sample()
        raw["pair_grid"][4, 1, 3, 9, 4] += 1
        with self.assertRaises(AssertionError):
            assemble(raw)
