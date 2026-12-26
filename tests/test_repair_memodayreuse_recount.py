"""Synthetic cross-checks without depending on the primary cost module."""

import unittest

import numpy as np
from rtm_repair_memodayreuse_recount import recount


def _case():
    rng = np.random.default_rng(2033)
    times = rng.uniform(0.01, 3.5, size=(256, 4, 17, 2))
    peaks = rng.integers(0, 100000000, size=(256, 4, 2)).cumsum(axis=2).astype(float)
    family = rng.permutation(np.repeat(np.arange(32), 8))
    return {"cost": times, "peaks": peaks}, family


class RecountTest(unittest.TestCase):
    def test_every_window_from_separate_prefixes(self):
        raw, family = _case()
        observed = recount(raw, family)
        times = raw["cost"]
        np.testing.assert_allclose(observed["stageMean"], times.mean(axis=0))
        for i, key in enumerate(("incrementMiB", "peakMiB")):
            np.testing.assert_allclose(
                observed[key], raw["peaks"][:, :, i].max(0) / 2**20
            )
        prefixes = times.cumsum(axis=2)
        self.assertEqual(observed["interval"].shape, (2, 4, 4, 2))
        for j, horizon in enumerate((1, 5, 10, 15)):
            for offset in (0, 1):
                x = prefixes[:, :, horizon + 1].copy()
                if offset:
                    x -= times[:, :, 0]
                wall = x[..., 0]
                index = (offset, j)
                for key, expected in {
                    "mean": wall.mean(0),
                    "p50": np.median(wall, axis=0),
                    "p95": np.percentile(wall, 95, axis=0),
                    "rps": 1000 * horizon / wall.mean(0),
                    "cpuMs": x[..., 1].mean(0) / horizon,
                }.items():
                    np.testing.assert_allclose(observed[key][index], expected)
                totals = wall.sum(0)
                expected = 100 * (totals[[1, 3, 3, 2]] / totals[[0, 2, 1, 0]] - 1)
                np.testing.assert_allclose(
                    observed["change"][index], expected, atol=1e-11
                )

    def test_repeated_notices_kept_together(self):
        raw, family = _case()
        times = raw["cost"]
        # Let the contrast vary with family as well as individual request.
        times[:, 2, :, 0] *= family[:, None] + 1
        observed = recount(raw, family)
        rng = np.random.default_rng(855803)
        draws = rng.integers(32, size=(4096, 32))
        multipliers = np.stack([np.bincount(x, minlength=32) for x in draws])
        repeats = multipliers[:, family].astype(float)
        for i, j, horizon in ((0, 0, 1), (1, 3, 15)):
            total = repeats @ times[:, :, i : horizon + 2, 0].sum(2)
            effect = 100 * (total[:, [1, 3, 3, 2]] / total[:, [0, 2, 1, 0]] - 1)
            bounds = np.percentile(effect, (2.5, 97.5), axis=0).T
            np.testing.assert_allclose(observed["interval"][i, j], bounds, atol=1e-11)

    def test_reject_invalid_records(self):
        raw, family = _case()
        for wrong in (family + 1, family % 31, family[:-1], family.astype(float)):
            with self.assertRaises(ValueError):
                recount(raw, wrong)
        for k, idx, value in (
            ("cost", (0, 1, 0, 1), -1),
            ("cost", (0, 1, 5, 0), 0),
            ("cost", (1, 2, 1, 0), np.nan),
            ("peaks", (1, 0, 1), 0),
            ("peaks", (2, 0, 0), np.inf),
        ):
            x = raw[k].copy()
            x[idx] = value
            with self.assertRaises(ValueError):
                recount({**raw, k: x}, family)
        with self.assertRaises(ValueError):
            recount({**raw, "cost": raw["cost"][:, :, :-1]}, family)


if __name__ == "__main__":
    unittest.main()
