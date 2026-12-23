"""Independent synthetic fixtures for the R8366 and R8369 score replays."""

import unittest

import numpy as np
from rtm_repair_memostillprobe_check import calibrated, check


def _reference(hits, group):
    calibrate = hits.shape[-1] == 9
    seed = 836804 if calibrate else 836204
    counts = hits.sum(axis=0)
    sensitivity = np.stack(
        [
            (counts[0] * (1 - rate) + counts[1] * rate) / 256
            for rate in (0, 0.1, 0.25, 0.5, 1)
        ]
    )
    expected = sensitivity[1 if calibrate else 2]
    valid = 9 if calibrate else 3
    families = np.stack(
        [hits[group % 16 == family].sum(axis=0) for family in range(16)]
    )
    draw = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    samples = families[draw].sum(axis=(1, 2))
    weighted = (valid * samples[:, 0] + samples[:, 1]) / ((valid + 1) * 256)
    rates = np.vstack([expected, weighted])
    refs = np.column_stack([rates[:, 1:5].max(1), rates[:, 5:].max(1)])
    gaps = rates[:, 0, None] - refs
    interval = np.quantile(gaps[1:], [0.025, 0.975], axis=0).T
    passed = (gaps[0] >= 0.02) & (interval[:, 0] > 0)
    result = {
        "counts": counts,
        "expected": expected,
        "sensitivity": sensitivity,
        "delta": gaps[0],
        "interval": interval,
    }
    if calibrate:
        result["loss"] = (counts[0, 2] - counts[0, 0]) / 256
        passed[0] &= result["loss"] <= 0.02
    return dict(result, improved=passed[0], internal=passed.all())


class ProbeCheckTest(unittest.TestCase):
    def test_mixture_rates_and_reshuffled_paired_groups(self):
        rng = np.random.default_rng(361)
        group = rng.permutation(np.arange(256) % 32)
        for methods, replay in ((11, check), (9, calibrated)):
            success = rng.random((256, 2, methods)) < 0.54
            success[:, 0, 0] = True
            success[:, 1, 0] = False
            z = replay(success, group, _reference(success, group))
            np.testing.assert_allclose(z["sensitivity"][:, 0], [1, 0.9, 0.75, 0.5, 0])
            self.assertAlmostEqual(z["expected"][0], 0.75 if methods == 11 else 0.9)

    def test_calibration_loss_gate(self):
        group = np.arange(256) % 32
        success = np.zeros((256, 2, 9), bool)
        success[..., 0] = True
        success[:, 0, 2] = True
        for lost in (5, 6):
            success[:lost, 0, 0] = False
            result = calibrated(success, group, _reference(success, group))
            self.assertEqual(result["loss"], lost / 256)
            self.assertTrue((result["interval"][:, 0] > 0).all())
            self.assertTrue((result["delta"] >= 0.02).all())
            self.assertEqual(result["improved"], lost == 5)
            self.assertEqual(result["internal"], lost == 5)

    def test_reselect_best_in_both_sets_and_check_every_field(self):
        group = np.arange(256) // 8
        for methods, replay in ((11, check), (9, calibrated)):
            success = np.zeros((256, 2, methods), bool)
            success[..., 0] = True
            left = group % 8 < 4
            success[left, :, 1] = True
            success[~left, :, 4] = True
            success[left, :, 5] = True
            success[~left, :, -1] = True
            z = _reference(success, group)
            result = replay(success, group, z)
            np.testing.assert_array_equal(result["delta"], [0.5, 0.5])
            self.assertTrue((result["interval"][:, 1] <= 0.5).all())
            self.assertTrue(result["internal"])
            for name, value in z.items():
                with self.subTest(methods=methods, name=name):
                    changed = np.array(value)
                    if changed.dtype.kind == "b":
                        changed = ~changed
                    else:
                        changed.flat[-1] += 1
                    with self.assertRaises(AssertionError):
                        replay(success, group, {**z, name: changed})
            success[..., -1] = True
            tied = replay(success, group, _reference(success, group))
            self.assertTrue(tied["improved"])
            self.assertFalse(tied["internal"])

    def test_missing_families_and_invalid_shapes(self):
        for methods, replay in ((11, check), (9, calibrated)):
            success = np.zeros((256, 2, methods), bool)
            group = np.arange(256) % 32
            with self.assertRaises(ValueError):
                replay(success, group % 16, {})
            with self.assertRaises(ValueError):
                replay(success[:, :, :-1], group, {})
            with self.assertRaises(ValueError):
                replay(success.astype(int), group, {})
