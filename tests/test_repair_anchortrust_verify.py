"""Synthetic activation masks, history checks and decision verification."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_anchortrust_verify as audit


def fixture(grid):
    bits = np.zeros((2, 13, 3, 1024, 2), np.int8)
    roles = np.zeros(bits.shape[:-1])
    bits[:, [0, 5, 6]] = [1, -1]
    roles[:, 1] = 1
    order, strong, pos, _, _ = np.indices((2, 2, 2, 64, 2))
    result = np.zeros((2, 13, len(grid), *order.shape), np.int8)
    # For u=1 and z=-1, the neutral-role score changes sign at h=29/31.
    result[:, 0] = np.sign(29 / 31 - grid)[:, None, None, None, None, None]
    result[:, 1] = np.where(order == strong, 1, -1) * (2 * pos - 1)
    result[:, 5] = -1
    result[:, 6] = 1
    result[:, 7] = 2 * pos - 1
    return {
        "sign": bits,
        "route": roles,
        "choice": result[:, :, np.isin(grid, [-1, 0, 1])],
    }, result


class AnchorTrustVerify(unittest.TestCase):
    def test_hidden_masks_and_switch(self):
        counts = audit.histories()
        np.testing.assert_array_equal(counts.sum(-1), audit.DEN)
        np.testing.assert_array_equal(counts[:, 1], counts[:, 0, ::-1])
        np.testing.assert_array_equal(counts[1], counts[6, ::-1])
        silent = (audit.OBS == 0).all(1)
        np.testing.assert_allclose(counts[..., silent] / audit.DEN, (3 / 7) ** 4)
        mix = (audit.OBS.min(1) == -1) & (audit.OBS.max(1) == 1)
        np.testing.assert_array_equal(counts[[3, 4]][..., mix], 0)
        self.assertTrue((counts[2, :, mix] > 0).all())
        mu = counts[5, 0] @ audit.OBS / audit.DEN
        np.testing.assert_allclose(mu, np.asarray([-1, -1, 1, 1]) * 0.8 * 4 / 7)

    def test_observation_cutoffs(self):
        h, stop = audit.decisions(audit.histories()[0])
        j = np.flatnonzero((audit.OBS == [1, 1, -1, -1]).all(1)).item()
        np.testing.assert_array_equal(stop[:, j], [2, 0, 1, 2, 4, 4, 4])
        q = 0.8 / 0.865
        np.testing.assert_allclose(h[:, j], [q, 0, 1, 1, 0, 0, -q])
        np.testing.assert_array_equal(h[:, ::-1], -h)
        np.testing.assert_array_equal(stop[:, ::-1], stop)
        self.assertTrue((h[0, audit.OBS[:, :2].sum(1) == 2] == h[0, j]).all())

    def test_decoded_roles_and_fixed_methods(self):
        grid = np.array([-1, -0.8, 0, 0.8, 0.99, 1])
        anchor, want = fixture(grid)
        np.testing.assert_array_equal(audit.actions(anchor, grid), want)
        anchor["route"][0, 1, 1, 0] = -1
        with self.assertRaises(ValueError):
            audit.actions(anchor, grid)

    def test_replay_and_forged_tables(self):
        mass = audit.histories()
        h, stop = audit.decisions(mass[0])
        # Distinct encodings of the same rational posterior on the frozen grid.
        h[5, h[5] == 0.8] = np.nextafter(0.8, 1.0)
        grid = np.unique(h)
        anchor, choice = fixture(grid)
        policy = {
            "obs": audit.OBS,
            "h": h,
            "stop": stop,
            "grid": grid,
            "choice": choice,
        }
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        self.enterContext(patch.object(audit.archive, "path_signs", return_value=signs))
        self.enterContext(
            patch.object(audit.archive, "requested", return_value=np.arange(64) % 2)
        )
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        # Both targets always equal the strong observation.
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        rate = np.full((7, 7, 2, 13, 64), 0.5)
        rate[:, :, :, 7] = 1
        mass = mass / audit.DEN
        brier = np.zeros((7, 7))
        calls = np.zeros((7, 7))
        for env, path, j in np.ndindex(mass.shape):
            prob = mass[env, path, j] / 2
            brier[env] += prob * ((1 + h[:, j]) / 2 - (1 - path)) ** 2
            calls[env] += prob * stop[:, j] * 2
        score = {"mass": mass, "rate": rate, "brier": brier, "calls": calls}
        result = audit.verify({}, count, anchor, policy, score)
        self.assertEqual(result["checked"], rate.size)
        self.assertLess(result["maxError"], 1e-13)
        for table in (policy, score):
            for key, value in table.items():
                with self.subTest(key=key):
                    table[key] = value.copy()
                    table[key].flat[-1] -= 1 if value.dtype.kind == "i" else 1e-8
                    with self.assertRaises(ValueError):
                        audit.verify({}, count, anchor, policy, score)
                    table[key] = value
