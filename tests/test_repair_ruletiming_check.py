"""R7362. Direct two-slot formulas for matched and randomized correction rates."""

import unittest

import numpy as np
from rtm_repair_ruletiming_check import verify


def _sample():
    # Only two slots provide a name direction. Each has just one informative
    # peer. The other fourteen always keep the initial orientation.
    bins = np.random.default_rng(7362).permutation(
        [(b, s) for b in range(16) for s in range(16 - b)]
    )
    category = np.full((16, 4, 2), 3, np.int8)
    aligned = np.broadcast_to(np.arange(4)[:, None], category.shape).copy()
    state = np.broadcast_to(aligned[..., None, None], (16, 4, 2, 136, 5)).copy()
    category[:2] = [[0, 1], [1, 0], [2, 2], [2, 2]]
    aligned[:2] = [0, 1]
    for before, bit in np.ndindex(4, 2):
        for policy, axis in ((4, 1), (0, 0)):
            update = (before >= 2) | (bins[:, axis] == 1)
            state[:2, before, bit, :, policy] = np.where(update, bit, before)
    f = {"category": category, "aligned": aligned, "state": state, "bins": bins}

    p = np.repeat([0.25, 0.50, 0.70, 0.95], 3)
    e = np.tile([0.05, 0.20, 0.35], 4)
    w = (1 - p) / 3
    both = p * e + w * (1 - e)
    chance = np.column_stack((2 * w, both))
    rates = np.zeros((16, 2))
    rates[:2] = np.average(chance, weights=both, axis=0)
    control = {"rates": rates}
    for key, count_key, probability in (
        ("mix", "edit", chance),
        ("shuffled", "volume", np.broadcast_to(rates[0], chance.shape)),
    ):
        mass = np.broadcast_to(
            np.column_stack((p, w, w, w))[:, None, :, None], (12, 16, 4, 2)
        ).copy()
        mass[:, :2] = 0
        count = np.zeros((12, 16, 2))
        for j in (0, 1):
            r = probability[:, j]
            correct = p * (1 - e * r) + w * (1 - e) * r + 2 * w * (1 - e)
            mass[:, :2, 0, j] = correct[:, None]
            mass[:, :2, 1, j] = 1 - correct[:, None]
            count[:, :2, j] = (2 * w + both * r)[:, None]
        control[key], control[count_key] = mass, count
    return f, control


class RuleTimingCheck(unittest.TestCase):
    def test_rate_is_conditional_and_volume_is_preserved_across_environments(self):
        f, control = _sample()
        self.assertIsNone(verify(f, control))
        np.testing.assert_allclose(control["edit"].mean(0), control["volume"].mean(0))
        self.assertFalse(np.allclose(control["edit"], control["volume"]))
        self.assertFalse(np.allclose(control["mix"], control["shuffled"]))
        self.assertFalse(control["rates"][2:].any())
        equal_weight = 2 * (1 - np.mean([0.25, 0.5, 0.7, 0.95])) / 3
        self.assertNotAlmostEqual(control["rates"][0, 0], equal_weight)

    def test_all_unavailable(self):
        f, control = _sample()
        for key in ("category", "aligned", "state"):
            f[key][:2] = f[key][2:4]
        control["rates"][:] = 0
        for key in ("mix", "edit", "shuffled", "volume"):
            control[key][:, :2] = control[key][:, 2:4]
        self.assertIsNone(verify(f, control))

    def test_swapped_policies_and_volume_offsets_rejected(self):
        f, control = _sample()
        for key in control:
            with self.assertRaises(AssertionError):
                verify(f, {**control, key: control[key][..., ::-1]})
        bad = control["volume"].copy()
        bad[:, 0] += 1e-6
        bad[:, 1] -= 1e-6
        with self.assertRaises(AssertionError):
            verify(f, {**control, "volume": bad})

    def test_dimensions_and_bins(self):
        f, control = _sample()
        with self.assertRaises(ValueError):
            verify(f, {**control, "rates": np.array(0.0)})
        f["bins"][1] = f["bins"][0]
        with self.assertRaises(ValueError):
            verify(f, control)
