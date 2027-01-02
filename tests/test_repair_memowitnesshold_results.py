"""Post-score reconstruction of the split relation gate on unseen tools."""

import unittest

import numpy as np
from rtm_prefix_locks import PINS
from rtm_repair_memowitness_check import verify
from test_repair_memofield_results import confirm, get
from test_repair_memofixedmix_results import paired, same, signed


def ridge_terms(d):
    # Group the ridge vector by record before applying the two audited
    # reliabilities. Each of the three record contributions is linear.
    scales = np.column_stack((np.ones(3), 1 - 2 * d["profiles"]))
    coef = scales @ d["coef"].reshape(3, 57)
    a, b = np.moveaxis(d["testKey"], 4, 0)
    np.testing.assert_array_equal(a, -b)
    return np.einsum("psk,tohbsk->ptohbs", coef.reshape(3, 3, 19), (a - b) / 2)


def check_votes(raw, d, x, model):
    endpoint, step, other = (paired(raw[k]) for k in ("endpoint", "step", "other"))
    contributions = ridge_terms(d)
    old_ridge = contributions.sum(-1)
    initial = x["base"][model]
    for slot in (0, 1):
        old, new = endpoint[slot, ..., 0, :], endpoint[slot, ..., 1, :]
        base = np.take(old, [0] * 8 + [1, 2, 5, 6, 7] + [0] * 4 + [8], axis=-1)
        base[..., 13:17] = old_ridge[..., None]
        np.testing.assert_array_equal(initial, signed(base))
        same(x["baseMargin"][model, ..., 13:17], base[..., 13:17])

        refreshed = np.flip(contributions, axis=3 + slot)
        new_ridge = refreshed.sum(-1)
        runs = d["runs"][:, [slot, 1 - slot]]
        equal = (runs[..., 1] == runs[..., 2])[None, :, :, None, None, None]
        witness = d["witness"][..., slot]
        for i, weight in enumerate((0.25, 0.5, 0.75)):
            audit = i == 2
            choose = (witness >= 0) if audit else (witness > 0)
            all_mixed = (1 - weight) * contributions + weight * refreshed
            joint = np.where(
                witness == 0,
                all_mixed[..., 2],
                np.where(choose, refreshed[..., 2], contributions[..., 2]),
            )
            split = all_mixed[..., :2].sum(-1) + joint
            paths = step[slot, ..., i, :]
            alternatives = other[slot, ..., i, :]
            columns = (
                paths[..., 0],
                alternatives[..., 0],
                alternatives[..., 1],
                alternatives[..., 2],
                np.where(choose, new[..., 0], old[..., 0]),
                (new if audit else old)[..., 0],
                new[..., 0],
                old[..., 0],
                paths[..., 1],
                paths[..., 2],
                paths[..., 5],
                paths[..., 6],
                paths[..., 7],
                split,
                all_mixed.sum(-1),
                np.where(choose, new_ridge, old_ridge),
                new_ridge if audit else old_ridge,
                paths[..., 8],
            )
            expected = np.where(equal, base, np.stack(columns, -1))
            result = x["flip"][model, ..., slot, i, :]
            np.testing.assert_array_equal(result, signed(expected))
            same(x["flipMargin"][model, ..., slot, i, 13:17], expected[..., 13:17])
            np.testing.assert_array_equal(np.where(equal, result, initial), initial)
            for values in (initial, result):
                np.testing.assert_array_equal(
                    np.where(equal, values, 0),
                    np.where(equal, np.flip(values, axis=3 + slot), 0),
                )


def preservation(raw, y, model):
    off, kl, before, after = np.moveaxis(raw["control"], -1, 0)
    rate = (before != after).sum(-1) / 120
    average = kl.sum(-1) / 120
    same(y["kl"][model], average)
    same(y["tokenChanged"][model], rate)
    safe = not off.any() and average.max() <= 0.02 and rate.max() <= 0.05
    np.testing.assert_array_equal(y["preserved"][model], safe)
    return safe


@unittest.skipUnless(
    all(n in PINS for n in range(8002, 8008)), "Awaiting R8007 archives"
)
class WitnessHoldResults(unittest.TestCase):
    def test_raw_votes(self):
        d, x = get(8002), get(8005)
        verify(d["runs"], d["witness"])
        self.assertEqual(x["base"].shape, (2, 3, 64, 2, 2, 2, 18))
        self.assertEqual(x["flip"].shape, (2, 3, 64, 2, 2, 2, 2, 3, 18))
        for model in (0, 1):
            raw = get(8003 + model)
            check_votes(raw, d, x, model)
            replay = raw["step"][:, :, d["rows"]][..., 0, :]
            restored = raw["endpoint"][0, :, :, 0, 0][:, d["rows"]]
            self.assertLessEqual(abs(raw["live"] - replay).max(), 0.003)
            self.assertLessEqual(abs(raw["restored"] - restored).max(), 0.003)
            self.assertLessEqual(raw["bound"].max(), 0.025001)

    def test_independent_counts_and_holm(self):
        y, checked = get(8006), get(8007)
        for key in ("groups", "changed", "summary"):
            same(y[key], checked[key])
        g = y["groups"]
        self.assertEqual(g.shape, (2, 16, 4, 18))
        self.assertEqual(g.shape, y["changed"].shape)
        np.testing.assert_array_equal(y["changed"][..., 0], 0)
        self.assertTrue(np.all(abs(g - g[..., :1]) <= y["changed"] + 1e-12))
        same(g.mean((1, 2)), y["summary"])
        paired_fields = (g[..., :1] - g[..., 1:]).mean(2)
        gain = paired_fields.mean(1)
        same(gain, y["gain"])
        self.assertEqual(y["adjusted"].shape, (2, 17))
        for family in (slice(0, 7), slice(7, 16), slice(16, 17)):
            confirm(paired_fields[..., family], y["adjusted"][:, family])
        guard = (g[:, :, 3, 0] - g[:, :, 3, 7]).mean(1)
        same(guard, y["guard"])
        for model in (0, 1):
            safe = preservation(get(8003 + model), y, model)
            passed = y["adjusted"][model] <= 0.05
            selected = (
                safe
                and guard[model] >= -0.01
                and (passed[:7] & (gain[model, :7] >= 0.005)).all()
            )
            direct = (passed[7:16] & (gain[model, 7:16] >= 0.02)).all()
            self.assertEqual(y["promote"][model], selected)
            self.assertEqual(y["internal"][model], selected and direct)
