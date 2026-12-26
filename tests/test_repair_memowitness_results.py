"""Post-score checks of witness decisions, paired endpoints and gate families."""

import unittest

import numpy as np
from rtm_prefix_locks import PINS
from rtm_repair_memowitness_check import verify
from test_repair_memofield_results import confirm, get
from test_repair_memofixedmix_results import paired, signed


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def check_votes(raw, prior, runs, x, model):
    # Align candidate displays before differencing. Use the original ridge
    # record and flip exactly the chosen observation for its alternative.
    endpoint = signed(paired(raw["endpoint"]))
    ridge = signed(prior["margins"][model, ..., 8])
    baseline = x["base"][model]
    columns = [0, 0, 0, 0, 0, 1, 2, 5, 6, 7, 8, 8, 16]
    np.testing.assert_array_equal(baseline, np.take(prior["vote"][model], columns, -1))
    for slot in range(2):
        old, fresh = endpoint[slot, ..., 0, :], endpoint[slot, ..., 1, :]
        alternate = np.flip(ridge, axis=3 + slot)
        held = np.take(old, [0, 0, 0, 0, 0, 1, 2, 5, 6, 7, 8], -1)
        np.testing.assert_array_equal(held, baseline[..., [*range(10), 12]])
        physical = runs[:, [slot, 1 - slot]]
        alias = (physical[..., 1] == physical[..., 2])[None, :, :, None, None, None]
        w = x["witness"][..., slot]
        for weight in range(3):
            # Audit alone replaces only for a strictly cleaner source.
            audit = weight == 2
            prefer = (w >= 0) if audit else (w > 0)
            reverse = (w <= 0) if audit else (w < 0)
            decision = x["choice"][..., slot, weight, :]
            np.testing.assert_array_equal(decision[..., 0], prefer)
            np.testing.assert_array_equal(decision[..., 1], audit)
            np.testing.assert_array_equal(decision[..., 2], reverse)
            routed = np.where(prefer[..., None], fresh, old)
            expected = np.stack(
                (
                    routed[..., 0],
                    (fresh if audit else old)[..., 0],
                    np.where(reverse, fresh[..., 0], old[..., 0]),
                    fresh[..., 0],
                    old[..., 0],
                    routed[..., 1],
                    routed[..., 2],
                    routed[..., 5],
                    routed[..., 6],
                    routed[..., 7],
                    np.where(prefer, alternate, ridge),
                    alternate if audit else ridge,
                    routed[..., 8],
                ),
                axis=-1,
            )
            observed = x["flip"][model, ..., slot, weight, :]
            np.testing.assert_array_equal(observed, expected)
            np.testing.assert_array_equal(np.where(alias, observed, baseline), baseline)


@unittest.skipUnless(
    all(n in PINS for n in range(7999, 8002)), "Awaiting R8001 archives"
)
class WitnessResults(unittest.TestCase):
    def test_routing_from_raw_interventions(self):
        runs, prior, x = get(7993)["runs"], get(7984), get(7999)
        verify(runs, x["witness"])
        self.assertEqual(x["choice"].shape, (64, 2, 2, 2, 2, 3, 3))
        self.assertEqual(x["flip"].shape, (2, 3, 64, 2, 2, 2, 2, 3, 13))
        for model in range(2):
            check_votes(get(7994 + model), prior, runs, x, model)

    def test_counting_and_family_decisions(self):
        y, check = get(8000), get(8001)
        for name in ("groups", "changed", "summary"):
            same(y[name], check[name])
        groups, changed = y["groups"], y["changed"]
        self.assertEqual(groups.shape, (2, 16, 4, 13))
        self.assertEqual(changed.shape, groups.shape)
        same(groups.mean((1, 2)), y["summary"])
        np.testing.assert_array_equal(changed[..., 0], 0)
        self.assertTrue(np.all(abs(groups - groups[..., :1]) <= changed + 1e-12))
        differences = (groups[..., :1] - groups[..., 1:]).mean(2)
        gain = differences.mean(1)
        same(gain, y["gain"])
        self.assertEqual(y["adjusted"].shape, (2, 12))
        for family in (slice(0, 4), slice(4, 11), slice(11, 12)):
            confirm(differences[..., family], y["adjusted"][:, family])
        guard = (groups[:, :, 3, 0] - groups[:, :, 3, 4]).mean(1)
        same(guard, y["guard"])
        significant = y["adjusted"] <= 0.05
        promote = (guard >= -0.01) & ((gain[:, :4] >= 0.005) & significant[:, :4]).all(
            1
        )
        direct = ((gain[:, 4:11] >= 0.02) & significant[:, 4:11]).all(1)
        np.testing.assert_array_equal(y["promote"], promote)
        np.testing.assert_array_equal(y["internal"], promote & direct)
