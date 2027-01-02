"""Independent checks of calibration, endpoint choice and family gates R8008–8010."""

import unittest

import numpy as np
from rtm_prefix_locks import PINS
from test_repair_memofield_results import confirm, get
from test_repair_memofixedmix_results import paired, same, signed
from test_repair_memowitnesshold_results import ridge_terms


def calibration(witness):
    # Both possible original versions are assumed wrong in turn. Thus an
    # untouched record is correct exactly when its version differs from
    # the selected one. Group both slots in the original order only.
    h, b = np.indices((2, 2))
    bins = [witness[:, 0][:, mask] for mask in (h != b, h == b)]
    return np.array([[np.count_nonzero(v > 0), np.count_nonzero(v)] for v in bins])


def actions(counts):
    # Integer cross multiplication avoids close floating-point decisions.
    # Each group has at most 256 cases so one rational unit exceeds 1e-12.
    (a, b), (c, d) = counts.tolist()
    denominator = 14 * (b + 2) * (d + 2)
    result = np.zeros((13, 13, 13, 2, 3, 5), dtype=bool)
    for past, recent, fresh, slot in np.ndindex(13, 13, 13, 2):
        selected, other = (recent, past) if slot else (past, recent)
        n = (13 - other) * (a + 1) * (d + 2) + (other + 1) * (c + 1) * (b + 2)
        before = (13 - selected) * (fresh + 1)
        after = (selected + 1) * (13 - fresh)
        audit = selected > fresh
        for w in (-1, 0, 1):
            calibrated = audit
            if w:
                support = n if w > 0 else denominator - n
                calibrated = after * support > before * (denominator - support)
            result[past, recent, fresh, slot, w + 1] = (
                calibrated,
                audit,
                audit or (selected == fresh and w > 0),
                (w > 0) or (w == 0 and audit),
                False,
            )
    return result


@unittest.skipUnless(
    all(n in PINS for n in (8008, 8009, 8010)), "Awaiting R8010 archives"
)
class CalibratedResults(unittest.TestCase):
    def test_calibration_and_actions(self):
        x = get(8008)
        counts = calibration(get(7999)["witness"])
        np.testing.assert_array_equal(x["counts"], counts)
        np.testing.assert_array_equal(x["witness"], get(8002)["witness"])
        self.assertIn(x["action"].dtype.kind, "bi")
        np.testing.assert_array_equal(x["action"], actions(counts))

    def test_endpoint_votes(self):
        x, d = get(8008), get(8002)
        votes = x["endpoints"]
        self.assertEqual(votes.shape, (2, 3, 64, 2, 2, 2, 2, 2, 8))
        self.assertEqual(votes.dtype.kind, "i")
        ridge = signed(ridge_terms(d).sum(-1))
        initial = np.take(get(8005)["base"], (0, 8, 9, 10, 11, 12, 13, 17), axis=-1)
        for model in (0, 1):
            observed = signed(paired(get(8003 + model)["endpoint"]))
            for slot in range(2):
                expected = np.take(observed[slot], (0, 1, 2, 5, 6, 7, 0, 8), axis=-1)
                expected[..., 0, 6] = ridge
                expected[..., 1, 6] = np.flip(ridge, axis=3 + slot)
                runs = d["runs"][:, [slot, 1 - slot]]
                alias = (runs[..., 1] == runs[..., 2])[None, :, :, None, None, None]
                old = initial[model]
                expected[..., 1, :] = np.where(alias, old, expected[..., 1, :])
                np.testing.assert_array_equal(expected[..., 0, :], old)
                np.testing.assert_array_equal(votes[model, ..., slot, :, :], expected)

    def test_shared_columns_and_exact_counts(self):
        y, check = get(8009), get(8010)
        for name in ("groups", "changed", "summary"):
            same(y[name], check[name])
        g = y["groups"]
        self.assertEqual(g.shape, (2, 16, 4, 8, 5))
        self.assertEqual(y["changed"].shape, g.shape)
        np.testing.assert_array_equal(y["changed"][..., 0], 0)
        self.assertTrue(np.all(abs(g - g[..., :1]) <= y["changed"] + 1e-12))
        same(g.mean((1, 2)), y["summary"])
        reference = get(8006)["groups"]
        for reader, rule, column in (
            (0, 1, 5),
            (0, 3, 4),
            (0, 4, 7),
            (6, 1, 16),
            (6, 3, 15),
        ):
            same(g[..., reader, rule], reference[..., column])
        for rule in range(5):
            same(g[..., 5, rule], reference[..., 12])

    def test_holm_and_thresholds(self):
        y = get(8009)
        g = y["groups"]
        # Rows 0–3 compare the four competing internal rules. Each direct
        # reader then contributes five rules, before the joint ablation.
        controls = np.concatenate(
            (g[..., 0, 1:], g[..., 1:7, :].reshape(2, 16, 4, 30), g[..., 7, :1]),
            axis=-1,
        )
        delta = (g[..., 0, :1] - controls).mean(2)
        gain = delta.mean(1)
        same(gain, y["gain"])
        self.assertEqual(y["adjusted"].shape, (2, 35))
        for family in (slice(4), slice(4, 34), slice(34, 35)):
            confirm(delta[..., family], y["adjusted"][:, family])
        guard = (g[:, :, 3, 0, 0] - g[:, :, 3, 0, 4]).mean(1)
        same(guard, y["guard"])
        significant = y["adjusted"] <= 0.05
        promote = (guard >= -0.01) & ((gain[:, :4] >= 0.005) & significant[:, :4]).all(
            1
        )
        direct = ((gain[:, 4:34] >= 0.02) & significant[:, 4:34]).all(1)
        np.testing.assert_array_equal(y["promote"], promote)
        np.testing.assert_array_equal(y["internal"], promote & direct)
